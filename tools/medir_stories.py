"""Mide Stories260K y Stories15M en Windows x64, sin paquetes externos."""
import argparse
import ctypes as C
from ctypes import wintypes as W
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
from queue import Empty, Queue
from statistics import median
import subprocess
import sys
from threading import Thread
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024**2
INTERVAL = 0.002  # Sugerido; Windows puede demorar el despertar del monitor.
PROMPT = [1, 403, 407, 261, 378, 432, 383, 286]
DECODE = 24
CONTEXT = 128
FIXTURES = {
    'stories-gguf-q4_0': ('stories260K-q4_0.gguf', 'b4163279daf9f719421f27e91a658936119c70ad7ad1455267bc98b0165e105e',
                          {'Q4_0': 32, 'F32': 16}, 1171200, 133344, 163840),
    'stories15m': ('stories15M-q4_0.gguf', '66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739',
                   {'Q4_0': 43, 'Q8_0': 1, 'F32': 13}, 97630848, 8543232, 1769472),
}


class MemoryCounters(C.Structure):
    _fields_ = [('size', W.DWORD), ('faults', W.DWORD), ('other', C.c_size_t * 7),
                ('peak_commit', C.c_size_t), ('private', C.c_size_t)]


class MemoryStatus(C.Structure):
    _fields_ = [('size', W.DWORD), ('load', W.DWORD), ('physical', C.c_ulonglong),
                ('available', C.c_ulonglong), ('commit_limit', C.c_ulonglong),
                ('commit_available', C.c_ulonglong), ('virtual', C.c_ulonglong),
                ('virtual_available', C.c_ulonglong), ('extended', C.c_ulonglong)]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


class Windows:
    def __init__(self):
        require(sys.platform == 'win32' and platform.machine() == 'AMD64' and C.sizeof(C.c_void_p) == 8,
                'Ejecuta con Python x64 en Windows x64')
        kernel = C.WinDLL('kernel32', use_last_error=True)
        self.open = kernel.OpenProcess
        self.open.argtypes = (W.DWORD, W.BOOL, W.DWORD)
        self.open.restype = W.HANDLE
        self.close = kernel.CloseHandle
        self.close.argtypes = (W.HANDLE,)
        self.close.restype = W.BOOL
        self.counters = kernel.K32GetProcessMemoryInfo
        self.counters.argtypes = (W.HANDLE, C.POINTER(MemoryCounters), W.DWORD)
        self.counters.restype = W.BOOL
        self.memory = kernel.GlobalMemoryStatusEx
        self.memory.argtypes = (C.POINTER(MemoryStatus),)
        self.memory.restype = W.BOOL

    def host(self):
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        stats = MemoryStatus(size=C.sizeof(MemoryStatus))
        if not self.memory(C.byref(stats)):
            raise C.WinError(C.get_last_error())
        return {'os': platform.platform(), 'machine': platform.machine(), 'cpu': cpu,
                'logical_cpus': os.cpu_count(), 'ram_visible_bytes': stats.physical,
                'ram_available_bytes': stats.available, 'commit_available_bytes': stats.commit_available,
                'python': platform.python_version()}


def read_lines(stream, queue):
    try:
        for line in stream:
            queue.put(line.strip())
    finally:
        queue.put('')  # EOF, incluido si el proceso terminó con error.


def fields(line, marker):
    parts = line.split()
    require(parts and parts[0] == marker, f'Se esperaba {marker}; recibido {line!r}')
    pairs = [part.split('=', 1) for part in parts[1:]]
    return {k: (v if k == 'model' else list(map(int, v.split(','))) if k.endswith('_ids') else int(v))
            for k, v in pairs}


def benchmark(win, exe, model):
    lines = Queue()
    with subprocess.Popen([exe, '--bench', model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                          creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        reader = Thread(target=read_lines, args=(proc.stdout, lines), daemon=True)
        reader.start()
        handle = None
        try:
            load = fields(lines.get(timeout=120), 'BENCH_LOAD')
            require(load['version'] == 2 and load['model'] == model and load['clock_hz'] > 0, load)
            require(load['ctx'] == CONTEXT and load['ctx_model'] == CONTEXT and
                    load['prompt_ids'] == PROMPT and load['decode_steps'] == DECODE, load)
            _, _, _, expanded, packed, kv = FIXTURES[model.removesuffix('-compact')]
            # Cada bloque sustituye 32 Single por 18 bytes del GGUF.
            if model.endswith('-compact'):
                expected = expanded - (packed // 18) * (32 * 4 - 18), packed, kv
            else:
                expected = expanded, 0, kv
            require((load['weights_bytes'], load['packed_q4_bytes'], load['kv_bytes']) == expected, load)
            require(0 < load['baseline_private'] <= load['baseline_peak'] <= load['load_peak'] and
                    load['weights_bytes'] <= load['load_private'] <= load['load_peak'], load)

            # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ
            handle = win.open(0x1010, False, proc.pid)
            if not handle:
                raise C.WinError(C.get_last_error())
            stats = MemoryCounters(size=C.sizeof(MemoryCounters))
            sample_peak = count = 0
            start = perf_counter()
            proc.stdin.write('go\n')
            proc.stdin.flush()
            while True:
                try:
                    done = fields(lines.get_nowait(), 'BENCH_DONE')
                    break
                except Empty:
                    if perf_counter() - start > 180:
                        raise TimeoutError(f'{model}: agotado el tiempo de inferencia')
                    if win.counters(handle, C.byref(stats), stats.size):
                        sample_peak = max(sample_peak, stats.private)
                        count += 1
                    elif proc.poll() is None:
                        raise C.WinError(C.get_last_error())
                    sleep(INTERVAL)  # Python 3.11+ usa un temporizador de alta resolución en Windows.
            elapsed = perf_counter() - start
            require(proc.wait(timeout=10) == 0, f'{model}: salida {proc.returncode}')
        finally:
            if handle:
                win.close(handle)
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            reader.join(timeout=10)

    require(done['end_pos'] == len(PROMPT) + DECODE and len(done['decoded_ids']) == DECODE, done)
    require(done['inference_start_peak'] >= load['load_peak'] and
            done['inference_end_peak'] >= done['inference_start_peak'] and
            done['inference_end_peak'] >= done['inference_end_private'], done)
    inference_peak = max(sample_peak, done['inference_start_private'], done['inference_end_private'])
    # Si se superó el pico acumulado durante inferencia, conocemos el máximo exacto.
    os_peak = done['inference_end_peak']
    if os_peak > done['inference_start_peak']:
        inference_peak = os_peak
    hz = load['clock_hz']
    require(load['load_ticks'] > 0 and done['prompt_ticks'] > 0 and done['decode_ticks'] > 0, (load, done))
    return dict(load, **done, samples=count, sample_peak=sample_peak, sample_window_s=elapsed,
                inference_peak=inference_peak, inference_peak_exact=(inference_peak == os_peak),
                load_ms=1000 * load['load_ticks'] / hz, setup_ms=1000 * done['setup_ticks'] / hz,
                prompt_ms=1000 * done['prompt_ticks'] / hz, decode_ms=1000 * done['decode_ticks'] / hz,
                prompt_tps=len(PROMPT) * hz / done['prompt_ticks'], decode_tps=DECODE * hz / done['decode_ticks'])


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, default=ROOT / 'Build/Tiznara_win64.exe')
    parser.add_argument('--twinbasic', required=True, help='Versión de twinBASIC que compiló el EXE')
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--storage', choices=('both', 'single', 'compact'), default='both')
    parser.add_argument('--output', required=True, type=Path, help='JSON de salida (no se sobrescribe)')
    args = parser.parse_args()
    require(args.repetitions >= 3, 'Se requieren al menos tres repeticiones, además de la primera pasada')
    require(not args.output.exists(), f'Ya existe {args.output}')
    exe = args.exe.resolve(strict=True)
    win = Windows()
    root = exe.parent if (exe.parent / 'models').is_dir() else exe.parent.parent
    models = {}
    for model, (name, expected, kinds, *_) in FIXTURES.items():
        path = root / 'models' / name
        require(digest(path) == expected, f'SHA-256 inesperado de {name}')
        for storage in ('single', 'compact') if args.storage == 'both' else (args.storage,):
            key = model + '-compact' if storage == 'compact' else model
            models[key] = {'file': name, 'file_bytes': path.stat().st_size, 'sha256': expected,
                           'tensor_types': kinds, 'storage': storage, 'runs': []}
    data = {'version': 2, 'started_at': datetime.now().astimezone().isoformat(timespec='seconds'), 'host': win.host(),
            'exe': {'name': exe.name, 'sha256': digest(exe), 'twinbasic': args.twinbasic},
            'config': {'prompt_ids': PROMPT, 'decode_steps': DECODE, 'context': CONTEXT, 'storage': args.storage,
                       'samples_target_ms': int(INTERVAL * 1000), 'repetitions': args.repetitions}, 'models': models}
    names = list(models)
    for round_no in range(args.repetitions + 1):
        for model in (names if round_no % 2 == 0 else reversed(names)):
            row = benchmark(win, exe, model)
            print(f'{model} {"primera" if round_no == 0 else round_no}: {row["load_ms"]:.3f} ms carga; '
                  f'{row["prompt_tps"]:.2f} prompt t/s; {row["decode_tps"]:.2f} decode t/s; '
                  f'{row["load_peak"]/MIB:.2f}/{row["inference_peak"]/MIB:.2f} MiB', flush=True)
            if round_no == 0:
                models[model]['first'] = row
            else:
                require(row['decoded_ids'] == models[model]['first']['decoded_ids'], 'IDs greedy no reproducibles')
                models[model]['runs'].append(row)
    if args.storage == 'both':
        for model in FIXTURES:
            require(models[model]['first']['decoded_ids'] == models[model + '-compact']['first']['decoded_ids'],
                    f'Los IDs greedy difieren entre rutas: {model}')
    for entry in models.values():
        runs = entry['runs']
        entry['median'] = {key: median(run[key] for run in runs) for key in
                           ('load_ms', 'setup_ms', 'prompt_ms', 'decode_ms', 'prompt_tps', 'decode_tps',
                            'load_peak', 'inference_peak')}
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(args.output)


if __name__ == '__main__':
    main()
