"""Verifica la consola LFM3 aislada y puede medir tres ejecuciones independientes."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = 'LFM3-1.7B-Q4_0.gguf'
GOLDEN = ROOT / 'reference/lfm3/lfm3-q4_0-io.json'
MAX_PEAK = 5 * (1 << 29)


def run(exe, flag, commands):
    result = subprocess.run([exe, flag], input=('\n'.join([*commands, '/salir']) + '\n').encode('utf-8'),
                            capture_output=True, cwd=exe.parent, timeout=2400)
    output = result.stdout.decode('utf-8')
    if result.returncode or 'Error en Tiznara' in output:
        raise ValueError(f'Consola LFM3, salida {result.returncode}\n{output}\n{result.stderr!r}')
    return output.replace('\r\n', '\n')


def ids(line):
    return [] if line == '(ninguno)' else list(map(int, line.split()))


def results(output):
    records = re.findall(r'(?m)^> IDs de entrada +([^\n]+)\n(?:Texto de esos IDs[^\n]*\n)?'
                         r'IDs generados +([^\n]+)\n(?:ID de fin +([0-9]+)\n)?'
                         r'(?:Continuación\n([^\n]*)\n|El modelo eligió el fin de la secuencia\.\n)', output)
    return [(ids(prompt), ids(generated), int(stop) if stop else None, text)
            for prompt, generated, stop, text in records]


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def check_console(exe, reference):
    prompt = '/ids ' + ' '.join(map(str, reference['input_ids']))
    too_long = '/ids' + ' 124894' * 128
    output = run(exe, '--lfm3', ['/tokens 0', '/ids 128000', too_long, '/chat <|im_end|>', prompt,
                                '/chat Say only hello.', '/tokens 1', reference['prompt']])
    print(output, flush=True)
    for line in ('Usa /tokens con un entero de 1 a 32', 'ID fuera del vocabulario: 128000',
                 'supera los 127 tokens', 'no puede incluir marcadores de la plantilla'):
        require(line in output, f'Falta rechazo: {line}')
    got = results(output)
    require(len(got) == 3, f'No se reconocieron las tres continuaciones: {got}')
    first, second, plain = got
    require(first == (reference['input_ids'], reference['greedy_ids'], None, reference['greedy_text']),
            f'Continuación por IDs distinta de llama.cpp: {first}')
    require(second == (reference['chat_ids'], reference['chat_greedy_ids'][:-1],
                       reference['chat_greedy_ids'][-1], reference['chat_greedy_text']), f'Chat distinto: {second}')
    require(plain[0] == reference['input_ids'][1:] and len(plain[1]) == 1 and plain[2] is None,
            f'Texto plano sin BOS o límite /tokens distinto: {plain}')
    print('OK | solo EXE y GGUF | IDs explícitos, chat, texto plano, contexto y parada', flush=True)


def counters(output, label):
    match = re.search(rf'(?m)^>? ?{label} ([^\n]+)$', output)
    require(match, f'No se encontró {label}\n{output}')
    return {key: int(value) if value.isascii() and value.isdigit() else value
            for key, value in (pair.split('=') for pair in match[1].split())}


def parse_profile(output, done):
    rows = re.findall(r'(?m)^PROFILE_LFM3 op=(\w+) calls=(\d+) ticks=(\d+)$', output)
    steps = done['prompt_tokens'] + done['decode_steps']
    # Tres productos FFN por capa, dos por convolución y cinco por atención.
    expected = {'q4': steps * (24 * 3 + 13 * 2 + 11 * 5), 'classifier': 1 + done['decode_steps'],
                'attention': steps * 11, 'conv': steps * 13, 'rest': steps}
    require(len(rows) == len(expected) and {op: int(n) for op, n, _ in rows} == expected,
            f'Recuento de operaciones incorrecto: {rows}')
    total = done['prompt_ticks'] + done['decode_ticks']
    require(sum(int(t) for _, _, t in rows) == total > 0, 'El perfil no cuadra con el tiempo total')
    return {op: {'calls': int(n), 'ticks': int(t), 'percent': 100 * int(t) / total} for op, n, t in rows}


def benchmark(exe, reference, repeats, profile=False):
    prompt = '/ids ' + ' '.join(map(str, reference['input_ids']))
    samples = []
    for i in range(repeats):
        output = run(exe, '--profile-lfm3' if profile else '--bench-lfm3', ['/tokens 3', prompt])
        load = counters(output, 'BENCH_LFM3_LOAD')
        done = counters(output, 'BENCH_LFM3_DONE')
        require(results(output)[0][:3] == (reference['input_ids'], reference['greedy_ids'][:3], None), output)
        require(load['ctx'] == 128 and done['mode'] == 'ids' and done['prompt_tokens'] == 5 and
                done['generated'] == 3 and done['decode_steps'] == 2, output)
        require(0 < load['load_peak'] <= done['inference_peak'] <= MAX_PEAK, 'Pico real fuera del presupuesto')
        hz = load['clock_hz']
        sample = {'load_seconds': load['load_ticks'] / hz,
                  'prompt_tokens_per_second': 5 * hz / done['prompt_ticks'],
                  'decode_tokens_per_second': 2 * hz / done['decode_ticks'],
                  'load_peak_bytes': load['load_peak'], 'inference_peak_bytes': done['inference_peak'],
                  'load': load, 'inference': done}
        if 'first_pick_ticks' in done:
            pick = done['first_pick_ticks']
            require(0 <= pick < done['decode_ticks'], 'Tiempo de selección incorrecto')
            sample['first_token_seconds'] = (done['tokenize_ticks'] + done['setup_ticks'] + done['prompt_ticks'] + pick) / hz
            sample['decode_tokens_per_second'] = 2 * hz / (done['decode_ticks'] - pick)
        if profile:
            sample['profile'] = parse_profile(output, done)
        samples.append(sample)
        print(f'OK | medición {i + 1}/{repeats} | {sample["load_seconds"]:.2f} s carga | '
              f'{sample["decode_tokens_per_second"]:.4f} tok/s | {done["inference_peak"] / (1 << 30):.3f} GiB', flush=True)
    fields = ('load_seconds', 'prompt_tokens_per_second', 'decode_tokens_per_second', 'load_peak_bytes', 'inference_peak_bytes')
    if 'first_token_seconds' in samples[0]:
        fields += ('first_token_seconds',)
    return {'samples': samples, 'median': {key: statistics.median(m[key] for m in samples) for key in fields},
            'max_private_bytes': max(m['inference_peak_bytes'] for m in samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path, nargs='?', default=ROOT / 'Build/Tiznara_win64.exe')
    parser.add_argument('--model', type=Path, default=ROOT / 'models' / MODEL_NAME)
    parser.add_argument('--medicion', type=Path, help='En vez de la prueba de consola, escribe las mediciones JSON')
    parser.add_argument('--repeticiones', type=int, default=3)
    parser.add_argument('--twinbasic', help='Versión usada para compilar el EXE medido')
    parser.add_argument('--perfil', action='store_true', help='Medir operaciones con --profile-lfm3')
    args = parser.parse_args()
    if args.perfil and not args.medicion:
        parser.error('--perfil requiere --medicion')
    require(args.repeticiones > 0, 'Número de repeticiones inválido')
    reference = json.loads(GOLDEN.read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory(prefix='Tiznara-LFM3-') as folder:
        directory = Path(folder)
        exe = directory / 'Tiznara_win64.exe'
        shutil.copy2(args.exe, exe)
        (directory / 'models').mkdir()
        shutil.copy2(args.model, directory / 'models' / MODEL_NAME)
        if args.medicion:
            require(not args.medicion.exists(), f'Ya existe {args.medicion}')
            with args.model.open('rb') as model:
                model_sha256 = hashlib.file_digest(model, 'sha256').hexdigest()
            data = {'date': datetime.now().astimezone().isoformat(), 'platform': platform.platform(),
                    'processor': platform.processor(), 'twinbasic': args.twinbasic,
                    'exe_sha256': hashlib.sha256(exe.read_bytes()).hexdigest(), 'model_sha256': model_sha256,
                    'prompt_ids': reference['input_ids'], 'context': 128, 'generated': 3}
            data.update(benchmark(exe, reference, args.repeticiones, args.perfil))
            if args.perfil:
                data['median_percent'] = {
                    op: statistics.median(s['profile'][op]['percent'] for s in data['samples'])
                    for op in data['samples'][0]['profile']}
            with args.medicion.open('x', encoding='utf-8', newline='\n') as output:
                json.dump(data, output, ensure_ascii=False, indent=2)
                output.write('\n')
        else:
            check_console(exe, reference)


if __name__ == '__main__':
    main()
