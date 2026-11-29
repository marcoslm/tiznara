"""Comprueba logits, consola autónoma y validaciones del cargador Stories15M."""
import argparse
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/stories15M-q4_0.gguf'


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def run(exe, *args, lines=None, timeout=120):
    text = None if lines is None else '\n'.join([*lines, '/salir', ''])
    return subprocess.run([exe, *args], input=text, capture_output=True, encoding='utf-8', timeout=timeout)


def success(result):
    require(result.returncode == 0, f'Código {result.returncode}:\n{result.stdout}\n{result.stderr}')
    return result.stdout


def read_ids(frame, label):
    match = re.search(rf'(?m)^{label} +(\d+(?: \d+)*|\(ninguno\))$', frame)
    require(match, f'Falta {label}:\n{frame}')
    return [] if match[1] == '(ninguno)' else list(map(int, match[1].split()))


def ids_command(ids):
    return '/ids ' + ' '.join(map(str, ids))


def prompt_frames(output):
    return output.split('\n> ')[1:]


def check_decoded(frame, expected):
    decoded, separator, _ = frame.partition('\nIDs generados')
    require(separator and decoded.partition('\nTexto de esos IDs  ')[2] == expected, f'Decodificación distinta:\n{frame}')


def check_greedy(frame, reference):
    require(read_ids(frame, 'IDs de entrada') == reference['input_ids'], 'IDs de entrada distintos de llama.cpp')
    expected = reference['greedy_ids']
    require(read_ids(frame, 'IDs generados')[:len(expected)] == expected, f'Prefijo greedy distinto:\n{frame}')
    marker = '\nContinuación\n' + reference['greedy_text']
    require(marker in frame, f'Texto de continuación distinto:\n{frame}')


def verify_console(exe, directory):
    golden = json.loads((ROOT / 'reference/stories15M-q4_0-greedy.json').read_text(encoding='utf-8'))
    vocab = json.loads((ROOT / 'reference/stories15M-tokenizer.json').read_text(encoding='utf-8'))
    target = directory / exe.name
    shutil.copy2(exe, target)
    (directory / 'models').mkdir()
    shutil.copy2(MODEL, directory / 'models')
    cases = vocab['cases']
    bos, eos = vocab['bos'], vocab['eos']
    require((bos, eos) == (1, 2) and all(case['ids'][0] == bos and eos not in case['ids'] for case in cases), 'BOS/EOS de referencia inesperados')
    explicit = vocab['explicit']
    lines = [*(case['text'] for case in cases), ids_command(golden['input_ids']), ids_command(explicit['ids']),
             ids_command([bos] * 127), ids_command([bos] * 128), '/ids 32000']
    output = success(run(target, '--stories15m', lines=lines, timeout=300))
    require(output.startswith('Stories15M GGUF Q4_0 (inglés) | 6 capas, 288 canales, 32000 tokens'), output)
    *frames, closing = prompt_frames(output)
    require(len(frames) == len(lines) and not closing, f'Consola incompleta:\n{output}')
    for frame, case in zip(frames[:len(cases)], cases, strict=True):
        require(read_ids(frame, 'IDs de entrada') == case['ids'], f'Tokenización distinta para {case["text"]!r}:\n{frame}')
    check_greedy(frames[0], golden)
    explicit_prompt, explicit_special, boundary, overflow, bad_id = frames[len(cases):]
    check_greedy(explicit_prompt, golden)
    check_decoded(explicit_prompt, cases[0]['decoded'])
    require(read_ids(explicit_special, 'IDs de entrada') == explicit['ids'], 'IDs explícitos alterados')
    check_decoded(explicit_special, explicit['decoded'])
    require(len(read_ids(boundary, 'IDs de entrada')) == 127 and len(read_ids(boundary, 'IDs generados')) == 1,
            'La secuencia no se limitó a 128 tokens')
    require('supera los 127 tokens' in overflow and 'IDs generados' not in overflow, overflow)
    require('ID fuera del vocabulario: 32000' in bad_id, bad_id)
    print('OK | consola con solo EXE y GGUF: 4 entradas de llama.cpp, IDs, BOS/EOS, texto greedy y contexto 128')

    switched = success(run(exe, '--stories-gguf', lines=['/modelo stories15m', golden['prompt']]))
    require(switched.startswith('Stories260K GGUF F32') and '\n> Stories15M GGUF Q4_0' in switched, switched)
    check_greedy(prompt_frames(switched)[1], golden)
    print('OK | cambio a Stories15M con /modelo')


def locate(data, name):
    name = name.encode('ascii')
    signature = struct.pack('<Q', len(name)) + name
    start = data.index(signature)
    return start, start + len(signature)


def tensor_index(data):
    """Lee solo descriptores de estos fixtures, ambos alineados a 32."""
    offset, _ = locate(data, 'token_embd.weight')
    entries = {}
    count, = struct.unpack_from('<Q', data, 8)
    for _ in range(count):
        size, = struct.unpack_from('<Q', data, offset)
        at = offset + 8 + size
        name = data[offset + 8:at].decode('ascii')
        rank, = struct.unpack_from('<I', data, at)
        kind_at = at + 4 + 8 * rank
        end = kind_at + 12
        entries[name] = offset, kind_at, end
        offset = end
    return entries, offset


def aligned32(at):
    return (at + 31) // 32 * 32


def verify_weight_checks(exe, directory):
    data = MODEL.read_bytes()
    index, end = tensor_index(data)
    _, output_type, _ = index['output.weight']
    relative, = struct.unpack_from('<Q', data, output_type + 4)
    _, q_type, _ = index['blk.0.attn_q.weight']
    _, heads = locate(data, 'llama.attention.head_count')
    _, width = locate(data, 'llama.embedding_length')
    _, rope = locate(data, 'llama.rope.dimension_count')
    name_start, _ = locate(data, 'blk.0.attn_q.weight')
    # Cada edición altera un solo aspecto, salvo el caso de presupuesto que mantiene cabezas válidas.
    cases = [
        ('truncado', None, 'Archivo truncado en tensor: blk.5.ffn_norm.weight'),
        ('tipo', [('<I', output_type, 3)], 'Tipo de peso no admitido: output.weight (3)'),
        ('forma', [('<Q', output_type - 16, 256)], 'Forma incompatible: output.weight'),
        ('alineación', [('<Q', output_type + 4, relative + 1)], 'Desplazamiento sin alinear: output.weight'),
        ('solapamiento', [('<Q', q_type + 4, relative)], 'Tensores solapados: blk.0.attn_q.weight y output.weight'),
        ('cabezas', [('<I', heads + 4, 7)], 'Distribución inválida de cabezas'),
        ('falta tensor', [('<B', name_start + 8, ord('x'))], 'Falta tensor: blk.0.attn_q.weight'),
        ('escala', [('<H', aligned32(end) + relative, 0x7c00)], 'Escala Q8_0 no finita: output.weight'),
        ('memoria', [('<I', width + 4, 2048), ('<I', heads + 4, 8), ('<I', rope + 4, 256)],
         'Pesos fuera del límite de memoria: token_embd.weight'),
    ]
    for name, changes, marker in cases:
        changed = bytearray(data if changes else data[:-1])
        for fmt, at, value in changes or []:
            struct.pack_into(fmt, changed, at, value)
        bad = directory / 'modelo incompatible.gguf'
        bad.write_bytes(changed)
        failure = run(exe, '--test-stories15m', bad)
        require(failure.returncode == 1 and marker in failure.stdout, f'{name}: {failure.returncode}\n{failure.stdout}')
    print(f'OK | {len(cases)} variantes inválidas rechazadas con diagnóstico y código 1')

    # El F32 público de 260K tiene salida idéntica al embedding. Quita descriptor
    # y datos de la salida, manteniendo la alineación y los offsets GGML.
    original = (ROOT / 'models/stories260K.gguf').read_bytes()
    index, end = tensor_index(original)
    start, kind_at, finish = index['output.weight']
    kind, relative = struct.unpack_from('<IQ', original, kind_at)
    cols, rows = struct.unpack_from('<QQ', original, kind_at - 16)
    require(kind == 0 and (cols, rows) == (64, 512), 'Clasificador de 260K inesperado')
    occupied = aligned32(cols * rows * 4)
    header = bytearray(original[:end])
    for _, tensor_type, _ in index.values():
        offset, = struct.unpack_from('<Q', original, tensor_type + 4)
        if offset > relative:
            struct.pack_into('<Q', header, tensor_type + 4, offset - occupied)
    del header[start:finish]
    struct.pack_into('<Q', header, 8, len(index) - 1)
    header.extend(bytes(aligned32(len(header)) - len(header)))
    base = aligned32(end)
    tied = directory / 'clasificador compartido.gguf'
    tied.write_bytes(header + original[base:base + relative] + original[base + relative + occupied:])
    require('OK | 4096 logits' in success(run(exe, '--test-gguf', tied)), 'Falló el clasificador compartido')
    print('OK | Llama F32 sin output.weight usa el embedding como clasificador')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', nargs='?', type=Path, default=ROOT / 'Build/Tiznara_win64.exe')
    exe = parser.parse_args().exe.resolve()
    output = success(run(exe, '--test-stories15m'))
    checks = re.findall(r'(?m)^OK \| 160000 logits .* \| ganadores 5/5$', output)
    require(len(checks) == 2, output)
    print(output.rstrip())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        verify_console(exe, root)
        verify_weight_checks(exe, root)


if __name__ == '__main__':
    main()
