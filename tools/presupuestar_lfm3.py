"""Estima RAM desde la cabecera de un Q4_0 no QAD, sin leer los pesos."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import prod
from pathlib import Path
import struct
from urllib.request import Request, urlopen

REPO = 'ss-lab/LFM3-1.7B-GGUF'
REV = 'c63dfb216c89aa0d51b22ba282eae0f72d4b6fa7'
NAME = 'LFM3-1.7B-Q4_0.gguf'
URL = f'https://huggingface.co/{REPO}/resolve/{REV}/{NAME}?download=true'
FILE_BYTES = 1049615648
HEADER_BYTES = 8247328
HEADER_SHA = '1b271347c00984bef91bfc4f3e787dfe8b71c3701a899515198a59fd87b15b32'
SCALARS = dict(enumerate('BbHhIif?')) | {10: 'Q', 11: 'q', 12: 'd'}
TYPES = {0: ('F32', 1, 4), 2: ('Q4_0', 32, 18), 14: ('Q6_K', 256, 210)}
MIB = 1024**2


def read_header():
    request = Request(URL, headers={'Range': f'bytes=0-{HEADER_BYTES-1}'})
    with urlopen(request, timeout=30) as response:
        expected = f'bytes 0-{HEADER_BYTES-1}/{FILE_BYTES}'
        if response.status != 206 or response.headers.get('Content-Range') != expected:
            raise ValueError('El servidor no respetó el rango previsto; no se descarga el modelo')
        return response.read(HEADER_BYTES + 1)


def estimate(header, context):
    if len(header) != HEADER_BYTES or sha256(header).hexdigest() != HEADER_SHA:
        raise ValueError('Cabecera no coincide con el candidato presupuestado')
    stream = BytesIO(header)

    def read(fmt):
        fmt = struct.Struct('<' + fmt)
        return fmt.unpack(stream.read(fmt.size))[0]

    def string(keep=True):
        size = read('Q')
        if keep:
            return stream.read(size).decode('utf-8')
        stream.seek(size, 1)

    def value(kind, keep):
        if kind == 8:
            return string(keep)
        if kind != 9:
            return read(SCALARS[kind])
        element, count = read('I'), read('Q')
        if keep:
            return [value(element, True) for _ in range(count)]
        if element == 8:
            for _ in range(count):
                string(False)
        else:
            stream.seek(count * struct.calcsize('<' + SCALARS[element]), 1)
        return count

    if stream.read(4) != b'GGUF' or read('I') != 3:
        raise ValueError('Se esperaba GGUF little-endian v3')
    tensor_count, metadata_count = read('Q'), read('Q')
    meta = {}
    for _ in range(metadata_count):
        key, kind = string(), read('I')
        keep = key.startswith('lfm3.') or key in ('general.architecture', 'general.alignment')
        val = value(kind, keep)
        if keep or key == 'tokenizer.ggml.tokens':
            meta[key] = val

    kinds, weights, elements = Counter(), Counter(), Counter()
    biggest = ('', 0)
    end = 0
    alignment = meta.get('general.alignment', 32)
    for _ in range(tensor_count):
        name = string()
        shape = [read('Q') for _ in range(read('I'))]
        kind, block, unit = TYPES[read('I')]
        offset = read('Q')
        count = prod(shape)
        if shape[0] % block or offset % alignment or offset < end:
            raise ValueError(f'Fila o rango incompatible: {name}')
        size = count // block * unit
        kinds[kind] += 1
        weights[kind] += size
        elements[kind] += count
        end = offset + size
        if size > biggest[1]:
            biggest = (name, size)
    data_offset = (stream.tell() + alignment - 1) // alignment * alignment
    if data_offset != HEADER_BYTES or data_offset + end != FILE_BYTES:
        raise ValueError('Offsets no cuadran con el manifiesto de este archivo')

    heads = meta['lfm3.attention.head_count_kv']
    sliding = meta['lfm3.attention.sliding_window_pattern']
    width = meta['lfm3.embedding_length']
    if not 1 <= context <= min(256, meta['lfm3.context_length']):
        raise ValueError('El presupuesto de temporales solo cubre contextos iniciales de hasta 256 tokens')
    per_head = 4 * (meta['lfm3.attention.key_length'] + meta['lfm3.attention.value_length'])
    full_cells = sum(h for h, sw in zip(heads, sliding, strict=True) if not sw) * context
    sw_cells = sum(h for h, sw in zip(heads, sliding, strict=True) if sw) * min(context, meta['lfm3.attention.sliding_window'])
    state_bytes = heads.count(0) * width * (meta['lfm3.shortconv.l_cache'] - 1) * 4
    kv_bytes = (full_cells + sw_cells) * per_head

    resident = sum(weights.values())
    hybrid = resident - weights['Q6_K'] + 4 * elements['Q6_K']
    expanded = 4 * sum(elements.values())
    overhead = 128 * MIB  # Reserva para vocabulario, arranque, metadatos y heap.
    scratch = 16 * MIB   # Reserva provisional para temporales de inferencia en lote 1.
    return {'repo': REPO, 'revision': REV, 'file': NAME, 'file_bytes': FILE_BYTES, 'header_bytes': HEADER_BYTES,
            'header_sha256': HEADER_SHA, 'context': context, 'vocab': meta['tokenizer.ggml.tokens'],
            'tensor_counts': kinds, 'tensor_bytes': weights, 'parameter_count': sum(elements.values()),
            'largest_tensor': list(biggest), 'full_kv_bytes': full_cells * per_head,
            'sliding_kv_bytes': sw_cells * per_head, 'convolution_state_bytes': state_bytes,
            'overhead_bytes': overhead, 'scratch_bytes': scratch,
            'scenarios': {label: {'weights_bytes': n, 'one_copy_load_peak_bytes': n + biggest[1] + overhead,
                                  'inference_bytes': n + overhead + scratch + kv_bytes + state_bytes}
                          for label, n in [('compact', resident), ('only_q6_k_as_f32', hybrid), ('all_f32', expanded)]},
            'all_f32_with_session_copy_bytes': 2 * expanded + overhead}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contexto', type=int, default=128)
    parser.add_argument('--prefijo', type=Path, help='Leer los primeros bytes de un archivo local en vez de HTTP')
    args = parser.parse_args()
    if args.prefijo:
        with args.prefijo.open('rb') as stream:
            header = stream.read(HEADER_BYTES)
    else:
        header = read_header()
    print(json.dumps(estimate(header, args.contexto), indent=2))


if __name__ == '__main__':
    main()
