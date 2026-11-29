"""Genera el GGUF de prueba F16 y, opcionalmente, el checkpoint para llama2.c."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from struct import iter_unpack, pack, pack_into, unpack_from

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = '047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b'
CHECKPOINT_SHA = 'b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696'
ALIGNMENT = 32


def pinned_file(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'No coincide la huella del fixture: {path}')
    return data


def aligned(offset):
    return (offset + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def half_bytes(data):
    # 'e' serializa como IEEE 754 binary16 redondeado al valor más cercano.
    return b''.join(pack('<e', value) for (value,) in iter_unpack('<f', data))


def encode_f16(data, cols):
    return 1, half_bytes(data)


def make_gguf(data, encode_matrix=encode_f16):
    offset = 24

    def read(fmt):
        nonlocal offset
        value, = unpack_from('<' + fmt, data, offset)
        offset += {'I': 4, 'Q': 8}[fmt]
        return value

    def string():
        nonlocal offset
        size = read('Q')
        start = offset
        offset += size
        return data[start:offset]

    # El hash fija el perfil y la alineación. No es un conversor GGUF general.
    tensors, metadata = unpack_from('<QQ', data, 8)
    for _ in range(metadata):
        string()
        kind = read('I')
        if kind == 8:
            string()
        elif kind in (4, 6):
            offset += 4
        elif kind == 9:
            item, count = read('I'), read('Q')
            if item == 8:
                for _ in range(count):
                    string()
            elif item in (5, 6):
                offset += count * 4
            else:
                raise ValueError(f'Tipo de array inesperado: {item}')
        else:
            raise ValueError(f'Tipo de metadato inesperado: {kind}')

    descriptors = []
    for _ in range(tensors):
        name = string()
        rank = read('I')
        dims = tuple(read('Q') for _ in range(rank))
        descriptor = offset
        kind, start = read('I'), read('Q')
        if kind != 0:
            raise ValueError(f'No es F32: {name!r}')
        descriptors.append((descriptor, dims, start))

    base = aligned(offset)
    result = bytearray(data[:base])
    for descriptor, dims, start in descriptors:
        result.extend(bytes(aligned(len(result)) - len(result)))
        weights = data[base + start:base + start + 4 * math.prod(dims)]
        kind, payload = encode_matrix(weights, dims[0]) if len(dims) == 2 else (0, weights)
        pack_into('<IQ', result, descriptor, kind, len(result) - base)
        result.extend(payload)
    return result


def round_f16(data, cols):
    return b''.join(pack('<f', value) for (value,) in iter_unpack('<e', half_bytes(data)))


def rounded_checkpoint(data, round_matrix=round_f16):
    # Leer el layout v0 por separado; llama2.c no leerá ni el GGUF ni el motor twinBASIC.
    w, h, layers, heads, kv_heads, vocab, _ = unpack_from('<7i', data)
    kv = w // heads * kv_heads
    offset = 28
    result = bytearray(data)
    for cols, size in [(w, w * vocab), (0, layers * w), (w, layers * w * w),
                       (w, layers * w * kv), (w, layers * w * kv),
                       (w, layers * w * w), (0, layers * w),
                       (w, layers * w * h), (h, layers * w * h), (w, layers * w * h)]:
        end = offset + 4 * size
        if cols:
            result[offset:end] = round_matrix(data[offset:end], cols)
        offset = end
    return result  # Norma final y tablas RoPE intactas; salida ligada al embedding.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Ruta de salida opcional del v0 redondeado')
    args = parser.parse_args()
    models = ROOT / 'models'
    target = models / 'stories260K-f16.gguf'
    result = make_gguf(pinned_file(models / 'stories260K.gguf', SOURCE_SHA))
    target.write_bytes(result)
    print(f'{target}: {len(result)} bytes, SHA-256 {sha256(result).hexdigest()}')
    if args.checkpoint:
        args.checkpoint.write_bytes(rounded_checkpoint(pinned_file(models / 'stories260K.bin', CHECKPOINT_SHA)))


if __name__ == '__main__':
    main()
