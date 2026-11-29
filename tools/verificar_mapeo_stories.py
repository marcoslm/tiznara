"""Audita los dos fixtures Stories260K; no convierte pesos ni ejecuta inferencia."""
import math
from pathlib import Path
import re
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    gguf = ROOT / 'models/stories260K.gguf'
    data = gguf.read_bytes()
    checkpoint = (ROOT / 'models/stories260K.bin').read_bytes()
    # Usar los offsets que realmente resuelve el inspector de Tiznara.
    listing = subprocess.check_output([ROOT / 'Build/Tiznara_win64.exe', '--gguf', gguf])
    index = {}
    for line in listing.decode('ascii', errors='replace').splitlines():
        match = re.fullmatch(r'(\S+) \| \[([0-9 x]+)\] \| F32 \(0\) \| \d+ \| (\d+)', line)
        if match:
            name, dims, start = match.groups()
            if name in index:
                raise ValueError(f'Descriptor repetido: {name}')
            index[name] = tuple(map(int, dims.split(' x '))), int(start)

    w, h, layers, heads, kv, vocab, ctx = struct.unpack_from('<7i', checkpoint)
    if (w, h, layers, heads, kv, vocab, ctx) != (64, 172, 5, 8, 4, 512, 512):
        raise ValueError('No es el checkpoint v0 esperado con clasificador compartido')
    if len(index) != 48:
        raise ValueError(f'Se esperaban 48 descriptores F32, hay {len(index)}')

    def compare(name, dims, source):
        actual_dims, start = index.pop(name)
        size = 4 * math.prod(dims)
        if actual_dims != dims or start + size > len(data) or source + size > len(checkpoint):
            raise ValueError(f'{name}: forma o rango incorrecto')
        if data[start:start + size] != checkpoint[source:source + size]:
            raise ValueError(f'{name}: los pesos no coinciden en orden directo')
        return size

    offset = 28
    compare('output.weight', (w, vocab), offset)  # El .bin reutiliza Embedding.
    offset += compare('token_embd.weight', (w, vocab), offset)
    key_width = w // heads * kv
    # Orden del .bin: todas las capas de cada grupo antes del grupo siguiente.
    for group, dims in [('attn_norm', (w,)), ('attn_q', (w, w)),
                        ('attn_k', (w, key_width)), ('attn_v', (w, key_width)),
                        ('attn_output', (w, w)), ('ffn_norm', (w,)),
                        ('ffn_gate', (w, h)), ('ffn_down', (h, w)), ('ffn_up', (w, h))]:
        for layer in range(layers):
            offset += compare(f'blk.{layer}.{group}.weight', dims, offset)
    offset += compare('output_norm.weight', (w,), offset)
    if index or offset + 4 * ctx * (w // heads) != len(checkpoint):
        raise ValueError('Sobran descriptores o no cuadran las tablas RoPE finales del .bin')
    print('OK | 48/48 tensores F32 | mismos bytes, incluidas Q/K y salida')


if __name__ == '__main__':
    main()
