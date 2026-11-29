"""Coteja bloques y logits Q4_0; comprueba consola aislada y entradas inválidas."""
import math
from pathlib import Path
import re
import shutil
from struct import iter_unpack, pack_into
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(exe, *args, **kwargs):
    return subprocess.run([exe, *args], capture_output=True, timeout=30, **kwargs)


def check(exe, marker, *args):
    result = run(exe, *args, check=True)
    if marker not in result.stdout:
        raise ValueError(f'Falta {marker!r} en {result.stdout!r}')
    return result.stdout


def compare_c_references():
    ref = ROOT / 'reference'
    f32, q4 = ((ref / name).read_bytes() for name in
               ('stories260K-logits.bin', 'stories260K-q4_0-logits.bin'))
    expected_size = 8 + 8 * (1 + 512) * 4
    if len(f32) != expected_size or len(q4) != expected_size or f32[:8] != q4[:8]:
        raise ValueError('Las referencias no tienen el mismo perfil')
    layout = '<i512f'
    delta, winners = [], 0
    for (token, *full), (q4_token, *quantized) in zip(iter_unpack(layout, f32[8:]), iter_unpack(layout, q4[8:])):
        if token != q4_token:
            raise ValueError('Los IDs de entrada difieren entre las referencias')
        winners += max(range(512), key=full.__getitem__) == max(range(512), key=quantized.__getitem__)
        delta.extend(a - b for a, b in zip(full, quantized))
    print(f'C Q4_0 frente a C F32 | max {max(map(abs, delta)):.9g} | '
          f'RMS {math.sqrt(sum(d*d for d in delta)/len(delta)):.9g} | ganadores iguales {winners}/8')


def main():
    exe = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'Build/Tiznara_win64.exe'
    fixture = ROOT / 'models/stories260K-q4_0.gguf'
    for option, marker in [('--test-q4-blocks', b'128 pesos exactos'), ('--test-gguf-q4_0', b'OK | 4096 logits')]:
        args = (option, fixture) if option == '--test-gguf-q4_0' else (option,)
        print(check(exe, marker, *args).decode('utf-8').strip())
    compare_c_references()
    listing = check(exe, b'48 tensores', '--gguf', fixture)
    if listing.count(b' | Q4_0 (2) | ') != 32 or listing.count(b' | F32 (0) | ') != 16:
        raise ValueError('Perfil mixto Q4_0/F32 inesperado')
    match = re.search(rb'token_embd\.weight \| \[64 x 512\] \| Q4_0 \(2\) \| 0 \| (\d+)', listing)
    if not match:
        raise ValueError('No se encontró el embedding Q4_0')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = root / exe.name
        shutil.copy2(exe, target)
        models = root / 'models'
        models.mkdir()
        shutil.copy2(fixture, models)
        out = run(target, '--stories-gguf-q4_0', input=b'Once upon a time\n/salir\n', check=True).stdout
        if (not out.startswith(b'Stories260K GGUF Q4_0') or b'IDs de entrada  1 403 407 261 378' not in out
                or not re.search(rb'IDs generados   \d+', out)):
            raise ValueError('La consola aislada no generó tokens Q4_0')

        original = fixture.read_bytes()
        down = b'blk.0.ffn_down.weight'
        type_offset = original.index(down) + len(down) + 4 + 2 * 8
        for fmt, offset, value, marker in [('<H', int(match[1]), 0x7c00, b'Escala Q4_0 no finita'),
                                           ('<I', type_offset, 2, b'Fila Q4_0 incompatible')]:
            modified = bytearray(original)
            pack_into(fmt, modified, offset, value)
            damaged = root / 'archivo invalido.gguf'
            damaged.write_bytes(modified)
            bad = run(exe, '--test-gguf-q4_0', damaged)
            if bad.returncode != 1 or marker not in bad.stdout:
                raise ValueError(f'No se rechazó el archivo incompatible: {bad.stdout!r}')
    print('OK | 32 tensores Q4_0, 16 F32, consola con un GGUF y dos entradas inválidas rechazadas')


if __name__ == '__main__':
    main()
