"""Verifica el fixture F16 ya generado, el efecto del redondeo y un rechazo."""
import math
from pathlib import Path
import re
import shutil
from struct import iter_unpack, pack_into, unpack_from
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def reference(name):
    data = (ROOT / 'reference' / f'{name}-logits.bin').read_bytes()
    positions, vocab = unpack_from('<ii', data)
    return list(iter_unpack('<i' + 'f' * vocab, data[8:])), positions, vocab


def main():
    exe = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'Build/Tiznara_win64.exe'
    fixture = ROOT / 'models/stories260K-f16.gguf'
    test = subprocess.check_output([exe, '--test-gguf-f16', fixture], timeout=30)
    if b'OK | 4096 logits' not in test:
        raise ValueError('No pasó el cotejo numérico F16')
    print(test.decode('utf-8').strip())

    f32, n, vocab = reference('stories260K')
    f16, m, half_vocab = reference('stories260K-f16')
    if (n, m, vocab, half_vocab, len(f32), len(f16)) != (8, 8, 512, 512, 8, 8):
        raise ValueError('Tamaño inesperado en las referencias')
    delta = []
    winners = 0
    for (token, *full), (half_token, *half) in zip(f32, f16):
        if token != half_token:
            raise ValueError('Se necesitan los mismos IDs de entrada para aislar el redondeo')
        winners += max(range(vocab), key=full.__getitem__) == max(range(vocab), key=half.__getitem__)
        delta.extend(a - b for a, b in zip(full, half))
    print(f'C F16 frente a C F32 | max {max(map(abs, delta)):.9g} | '
          f'RMS {math.sqrt(sum(d*d for d in delta)/len(delta)):.9g} | ganadores iguales {winners}/{n}')

    listing = subprocess.check_output([exe, '--gguf', fixture], timeout=30)
    if listing.count(b' | F16 (1) | ') != 37 or listing.count(b' | F32 (0) | ') != 11:
        raise ValueError('Se esperaban 37 matrices F16 y 11 vectores F32')
    match = re.search(rb'token_embd\.weight \| \[64 x 512\] \| F16 \(1\) \| 0 \| (\d+)', listing)
    if not match:
        raise ValueError('No se encontró el embedding F16')
    damaged = bytearray(fixture.read_bytes())
    pack_into('<H', damaged, int(match[1]), 0x7C00)  # +Inf
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / exe.name
        shutil.copy2(exe, target)
        models = Path(tmp) / 'models'
        models.mkdir()
        shutil.copy2(fixture, models)
        console = subprocess.run([target, '--stories-gguf-f16'], input=b'Once upon a time\n/salir\n',
                                 capture_output=True, check=True, timeout=30).stdout
        if (not console.startswith(b'Stories260K GGUF F16')
                or b'IDs de entrada  1 403 407 261 378' not in console
                or not re.search(rb'IDs generados   \d+(?: \d+){63}\r?\n', console)):
            raise ValueError('No generó texto la consola F16 aislada')

        path = Path(tmp) / 'no finito.gguf'
        path.write_bytes(damaged)
        bad = subprocess.run([exe, '--test-gguf-f16', path], capture_output=True, timeout=30)
        if bad.returncode != 1 or b'Peso F16 no finito: token_embd.weight' not in bad.stdout:
            raise ValueError('No se rechazó el peso F16 infinito')
    print('OK | 37 matrices F16, 11 vectores F32; consola autónoma y peso infinito rechazado')


if __name__ == '__main__':
    main()
