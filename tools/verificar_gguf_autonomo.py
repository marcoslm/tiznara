"""Compara la consola v0 con un directorio que solo contiene EXE y GGUF."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'Build/Tiznara_win64.exe'


def generation(exe, prompt, *options):
    output = subprocess.run([exe, *options], input=(prompt + '\n/salir\n').encode(),
                            cwd=exe.parent, capture_output=True, check=True, timeout=30).stdout
    title = b'Stories260K GGUF F32' if options else b'Stories260K ('
    start = output.index(b'> IDs de entrada')
    if not output.startswith(title) or b'IDs generados' not in output[start:]:
        raise ValueError('No se obtuvo la salida de consola esperada')
    return output[start:]


with tempfile.TemporaryDirectory() as tmp:
    isolated = Path(tmp)
    target = isolated / EXE.name
    shutil.copy2(EXE, target)
    (isolated / 'models').mkdir()
    shutil.copy2(ROOT / 'models/stories260K.gguf', isolated / 'models')
    for prompt in ('Once upon a time', '  Once  upon', 'niño 🐈', '', '/ids 1 0 2 13 198 180'):
        if generation(EXE, prompt) != generation(target, prompt, '--stories-gguf'):
            raise ValueError(f'Difieren los IDs o el texto para {prompt!r}')
    print('OK | consola con solo EXE y GGUF | 5 entradas iguales byte a byte frente a v0')
