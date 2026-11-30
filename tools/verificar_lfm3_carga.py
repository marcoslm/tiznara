"""Comprueba la carga residente LFM3 y el rechazo de GGUF incompatibles."""
import argparse
from pathlib import Path
import re
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/LFM3-1.7B-Q4_0.gguf'
HEADER_BYTES = 8247328
FILE_BYTES = 1049615648


def run(exe, model):
    return subprocess.run([exe, '--test-lfm3-load', model], capture_output=True, encoding='utf-8', timeout=120)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def check_load(exe, model):
    result = run(exe, model)
    text = result.stdout
    peak = re.search(r'(?m)^LFM3_LOAD single_bytes=1050127616 packed_q4_bytes=824776704 peak_private=(\d+)$', text)
    require(result.returncode == 0 and '287 tensores | 4096 pesos de embedding exactos' in text and peak,
            f'Falló la carga del modelo: {result.returncode}\n{text}\n{result.stderr}')
    require(0 < int(peak[1]) <= (5 << 29), f'Pico privado fuera del presupuesto: {peak[1]} bytes')
    print(text.rstrip())


def check_rejections(exe, model, scratch):
    with model.open('rb') as stream:
        header = stream.read(HEADER_BYTES)
    require(model.stat().st_size == FILE_BYTES and len(header) == HEADER_BYTES, 'Tamaño distinto del GGUF auditado')

    def after_name(name):
        text = name.encode('ascii')
        needle = struct.pack('<Q', len(text)) + text
        at = header.index(needle) + len(needle)
        require(header.find(needle, at) == -1, f'Nombre ambiguo: {name}')
        return at

    def type_at(name):
        at = after_name(name)
        rank, = struct.unpack_from('<I', header, at)
        return at + 4 + 8 * rank

    embedding = type_at('token_embd.weight')
    ffn = type_at('blk.0.ffn_down.weight')
    norm = type_at('output_norm.weight')
    rope = type_at('rope_freqs.weight')
    window = after_name('lfm3.attention.sliding_window_pattern')
    # Se usa solo el índice real. No se copia ni se modifica el GGUF de origen.
    # Los tests de datos no finitos fallan antes de necesitar pesos auténticos.
    cases = [
        ('truncado', FILE_BYTES - 1, [], 'Archivo truncado en tensor'),
        ('tipo Q6_K', FILE_BYTES, [('<I', embedding, 2)], 'Tipo incompatible para LFM3: token_embd.weight'),
        ('forma Q4_0', FILE_BYTES, [('<Q', ffn - 16, 7679)], 'Forma incompatible: blk.0.ffn_down.weight'),
        ('solapamiento', FILE_BYTES, [('<Q', rope + 4, 0)], 'Tensores solapados'),
        ('patrón SWA', FILE_BYTES, [('<B', window + 4 + 12 + 4, 0)], 'Patrón de atención de ventana incompatible: capa 4'),
        ('F32 infinito', FILE_BYTES, [('<I', HEADER_BYTES + struct.unpack_from('<Q', header, norm + 4)[0], 0x7f800000)], 'Peso F32 no finito: output_norm.weight'),
        ('Q6_K NaN', FILE_BYTES, [('<H', HEADER_BYTES + struct.unpack_from('<Q', header, embedding + 4)[0] + 208, 0x7c01)], 'Escala Q6_K no finita: token_embd.weight'),
        ('Q4_0 infinito', FILE_BYTES, [('<H', HEADER_BYTES + struct.unpack_from('<Q', header, ffn + 4)[0], 0x7c00)], 'Escala Q4_0 no finita: blk.0.ffn_down.weight'),
    ]
    for name, size, changes, expected in cases:
        with scratch.open('wb') as stream:
            stream.write(header)
            stream.truncate(size)
            for fmt, at, value in changes:
                stream.seek(at)
                stream.write(struct.pack(fmt, value))
        result = run(exe, scratch)
        require(result.returncode == 1 and expected in result.stdout,
                f'{name}: código {result.returncode}; se esperaba {expected!r}\n{result.stdout}\n{result.stderr}')
        print(f'OK | rechazo | {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', nargs='?', type=Path, default=ROOT / 'Build/Tiznara_win64.exe')
    parser.add_argument('--model', type=Path, default=MODEL)
    args = parser.parse_args()
    exe, model = args.exe.resolve(), args.model.resolve()
    check_load(exe, model)
    with tempfile.TemporaryDirectory() as folder:
        check_rejections(exe, model, Path(folder) / 'variante incompatible.gguf')


if __name__ == '__main__':
    main()
