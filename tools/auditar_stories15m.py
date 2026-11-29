"""Coteja el inspector de Tiznara con GGUFReader de la revisión fijada en Recursos."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import subprocess

from gguf import GGML_QUANT_SIZES, GGUFReader

ROOT = Path(__file__).resolve().parents[1]
SHA256 = '66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739'


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_metadata(line, field):
    key, kind, shown = line.split(' | ', 2)
    require((key, kind) == (field.name, field.types[0].name), f'Metadato distinto: {line}')
    if kind == 'ARRAY':
        require(shown == f'{field.types[1].name}[{len(field.data)}]', f'Array distinto: {line}')
    elif kind == 'FLOAT32':
        require(math.isclose(float(shown.replace(',', '.')), field.contents(), rel_tol=1e-6),
                f'Escalar distinto: {line}')
    else:
        require(shown == str(field.contents()), f'Escalar distinto: {line}')


def audit(model, exe):
    with model.open('rb') as stream:
        require(hashlib.file_digest(stream, 'sha256').hexdigest() == SHA256, 'SHA-256 inesperado')
    reader = GGUFReader(model)
    output = subprocess.check_output([exe, '--gguf', model], encoding='utf-8', timeout=30)
    header, *lines = output.splitlines()
    divider = lines.index('Tensor | dimensiones GGML | tipo (código) | byte relativo | byte absoluto')
    fields = [field for key, field in reader.fields.items() if not key.startswith('GGUF.')]
    tensors = reader.tensors
    require((len(fields), len(tensors), reader.endianess.name) == (20, 57, 'LITTLE'),
            'Cabecera de referencia inesperada')
    version = reader.fields['GGUF.version'].contents()
    require(header == f'GGUF v{version} | {len(fields)} metadatos | {len(tensors)} tensores | '
            f'alineación {reader.alignment} | datos en byte {reader.data_offset}', header)
    for line, field in zip(lines[:divider], fields, strict=True):
        check_metadata(line, field)

    kinds = Counter()
    end = reader.data_offset
    for line, tensor in zip(lines[divider + 1:], tensors, strict=True):
        shape = tuple(map(int, tensor.shape))
        kind = tensor.tensor_type
        start = tensor.data_offset
        dims = ' x '.join(map(str, shape))
        relative = start - reader.data_offset
        require(line == f'{tensor.name} | [{dims}] | {kind.name} ({kind.value}) | {relative} | {start}', line)
        block, size = GGML_QUANT_SIZES[kind]
        require(shape[0] % block == 0 and relative % reader.alignment == 0 and start >= end,
                f'Fila, alineación o solapamiento inválido: {tensor.name}')
        require(tensor.n_bytes == math.prod(shape) // block * size, f'Tamaño distinto: {tensor.name}')
        end = start + tensor.n_bytes
        kinds[kind.name] += 1
    require(end == model.stat().st_size, 'Tamaño final distinto')
    require(kinds == {'F32': 13, 'Q4_0': 43, 'Q8_0': 1}, f'Tipos inesperados: {kinds}')
    by_name = {tensor.name: tensor for tensor in tensors}
    for name, dtype in [('token_embd.weight', 'Q4_0'), ('output.weight', 'Q8_0')]:
        tensor = by_name[name]
        require(tuple(tensor.shape) == (288, 32000) and tensor.tensor_type.name == dtype, name)

    # El inspector coteja tipo y tamaño de los arrays; el lector de referencia
    # permite además examinar los valores que se usarán en el tokenizador.
    tokens, scores, types = (reader.fields[f'tokenizer.ggml.{key}'].contents()
                             for key in ('tokens', 'scores', 'token_type'))
    require(len(tokens) == len(scores) == len(types) == 32000 and all(map(math.isfinite, scores)),
            'Vocabulario inválido')
    require(tokens[:3] == ['<unk>', '<s>', '</s>'] and types == [2, 3, 3] + [6] * 256 + [1] * 31741,
            'Tipos o controles inesperados')
    require(tokens[3:259] == [f'<0x{i:02X}>' for i in range(256)], 'Tokens de byte inesperados')
    empty_ids = [i for i, piece in enumerate(tokens) if not piece]
    require(empty_ids == [30143], f'Piezas vacías inesperadas: {empty_ids}')
    normalized = [piece.replace('▁', ' ') if i >= 259 else piece for i, piece in enumerate(tokens)]
    # Sustitución usada por llama.cpp al cargar una pieza vacía.
    normalized[30143] = '[EMPTY_30143]'
    require(len(set(normalized)) == len(normalized), 'Colisión al normalizar las piezas')
    print(f'OK | {len(fields)} metadatos y {len(tensors)} tensores cotejados | {dict(kinds)}')
    print(f'Vocabulario: {dict(sorted(Counter(types).items()))}; espacio ID {tokens.index("▁")}; '
          f'máximo {max(len(piece.encode("utf-8")) for piece in tokens)} bytes; '
          f'{sum("▁" in piece for piece in tokens)} piezas con U+2581; '
          f'pieza vacía ID {empty_ids[0]}; sin colisiones tras normalizar')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, default=ROOT / 'Build/Tiznara_win64.exe')
    args = parser.parse_args()
    audit(ROOT / 'models/stories15M-q4_0.gguf', args.exe.resolve())
