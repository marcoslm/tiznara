"""Comprueba las rutas Q4_0 compacta y Single sobre los mismos GGUF."""
import argparse
from pathlib import Path
import shutil
import struct
import tempfile

from verificar_stories15m import ROOT, aligned32, require, run, success, tensor_index

MODEL260 = ROOT / 'models/stories260K-q4_0.gguf'
MODEL15 = ROOT / 'models/stories15M-q4_0.gguf'


def compare_logits(exe):
    for command, count, marker in (
        ('--test-q4-rows', 1, '2 productos y 128 pesos de embedding exactos'),
        ('--test-q4-parity', 2, 'logits exactos | Q4_0 compacto frente a Single'),
        ('--test-gguf-q4_0-compact', 1, 'OK | 4096 logits'),
        ('--test-stories15m-compact', 2, 'OK | 160000 logits'),
    ):
        output = success(run(exe, command))
        require(output.count(marker) == count, output)
        print(output.rstrip())


def content(output):
    at = output.index('> IDs de entrada')
    require('IDs generados' in output[at:] and '\nContinuación\n' in output[at:], output)
    return output[at:]


def compare_console(exe, root):
    isolated = root / 'consola'
    models = isolated / 'models'
    models.mkdir(parents=True)
    target = isolated / exe.name
    shutil.copy2(exe, target)
    for model, name in ((MODEL260, 'stories-gguf-q4_0'), (MODEL15, 'stories15m')):
        shutil.copy2(model, models)
        text = ['Once upon a time']
        single = success(run(target, '--' + name, lines=text))
        compact = success(run(target, '--' + name + '-compact', lines=text))
        require('Q4_0 compacto' in compact and content(single) == content(compact), name)
        print(f'OK | {name}: mismos IDs y texto completo con solo EXE y GGUF')

    # Daña solo la copia aislada de 15M: el cambio falla después de reservar
    # el nuevo modelo, y la ranura fallida debe poder reutilizarse.
    damaged = models / MODEL15.name
    original = bytearray(damaged.read_bytes())
    index, end = tensor_index(original)
    _, embedding_at, _ = index['token_embd.weight']
    relative, = struct.unpack_from('<Q', original, embedding_at + 4)
    struct.pack_into('<H', original, aligned32(end) + relative, 0x7c00)
    damaged.write_bytes(original)
    switched = success(run(target, '--stories-gguf-q4_0-compact', lines=[
        '/modelo stories15m-compact', '/modelo', '/modelo stories-gguf-q4_0',
        '/modelo stories-gguf-q4_0-compact', 'Once upon a time',
    ]))
    require('Escala Q4_0 no finita: token_embd.weight' in switched and
            switched.count('> Stories260K GGUF Q4_0 (inglés) | Q4_0 compacto') == 2, switched)
    same = success(run(target, '--stories-gguf-q4_0-compact', lines=['Once upon a time']))
    require(content(switched) == content(same), switched)
    print('OK | cambio de ranura conserva el modelo anterior si falla la carga')


def verify_compact_loader(exe, root):
    original = MODEL260.read_bytes()
    index, end = tensor_index(original)
    base = aligned32(end)
    start, kind_at, finish = index['output.weight']
    kind, relative = struct.unpack_from('<IQ', original, kind_at)
    cols, rows = struct.unpack_from('<QQ', original, kind_at - 16)
    _, embedding_at, _ = index['token_embd.weight']
    embedding_kind, embedding_pos = struct.unpack_from('<IQ', original, embedding_at)
    require(kind == embedding_kind == 2 and (cols, rows) == (64, 512), 'Formato inesperado')
    size = cols * rows // 32 * 18
    embedding = base + embedding_pos
    output = base + relative
    require(original[embedding:embedding + size] == original[output:output + size], 'GGUF sin salida idéntica')

    # Conserva payloads y offsets del resto de tensores según la alineación GGUF.
    occupied = aligned32(size)
    header = bytearray(original[:end])
    for _, tensor_type, _ in index.values():
        offset, = struct.unpack_from('<Q', original, tensor_type + 4)
        if offset > relative:
            struct.pack_into('<Q', header, tensor_type + 4, offset - occupied)
    del header[start:finish]
    struct.pack_into('<Q', header, 8, len(index) - 1)
    header.extend(bytes(aligned32(len(header)) - len(header)))
    tied = root / 'clasificador compacto compartido.gguf'
    tied.write_bytes(header + original[base:output] + original[output + occupied:])
    out = success(run(exe, '--test-gguf-q4_0-compact', tied))
    require('OK | 4096 logits' in out, out)
    print('OK | embedding compacto compartido como clasificador sin output.weight')

    changed = bytearray(original)
    struct.pack_into('<H', changed, embedding + size - 18, 0x7c00)
    bad = root / 'escala no finita.gguf'
    bad.write_bytes(changed)
    failure = run(exe, '--test-gguf-q4_0-compact', bad)
    require(failure.returncode == 1 and 'Escala Q4_0 no finita: token_embd.weight' in failure.stdout,
            failure.stdout)
    print('OK | escala compacta infinita en la última fila rechazada al cargar')


def verify_mixed_layer(exe, root):
    # El tipo es por tensor, no por grupo: expande una sola proyección Q.
    original = MODEL260.read_bytes()
    index, end = tensor_index(original)
    base = aligned32(end)
    _, field, _ = index['blk.1.attn_q.weight']
    kind, offset = struct.unpack_from('<IQ', original, field)
    require(kind == 2, 'La proyección de prueba no es Q4_0')
    cols, rows = struct.unpack_from('<QQ', original, field - 16)
    packed_size = cols * rows // 32 * 18
    payload = original[base + offset:base + offset + packed_size]
    expanded = bytearray()
    for at in range(0, packed_size, 18):
        scale, = struct.unpack_from('<e', payload, at)
        nibbles = payload[at + 2:at + 18]
        expanded += struct.pack('<32f', *((n - 8) * scale for n in [b & 15 for b in nibbles] + [b >> 4 for b in nibbles]))

    shift = aligned32(len(expanded)) - aligned32(packed_size)
    header = bytearray(original[:base])
    struct.pack_into('<I', header, field, 0)
    for _, descriptor, _ in index.values():
        old, = struct.unpack_from('<Q', original, descriptor + 4)
        if old > offset:
            struct.pack_into('<Q', header, descriptor + 4, old + shift)
    mixed = root / 'proyección de una capa F32.gguf'
    mixed.write_bytes(header + original[base:base + offset] + expanded +
                      bytes(aligned32(len(expanded)) - len(expanded)) + original[base + offset + aligned32(packed_size):])
    original_result = success(run(exe, '--test-gguf-q4_0-compact')).splitlines()[-1]
    result = success(run(exe, '--test-gguf-q4_0-compact', mixed)).splitlines()[-1]
    require('OK | 4096 logits' in result and result == original_result, result)
    print('OK | misma referencia con proyección Q F32 en una capa y Q4_0 en las demás')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', nargs='?', type=Path, default=ROOT / 'Build/Tiznara_win64.exe')
    exe = parser.parse_args().exe.resolve()
    compare_logits(exe)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        verify_compact_loader(exe, root)
        verify_mixed_layer(exe, root)
        compare_console(exe, root)


if __name__ == '__main__':
    main()
