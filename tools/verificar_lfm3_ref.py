"""Comprueba los artefactos CPU de LFM3 y sus invariantes sin ejecutar Tiznara."""
import argparse
import json
from pathlib import Path
import struct

from gguf import GGMLQuantizationType, GGUFReader, dequantize
import numpy as np

from auditar_lfm3 import NAME, ROOT, audit, require

PREFIX = 'lfm3-q4_0-'
LAYER = 'model.layers.{}.'
INPUT = [124894, 13641, 3879, 267, 893]
CHAT = [124894, 124899, 5922, 207, 94866, 1049, 63532, 22, 124900, 207, 124899, 63514, 207, 124901, 124902]


def read_output(directory, summary):
    io = json.loads((directory / (PREFIX + 'io.json')).read_text(encoding='utf-8'))
    raw = (directory / (PREFIX + 'logits.bin')).read_bytes()
    positions, vocab = struct.unpack_from('<2I', raw)
    require((positions, vocab) == (len(INPUT), 128000) and len(raw) == 8 + positions * 4 * (1 + vocab),
            'Tamaño de logits incoherente')
    rows = np.frombuffer(raw, dtype=[('token', '<i4'), ('logits', '<f4', (vocab,))], offset=8)
    require(rows['token'].tolist() == io['input_ids'] == INPUT and np.isfinite(rows['logits']).all(), 'Logits o IDs inválidos')
    require(rows['logits'].argmax(axis=1).tolist() == io['next_token_argmax'] and
            io['greedy_ids'][0] == io['next_token_argmax'][-1], 'Ganadores divergentes')
    require(io['chat'] == summary['chat'] and io['chat_ids'] == CHAT and (io['bos'], io['eos']) == (124894, 124900) and
            not summary['add_bos'] and not summary['add_eos'], 'IDs del formato de prompt distintos')
    require(io['tokenizer_cases'][0]['ids'] == [] and all(case['text'] == case['decoded'] for case in io['tokenizer_cases']),
            'Casos de tokenización o decodificación inesperados')
    require(io['chat_greedy_ids'] and all(0 <= id < vocab for id in io['chat_greedy_ids']) and
            (io['requested_context'], io['effective_context']) == (128, 256), 'Continuación o contexto inválidos')
    print(f'OK | {positions*vocab} logits finitos, {positions} ganadores e IDs de texto/chat comprobados')
    return io


def read_trace(directory, positions, count):
    raw = (directory / (PREFIX + 'states.bin')).read_bytes()
    require(raw[:8] == b'LFMT\x01\x00\x00\x00', 'Cabecera de traza distinta')
    trace = [dict() for _ in range(positions)]
    at = 8
    seen = 0
    while at < len(raw):
        pos, length = struct.unpack_from('<2I', raw, at)
        at += 8
        name = raw[at:at + length].decode('ascii')
        at += length
        shape = struct.unpack_from('<4I', raw, at)
        at += 16
        size = int(np.prod(shape, dtype='int64'))
        require(pos < positions and 0 < size <= 16384 and name not in trace[pos], 'Descriptor de traza inválido')
        values = np.frombuffer(raw, dtype='<f4', count=size, offset=at)
        at += 4 * size
        require(np.isfinite(values).all(), f'Activación no finita: {name}')
        trace[pos][name] = values.reshape(tuple(reversed(shape)))
        seen += 1
    require(at == len(raw) and seen == count == positions * 52, 'Cobertura de traza inesperada')
    require(all(row.keys() == trace[0].keys() for row in trace), 'Falta algún nodo en una posición')
    return trace


def verify_trace(trace, t):
    def norm(x, weights):
        return x * weights / np.sqrt(np.mean(x.astype('float64') ** 2) + 1e-5)

    def near(actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=5e-6)

    for pos, row in enumerate(trace):
        for layer in range(24):
            require(row[f'l_out-{layer}'].shape == (1, 1, 1, 2048), 'Residual con forma inesperada')
        conv = row['conv_context-0'].reshape(2048, 7)
        b, c, x = row[LAYER + 'conv.in_proj-0'].reshape(3, 2048)
        np.testing.assert_array_equal(conv[:, -1], b * x)
        if pos == 0:
            require(not np.any(conv[:, :-1]), 'Estado inicial de convolución no nulo')
        else:
            np.testing.assert_array_equal(conv[:, :-1], trace[pos - 1]['conv_context-0'].reshape(2048, 7)[:, 1:])
        near(row[LAYER + 'conv.conv-0'].ravel(), (conv * t['blk.0.shortconv.conv.weight'].data).sum(axis=1))
        near(row[LAYER + 'operator_norm-0'].ravel(), norm(row['model.embed_tokens'].ravel(), t['blk.0.attn_norm.weight'].data))
        for layer, out_node in [(0, 'conv.out_proj'), (2, 'self_attn.out_proj'), (4, 'self_attn.out_proj')]:
            w = t[f'blk.{layer}.post_attention_norm.weight'].data
            near(row[LAYER + f'post_operator_norm-{layer}'].ravel(), norm(row[LAYER + f'{out_node}-{layer}'].ravel(), w))
        residual = row['model.embed_tokens'].ravel() + row[LAYER + 'post_operator_norm-0'].ravel()
        near(row[LAYER + 'ffn_norm-0'].ravel(), norm(residual, t['blk.0.ffn_norm.weight'].data))
        near(row['l_out-0'].ravel(), residual + row[LAYER + 'post_ffn_norm-0'].ravel())
        near(row['result_norm'].ravel(), norm(row['l_out-23'].ravel(), t['output_norm.weight'].data))
        for layer, base in [(2, 1e6), (4, 1e4)]:
            gate = row[LAYER + f'self_attn.gate-{layer}'].ravel()
            require(gate.size == 16 and ((0 <= gate) & (gate <= 1)).all(), 'Sigmoide de 16 cabezas inválida')
            factors = t['rope_freqs.weight'].data if layer == 2 else 1
            angle = pos * base ** (-2 * np.arange(64) / 128) / factors
            for head, count in [('q', 16), ('k', 4)]:
                pre = row[LAYER + f'self_attn.{head}_layernorm-{layer}'].reshape(count, 128)
                post = row[f'rope_{head}-{layer}'].reshape(count, 128)
                a, b = pre[:, :64], pre[:, 64:]
                near(post[:, :64], a * np.cos(angle) - b * np.sin(angle))
                near(post[:, 64:], a * np.sin(angle) + b * np.cos(angle))
    print(f'OK | {len(trace)*52} estados; 24 capas, historial causal, orden de normas y RoPE NEOX global/SWA')


def verify_q6k(directory, model):
    raw = (directory / (PREFIX + 'q6_k.bin')).read_bytes()
    require(raw[:12] == b'Q6KR\x01\x00\x00\x00\x03\x00\x00\x00' and len(raw) == 12 + 3 * (8 + 210 + 1024),
            'Formato del fixture Q6_K inesperado')
    at = 12
    with model.open('rb') as file:
        for expected in [(0, 0), (124894, 7), (127999, 7)]:
            row, block = struct.unpack_from('<2I', raw, at)
            require((row, block) == expected, 'Fila/bloque Q6_K inesperado')
            packed = raw[at + 8:at + 218]
            file.seek(8255776 + (row * 8 + block) * 210)
            require(file.read(210) == packed, 'Bloque Q6_K distinto del GGUF')
            expanded = np.frombuffer(raw, dtype='<f4', count=256, offset=at + 218)
            actual = dequantize(np.frombuffer(packed, dtype='uint8'), GGMLQuantizationType.Q6_K)
            np.testing.assert_array_equal(expanded, actual)
            at += 1242
    print('OK | 768 pesos Q6_K exactos entre GGML C, gguf-py y el GGUF de origen')

    rows_fixture = (directory / (PREFIX + 'q6_k-rows.bin')).read_bytes()
    first, rows, columns = struct.unpack_from('<3I', rows_fixture, 8)
    require(rows_fixture[:8] == b'Q6RR\x01\x00\x00\x00' and (first, rows, columns) == (124893, 2, 2048),
            'Cabecera de filas Q6_K inesperada')
    row_bytes = columns // 256 * 210
    packed_end = 20 + rows * row_bytes
    require(len(rows_fixture) == packed_end + rows * columns * 4, 'Tamaño de filas Q6_K inesperado')
    packed = rows_fixture[20:packed_end]
    with model.open('rb') as file:
        file.seek(8255776 + first * row_bytes)
        require(file.read(rows * row_bytes) == packed, 'Filas Q6_K distintas del GGUF')
    actual = dequantize(np.frombuffer(packed, dtype='uint8').reshape(rows, row_bytes), GGMLQuantizationType.Q6_K)
    expected = np.frombuffer(rows_fixture, dtype='<f4', offset=packed_end).reshape(rows, columns)
    np.testing.assert_array_equal(expected, actual)
    print('OK | dos filas Q6_K de 2048 pesos exactos entre GGML C, gguf-py y el GGUF de origen')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'models' / NAME)
    p.add_argument('--reference', type=Path, default=ROOT / 'reference' / 'lfm3')
    args = p.parse_args()
    summary, _ = audit(args.model, None)
    io = read_output(args.reference, summary)
    trace = read_trace(args.reference, len(io['input_ids']), io['trace_records'])
    reader = GGUFReader(args.model)
    verify_trace(trace, {tensor.name: tensor for tensor in reader.tensors})
    verify_q6k(args.reference, args.model)


if __name__ == '__main__':
    main()
