"""Referencia NumPy del recorrido LFM3 completo, leyendo el GGUF por tensor."""
import argparse
import hashlib
from pathlib import Path
import struct

from gguf import GGUFReader, dequantize
import numpy as np

from auditar_lfm3 import NAME, ROOT, SHA256
from referencia_lfm3_atencion import attention_layer, norm
from verificar_lfm3_ref import INPUT


def conv_layer(tensors, x, layer):
    def load(suffix):
        t = tensors[f'blk.{layer}.{suffix}.weight']
        return dequantize(t.data, t.tensor_type)

    op_norm, op_post, ffn_norm, ffn_post = map(load, ('attn_norm', 'post_attention_norm', 'ffn_norm', 'post_ffw_norm'))
    inp, kernel, out = map(load, ('shortconv.in_proj', 'shortconv.conv', 'shortconv.out_proj'))
    gate, up, down = map(load, ('ffn_gate', 'ffn_up', 'ffn_down'))
    b, c, v = np.split(norm(x, op_norm) @ inp.T, 3, axis=1)
    bx = np.pad(b * v, ((6, 0), (0, 0)))
    filtered = np.stack([(bx[pos:pos + 7].T * kernel).sum(axis=1) for pos in range(len(x))])
    residual = x + norm((filtered * c) @ out.T, op_post)
    ffn = norm(residual, ffn_norm)
    g = ffn @ gate.T
    return residual + norm((g / (1 + np.exp(-g)) * (ffn @ up.T)) @ down.T, ffn_post)


def export(model, directory):
    with model.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise ValueError('SHA-256 del GGUF original inesperado')
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    embed = tensors['token_embd.weight']
    x = dequantize(embed.data[INPUT], embed.tensor_type)
    trace_path = directory / 'lfm3-f32-states.bin'
    logits_path = directory / 'lfm3-f32-logits.bin'
    if trace_path.exists() or logits_path.exists():
        raise FileExistsError('Las referencias de salida ya existen')
    with trace_path.open('xb') as trace:
        trace.write(b'LFMT' + struct.pack('<I', 1))

        def emit(name, states):
            label = name.encode('ascii')
            for pos, value in enumerate(states):
                data = np.asarray(value, dtype='<f4')
                if data.shape != (2048,) or not np.isfinite(data).all():
                    raise ValueError(f'Activación inválida: {name} ({pos})')
                trace.write(struct.pack('<II', pos, len(label)) + label)
                trace.write(struct.pack('<4I', data.size, 1, 1, 1))
                trace.write(data.tobytes())

        for layer in range(24):
            if layer < 2 or layer % 2:
                x = conv_layer(tensors, x, layer)
            else:
                x = np.stack([nodes[f'l_out-{layer}'] for _, nodes in attention_layer(tensors, x, layer)])
            emit(f'l_out-{layer}', x)
        x = norm(x, tensors['output_norm.weight'].data)
        emit('result_norm', x)

    vocab = embed.data.shape[0]
    logits = np.empty((len(INPUT), vocab), dtype='<f4')
    # Proyección ligada al embedding; desempaqueta por tramos, no 1 GiB de una vez.
    for start in range(0, vocab, 2048):
        rows = dequantize(embed.data[start:start + 2048], embed.tensor_type)
        logits[:, start:start + len(rows)] = x @ rows.T
    if not np.isfinite(logits).all():
        raise ValueError('Logits no finitos')
    with logits_path.open('xb') as output:
        output.write(struct.pack('<2I', len(INPUT), vocab))
        for token, row in zip(INPUT, logits):
            output.write(struct.pack('<I', token) + row.tobytes())
    print('Ganadores F32:', logits.argmax(axis=1).tolist())
    for path in (trace_path, logits_path):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_directory', type=Path)
    parser.add_argument('--model', type=Path, default=ROOT / 'models' / NAME)
    args = parser.parse_args()
    export(args.model, args.output_directory)
