"""Exporta atención global/SWA aislada, con los pesos del GGUF desempaquetados a F32."""
import argparse
import hashlib
from pathlib import Path
import struct

from gguf import GGUFReader, dequantize
import numpy as np

from auditar_lfm3 import NAME, ROOT, SHA256
from verificar_lfm3_ref import INPUT, LAYER, read_trace


def norm(x, weights):
    inverse = (1 / np.sqrt(np.mean(x.astype('float64') ** 2, axis=-1, keepdims=True) + 1e-5)).astype('float32')
    return x * inverse * weights


def rotate_neox(x, pos, base, factors):
    theta = pos * base ** (-np.arange(64) / 64) / factors
    cosine, sine = np.cos(theta).astype('float32'), np.sin(theta).astype('float32')
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a * cosine - b * sine, a * sine + b * cosine), axis=-1)


def attention_layer(tensors, previous, layer):
    def load(suffix):
        t = tensors[f'blk.{layer}.{suffix}.weight']
        return dequantize(t.data, t.tensor_type)

    op_norm, op_post, ffn_norm, ffn_post = map(load, ('attn_norm', 'post_attention_norm', 'ffn_norm', 'post_ffw_norm'))
    wq, wk, wv, wo, wg = map(load, ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'attn_gate'))
    q_norm, k_norm = map(load, ('attn_q_norm', 'attn_k_norm'))
    gate, up, down = map(load, ('ffn_gate', 'ffn_up', 'ffn_down'))
    sliding = layer % 4 == 0
    base, factors = (1e4, 1) if sliding else (1e6, tensors['rope_freqs.weight'].data)

    # Cada fila está anclada al residual anterior de llama.cpp. La atención
    # reúne K/V por intervalos desde matrices inmutables, no desde una caché.
    normalized = norm(previous, op_norm)
    qs = [norm((wq @ x).reshape(16, 128), q_norm) for x in normalized]
    ks = [norm((wk @ x).reshape(4, 128), k_norm) for x in normalized]
    vs = np.stack([(wv @ x).reshape(4, 128) for x in normalized])
    q_rope = [rotate_neox(q, pos, base, factors) for pos, q in enumerate(qs)]
    k_rope = np.stack([rotate_neox(k, pos, base, factors) for pos, k in enumerate(ks)])
    for pos, x in enumerate(normalized):
        attended = np.empty((16, 128), dtype='float32')
        first = max(0, pos - 255) if sliding else 0
        for h, q in enumerate(q_rope[pos]):
            scores = k_rope[first:pos + 1, h // 4] @ q / np.float32(np.sqrt(128))
            probabilities = np.exp(scores - scores.max())
            probabilities /= probabilities.sum()
            attended[h] = probabilities @ vs[first:pos + 1, h // 4]
        head_gate = 1 / (1 + np.exp(-(wg @ x)))
        projected = wo @ (attended * head_gate[:, None]).ravel()
        operator_update = norm(projected, op_post)
        residual = previous[pos] + operator_update
        ffn_input = norm(residual, ffn_norm)
        ffn_gate = gate @ ffn_input
        ffn_update = norm(down @ (ffn_gate / (1 + np.exp(-ffn_gate)) * (up @ ffn_input)), ffn_post)
        yield pos, {
            LAYER + f'operator_norm-{layer}': x,
            LAYER + f'self_attn.q_layernorm-{layer}': qs[pos],
            LAYER + f'self_attn.k_layernorm-{layer}': ks[pos],
            f'rope_q-{layer}': q_rope[pos],
            f'rope_k-{layer}': k_rope[pos],
            f'attn_out-{layer}': attended,
            LAYER + f'self_attn.gate-{layer}': head_gate,
            LAYER + f'self_attn.out_proj-{layer}': projected,
            LAYER + f'post_operator_norm-{layer}': operator_update,
            LAYER + f'ffn_norm-{layer}': ffn_input,
            LAYER + f'post_ffn_norm-{layer}': ffn_update,
            f'l_out-{layer}': residual + ffn_update,
        }


def export(model, reference, output):
    with model.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise ValueError('SHA-256 del GGUF original inesperado')
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    quant = read_trace(reference, len(INPUT), len(INPUT) * 52)
    with output.open('xb') as stream:
        stream.write(b'LFMT' + struct.pack('<I', 1))
        for layer in (2, 4):
            previous = np.stack([row[f'l_out-{layer - 1}'].ravel() for row in quant])
            for pos, nodes in attention_layer(tensors, previous, layer):
                for name, value in nodes.items():
                    data = np.asarray(value, dtype='<f4').ravel()
                    assert np.isfinite(data).all()
                    label = name.encode('ascii')
                    stream.write(struct.pack('<II', pos, len(label)) + label)
                    stream.write(struct.pack('<4I', data.size, 1, 1, 1))
                    stream.write(data.tobytes())
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, default=ROOT / 'models' / NAME)
    parser.add_argument('--reference', type=Path, default=ROOT / 'reference' / 'lfm3')
    args = parser.parse_args()
    export(args.model, args.reference, args.output)
