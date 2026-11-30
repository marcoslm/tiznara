"""Genera una traza independiente de la capa 0 LFM3 con pesos desempaquetados a F32."""
import argparse
import hashlib
from pathlib import Path
import struct

from gguf import GGUFReader, dequantize
import numpy as np

from auditar_lfm3 import NAME, ROOT, SHA256
from verificar_lfm3_ref import INPUT, LAYER


def export(model, output):
    with model.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise ValueError('SHA-256 del GGUF original inesperado')
    tensors = {t.name: t for t in GGUFReader(model).tensors}

    def load(name):
        t = tensors[f'blk.0.{name}.weight']
        return dequantize(t.data, t.tensor_type)

    emb = tensors['token_embd.weight']
    x_all = dequantize(emb.data[INPUT], emb.tensor_type)
    op_norm, post_op_norm = map(load, ('attn_norm', 'post_attention_norm'))
    inp, kernel, out = map(load, ('shortconv.in_proj', 'shortconv.conv', 'shortconv.out_proj'))
    ffn_norm, ffn_post, gate, up, down = map(load, ('ffn_norm', 'post_ffw_norm', 'ffn_gate', 'ffn_up', 'ffn_down'))
    prefix = LAYER

    def norm(x, w):
        return x * np.float32(1 / np.sqrt(np.mean(x.astype('float64') ** 2) + 1e-5)) * w

    with output.open('xb') as stream:
        stream.write(b'LFMT' + struct.pack('<I', 1))

        def emit(name, value):
            data = np.asarray(value, dtype='<f4')
            assert data.ndim == 1 and np.isfinite(data).all()
            name = name.encode('ascii')
            stream.write(struct.pack('<II', pos, len(name)) + name + struct.pack('<4I', data.size, 1, 1, 1))
            stream.write(data.tobytes())

        # A diferencia del motor, esta referencia evalúa el historial completo
        # de cada posición por índices, sin actualizar una caché desplazable.
        normalized = np.array([norm(x, op_norm) for x in x_all])
        projections = np.array([inp @ x for x in normalized])
        b, c, x = np.split(projections, 3, axis=1)
        bx = np.pad(b * x, ((6, 0), (0, 0)))
        for pos, embedding in enumerate(x_all):
            filtered = (bx[pos:pos + 7].T * kernel).sum(axis=1)
            projected = out @ (filtered * c[pos])
            op_update = norm(projected, post_op_norm)
            residual = embedding + op_update
            ffn_input = norm(residual, ffn_norm)
            ffn_gate = gate @ ffn_input
            ffn_update = norm(down @ (ffn_gate / (1 + np.exp(-ffn_gate)) * (up @ ffn_input)), ffn_post)
            emit('model.embed_tokens', embedding)
            emit(prefix + 'operator_norm-0', normalized[pos])
            emit(prefix + 'conv.in_proj-0', projections[pos])
            emit(prefix + 'conv.conv-0', filtered)
            emit(prefix + 'conv.out_proj-0', projected)
            emit(prefix + 'post_operator_norm-0', op_update)
            emit(prefix + 'ffn_norm-0', ffn_input)
            emit(prefix + 'post_ffn_norm-0', ffn_update)
            emit('l_out-0', residual + ffn_update)
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, default=ROOT / 'models' / NAME)
    args = parser.parse_args()
    export(args.model, args.output)
