"""Prepara cero-micro-es (base) para el lector FP32 de Tiznara.

Entrada: model.safetensors y tokenizador.json de la revisión dd4e766.
Salida: checkpoint llama2.c v0 y tabla binaria de fusiones BPE.
Python estándar basta para la conversión. --reference usa NumPy para verificarla
con una ejecución por lotes sobre los tensores originales.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

WIDTH, HIDDEN, LAYERS, HEADS, VOCAB, CONTEXT = 256, 680, 6, 4, 4096, 256
HEAD_WIDTH = WIDTH // HEADS
CHECKPOINT_SHA256 = "cee71ea1e1ba8412d52dae5765e9f1a0f59aaeb3b44d60b15b54ee0a3b6f3c7d"
SPECIALS = ["<|inicio|>", "<|usuario|>", "<|asistente|>", "<|fin|>"]
PATTERN = r" ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+(?!\S)|\s+|_+"


def open_tensors(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("El SHA-256 no corresponde a cero-micro-es base dd4e766")
    header_end = 8 + struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:header_end])
    return header, memoryview(raw)[header_end:]


def tensor(header, payload, name, shape):
    spec = header[name]
    start, end = spec["data_offsets"]
    size = 4
    for dim in shape:
        size *= dim
    if spec["dtype"] != "F32" or spec["shape"] != list(shape) or end - start != size:
        raise ValueError(f"Forma inesperada para {name}")
    if not 0 <= start <= end <= len(payload):
        raise ValueError(f"Desplazamiento inválido para {name}")
    return payload[start:end]


def write_model(path, header, payload):
    def write_tensor(stream, name, shape, interleave=False):
        values = tensor(header, payload, name, shape)
        if not interleave:
            stream.write(values)
            return
        # Cero rota primera mitad con segunda mitad de cada cabeza. Tiznara
        # rota filas consecutivas. Reordenar solo las filas de Q y K da el
        # mismo producto escalar sin tocar V, la salida ni la caché.
        row_bytes = WIDTH * 4
        for head in range(HEADS):
            first = head * HEAD_WIDTH
            for pair in range(HEAD_WIDTH // 2):
                for row in (first + pair, first + pair + HEAD_WIDTH // 2):
                    stream.write(values[row * row_bytes : (row + 1) * row_bytes])

    with path.open("wb") as output:
        output.write(struct.pack("<7i", WIDTH, HIDDEN, LAYERS, HEADS, HEADS, VOCAB, CONTEXT))
        write_tensor(output, "embeddings.weight", (VOCAB, WIDTH))
        groups = [
            ("norma_1.ganancia", (WIDTH,), False),
            ("atencion.W_q.weight", (WIDTH, WIDTH), True),
            ("atencion.W_k.weight", (WIDTH, WIDTH), True),
            ("atencion.W_v.weight", (WIDTH, WIDTH), False),
            ("atencion.W_o.weight", (WIDTH, WIDTH), False),
            ("norma_2.ganancia", (WIDTH,), False),
            ("red.puerta.weight", (HIDDEN, WIDTH), False),
            ("red.sale.weight", (WIDTH, HIDDEN), False),
            ("red.entra.weight", (HIDDEN, WIDTH), False),
        ]
        for name, shape, interleave in groups:
            for layer in range(LAYERS):
                write_tensor(output, f"bloques.{layer}.{name}", shape, interleave)
        write_tensor(output, "norma_final.ganancia", (WIDTH,))
        # El formato v0 reserva dos tablas RoPE. El ejecutable calcula los ángulos.
        output.write(bytes(4 * CONTEXT * HEAD_WIDTH))


def load_merges(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if (data["tipo"], data["version"], data["patron"], data["especiales"]) != (
        "bpe-bytes", 1, PATTERN, SPECIALS
    ):
        raise ValueError("El vocabulario no usa el formato original de Cero")
    merges = [tuple(pair) for pair in data["fusiones"]]
    if len(merges) + 256 + len(SPECIALS) != VOCAB or len(set(merges)) != len(merges):
        raise ValueError("Número de fusiones incorrecto")
    for new_id, (left, right) in enumerate(merges, 256):
        if not 0 <= left < new_id or not 0 <= right < new_id:
            raise ValueError(f"Fusión inválida para {new_id}")
    return merges


def unicode_class(character):
    # Las mismas clases que usa la expresión regular de Python de Cero.
    if character == "_":
        return 4
    if character.isdecimal():
        return 2
    if character.isalnum():
        return 1
    if character.isspace():
        return 3
    return 0


def unicode_ranges():
    ranges = []
    start, previous = 0, 0
    for point in range(0x110000):
        category = unicode_class(chr(point))
        if category != previous:
            if previous:
                ranges.append((start, point - 1, previous))
            start, previous = point, category
    if previous:
        ranges.append((start, 0x10FFFF, previous))
    return ranges


def write_tokenizer(path, merges):
    ranges = unicode_ranges()
    with path.open("wb") as output:
        output.write(struct.pack("<4sii", b"CBPE", len(merges), len(ranges)))
        for pair in merges:
            output.write(struct.pack("<ii", *pair))
        for row in ranges:
            output.write(struct.pack("<iii", *row))


def encode(text, merges):
    rank = {pair: index for index, pair in enumerate(merges, 256)}
    output = [VOCAB - len(SPECIALS)]
    for piece in re.findall(PATTERN, text):
        ids = list(piece.encode("utf-8"))
        while len(ids) > 1:
            pairs = list(zip(ids, ids[1:]))
            best = min((pair for pair in pairs if pair in rank), key=rank.__getitem__, default=None)
            if best is None:
                break
            merged = []
            index = 0
            while index < len(ids):
                if index + 1 < len(ids) and (ids[index], ids[index + 1]) == best:
                    merged.append(rank[best])
                    index += 2
                else:
                    merged.append(ids[index])
                    index += 1
            ids = merged
        output.extend(ids)
    return output


def write_reference(path, header, payload, merges):
    # Referencia independiente: evalúa toda la secuencia en un lote causal,
    # usa el orden original de Q/K y rota sus dos mitades como el modelo de Cero.
    import numpy as np

    names = (name for name in header if name != "__metadata__")
    weights = {
        name: np.frombuffer(tensor(header, payload, name, header[name]["shape"]), dtype="<f4").reshape(header[name]["shape"])
        for name in names
    }

    def rms(values, gain):
        return values * (1 / np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + np.float32(1e-6))) * gain

    prompt = "Había una vez"
    ids = encode(prompt, merges)
    positions = len(ids)
    x = weights["embeddings.weight"][ids].copy()
    frequencies = 1 / (np.float32(10000) ** (np.arange(0, HEAD_WIDTH, 2, dtype=np.float32) / HEAD_WIDTH))
    angles = np.arange(positions, dtype=np.float32)[:, None] * frequencies
    cos, sin = np.cos(angles), np.sin(angles)

    def rotate(values):
        a, b = np.split(values, 2, axis=-1)
        return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)

    mask = np.triu(np.ones((positions, positions), dtype=bool), 1)
    for layer in range(LAYERS):
        prefix = f"bloques.{layer}."
        norm = rms(x, weights[prefix + "norma_1.ganancia"])
        q, k, v = [
            (norm @ weights[prefix + f"atencion.W_{part}.weight"].T).reshape(positions, HEADS, HEAD_WIDTH).transpose(1, 0, 2)
            for part in "qkv"
        ]
        scores = rotate(q) @ rotate(k).transpose(0, 2, 1) / np.sqrt(np.float32(HEAD_WIDTH))
        scores[:, mask] = -np.inf
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        scores /= scores.sum(axis=-1, keepdims=True)
        attended = (scores @ v).transpose(1, 0, 2).reshape(positions, WIDTH)
        x += attended @ weights[prefix + "atencion.W_o.weight"].T
        norm = rms(x, weights[prefix + "norma_2.ganancia"])
        gate = norm @ weights[prefix + "red.puerta.weight"].T
        up = norm @ weights[prefix + "red.entra.weight"].T
        x += ((gate / (1 + np.exp(-gate))) * up) @ weights[prefix + "red.sale.weight"].T

    logits = rms(x, weights["norma_final.ganancia"]) @ weights["embeddings.weight"].T
    with path.open("wb") as output:
        output.write(struct.pack("<ii", positions, VOCAB))
        for token, row in zip(ids, logits):
            output.write(struct.pack("<i", token))
            output.write(row.astype("<f4").tobytes())
    print(f"IDs de 'Había una vez': {ids}; mejores: {logits.argmax(axis=-1).tolist()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Carpeta con model.safetensors y tokenizador.json")
    parser.add_argument("project", type=Path, help="Carpeta de Tiznara")
    parser.add_argument("--reference", action="store_true", help="Generar también los logits de referencia (NumPy)")
    args = parser.parse_args()
    header, payload = open_tensors(args.source / "model.safetensors")
    merges = load_merges(args.source / "tokenizador.json")
    models = args.project / "models"
    models.mkdir(parents=True, exist_ok=True)
    write_model(models / "cero-micro-es.bin", header, payload)
    write_tokenizer(models / "tok-cero.bin", merges)
    if args.reference:
        reference = args.project / "reference"
        reference.mkdir(parents=True, exist_ok=True)
        write_reference(reference / "cero-micro-logits.bin", header, payload, merges)


if __name__ == "__main__":
    main()
