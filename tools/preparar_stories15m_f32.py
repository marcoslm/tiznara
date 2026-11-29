"""Desempaqueta el GGUF auditado a F32 para usar el mismo grafo de llama.cpp."""
import argparse
import hashlib
from pathlib import Path

import gguf
import numpy as np

from auditar_stories15m import ROOT, SHA256


def unpack(output):
    source = ROOT / 'models/stories15M-q4_0.gguf'
    if output.exists():
        raise ValueError(f'No se sobrescribe {output}')
    with source.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise ValueError('SHA-256 del GGUF original inesperado')
    reader = gguf.GGUFReader(source)
    writer = gguf.GGUFWriter(output, 'llama')
    try:
        for key, field in reader.fields.items():
            if key.startswith('GGUF.') or key in ('general.architecture', 'general.quantization_version'):
                continue
            value = 0 if key == 'general.file_type' else field.contents()
            writer.add_key_value(key, value, field.types[0], field.types[1] if len(field.types) > 1 else None)
        for tensor in reader.tensors:
            weights = gguf.dequantize(tensor.data, tensor.tensor_type)
            if weights.shape != tuple(reversed(tensor.shape)) or weights.dtype != np.float32:
                raise ValueError(f'Forma o tipo inesperado: {tensor.name}')
            writer.add_tensor(tensor.name, weights)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    unpack(parser.parse_args().output)
