"""Genera Stories260K mixto Q4_0/F32 con el codec externo de GGML."""
import argparse
from hashlib import sha256
from pathlib import Path
from struct import pack
import subprocess
import tempfile

from preparar_stories_f16 import (CHECKPOINT_SHA, ROOT, SOURCE_SHA, make_gguf,
                                   pinned_file, rounded_checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('codec', type=Path, help='Ejecutable q4_0_codec compilado con GGML')
    parser.add_argument('--checkpoint', type=Path, help='Salida v0 descomprimida para llama2.c')
    parser.add_argument('--blocks', type=Path, help='Salida de los cuatro bloques de referencia')
    args = parser.parse_args()
    codec = args.codec.resolve()
    models = ROOT / 'models'
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / 'input.bin', Path(tmp) / 'output.bin'

        def convert(mode, data):
            source.write_bytes(data)
            subprocess.run([codec, mode, source, target], check=True)
            return target.read_bytes()

        def quantize(data, cols):
            # ffn_down tiene 172 columnas; un bloque no puede cruzar la fila.
            return (2, convert('pack', data)) if cols % 32 == 0 else (0, data)

        def dequantized_matrix(data, cols):
            kind, payload = quantize(data, cols)
            return convert('unpack', payload) if kind == 2 else payload

        result = make_gguf(pinned_file(models / 'stories260K.gguf', SOURCE_SHA), quantize)
        dest = models / 'stories260K-q4_0.gguf'
        dest.write_bytes(result)
        print(f'{dest}: {len(result)} bytes, SHA-256 {sha256(result).hexdigest()}')
        if args.checkpoint:
            data = pinned_file(models / 'stories260K.bin', CHECKPOINT_SHA)
            args.checkpoint.write_bytes(rounded_checkpoint(data, dequantized_matrix))
        if args.blocks:
            nibbles = bytes(i | ((15 - i) << 4) for i in range(16))
            blocks = (pack('<H', scale) + nibbles for scale in (0x3c00, 0xc100, 0x0001, 0))
            args.blocks.write_bytes(b''.join(block + convert('unpack', block) for block in blocks))


if __name__ == '__main__':
    main()
