"""Verifica el GGUF LFM3 fijado, inventaría tensores y renderiza un chat de referencia."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess

from gguf import GGML_QUANT_SIZES, GGUFReader
from jinja2 import StrictUndefined, nodes
from jinja2.ext import Extension
from jinja2.sandbox import SandboxedEnvironment

from presupuestar_lfm3 import FILE_BYTES, HEADER_BYTES, NAME, REPO, REV, estimate

ROOT = Path(__file__).resolve().parents[1]
SHA256 = 'a1b6f16392ee422327ba852945195320f3ef449e9f1ef9c057a20dc6936559de'
CHAT_MESSAGE = 'Say only hello.'


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


class GenerationText(Extension):
    # La marca de Hugging Face delimita spans para la máscara de entrenamiento;
    # aquí solo interesa el texto, así que se emite el cuerpo tal cual.
    tags = {'generation'}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
        return nodes.CallBlock(self.call_method('emit'), [], [], body).set_lineno(line)

    def emit(self, caller):
        return caller()


def audit(model, exe):
    with model.open('rb') as stream:
        require(model.stat().st_size == FILE_BYTES and hashlib.file_digest(stream, 'sha256').hexdigest() == SHA256,
                'Longitud o SHA-256 completo distintos del manifiesto publicado')
        stream.seek(0)
        budget = estimate(stream.read(HEADER_BYTES), 128)
    reader = GGUFReader(model)
    get = lambda name: reader.fields[name].contents()
    h = {k.removeprefix('lfm3.'): v.contents() for k, v in reader.fields.items() if k.startswith('lfm3.')}
    require(get('general.architecture') == 'lfm3' and reader.data_offset == HEADER_BYTES and reader.alignment == 32,
            'Cabecera incompatible')
    width, ffn, layers = (h[key] for key in ['embedding_length', 'feed_forward_length', 'block_count'])
    q_heads = h['attention.head_count']
    kv_heads = h['attention.head_count_kv']
    sliding = h['attention.sliding_window_pattern']
    k, v = h['attention.key_length'], h['attention.value_length']
    require(len(kv_heads) == len(sliding) == layers == 24 and q_heads * k == width and k == v,
            'Dimensiones de atención incompatibles')
    vocab_count = budget['vocab']
    expected = {'output_norm.weight': ('F32', (width,)), 'rope_freqs.weight': ('F32', (k // 2,)),
                'token_embd.weight': ('Q6_K', (width, vocab_count))}
    kinds = {'convolution': [], 'global': [], 'sliding': []}
    for i, (kv, sw) in enumerate(zip(kv_heads, sliding, strict=True)):
        suffixes = {name: ('F32', (width,)) for name in ['attn_norm', 'ffn_norm', 'post_attention_norm', 'post_ffw_norm']}
        suffixes |= {'ffn_gate': ('Q4_0', (width, ffn)), 'ffn_up': ('Q4_0', (width, ffn)),
                     'ffn_down': ('Q4_0', (ffn, width))}
        if kv == 0:
            require(not sw, f'Convolución marcada como SWA: {i}')
            kinds['convolution'].append(i)
            suffixes |= {'shortconv.conv': ('F32', (h['shortconv.l_cache'], width)),
                         'shortconv.in_proj': ('Q4_0', (width, 3 * width)),
                         'shortconv.out_proj': ('Q4_0', (width, width))}
        else:
            require(q_heads % kv == 0, f'GQA inválido en capa {i}')
            kinds['sliding' if sw else 'global'].append(i)
            suffixes |= {'attn_q': ('Q4_0', (width, q_heads * k)), 'attn_k': ('Q4_0', (width, kv * k)),
                         'attn_v': ('Q4_0', (width, kv * v)), 'attn_output': ('Q4_0', (q_heads * v, width)),
                         'attn_gate': ('Q4_0', (width, q_heads)), 'attn_q_norm': ('F32', (k,)),
                         'attn_k_norm': ('F32', (k,))}
        expected.update({f'blk.{i}.{s}.weight': shape for s, shape in suffixes.items()})

    index = []
    end = reader.data_offset
    for t in reader.tensors:
        dims = tuple(map(int, t.shape))
        item = (t.tensor_type.name, dims)
        require(expected.pop(t.name, None) == item, f'Tensor inesperado: {t.name} {item}')
        block, size = GGML_QUANT_SIZES[t.tensor_type]
        require(dims[0] % block == 0 and t.n_bytes == math.prod(dims) // block * size and
                t.data_offset >= end and (t.data_offset - reader.data_offset) % reader.alignment == 0,
                f'Bytes, alineación o solapamiento inválido: {t.name}')
        end = t.data_offset + t.n_bytes
        index.append((t.name, t.tensor_type.name, 'x'.join(map(str, dims)), t.data_offset, t.n_bytes))
    require(not expected and end == FILE_BYTES and len(index) == 287, f'Índice incompleto: {expected}')
    if exe:
        lines = subprocess.check_output([exe, '--gguf', model], encoding='utf-8', timeout=90).splitlines()
        header = next(i for i, line in enumerate(lines) if line.startswith('Tensor |'))
        for row, t in zip(lines[header + 1:], reader.tensors, strict=True):
            shape = ' x '.join(str(n) for n in t.shape)
            want = (f'{t.name} | [{shape}] | {t.tensor_type.name} ({int(t.tensor_type)}) | '
                    f'{t.data_offset - reader.data_offset} | {t.data_offset}')
            require(row == want, f'Descriptor distinto entre inspectores: {row}')

    rope = next(t for t in reader.tensors if t.name == 'rope_freqs.weight').data.tolist()
    require(rope[:32] == [1.] * 32 and all(x > 1e29 and math.isfinite(x) for x in rope[32:]), 'Factores RoPE inesperados')
    require(get('tokenizer.ggml.model') == 'gpt2' and get('tokenizer.ggml.pre') == 'lfm2', 'BPE inesperado')
    tokens = reader.fields['tokenizer.ggml.tokens']
    token_types = Counter(get('tokenizer.ggml.token_type'))
    merge_count = len(reader.fields['tokenizer.ggml.merges'].data)
    specials = {key: [id, tokens.contents(id)] for key in ['bos', 'eos', 'padding']
                for id in [get(f'tokenizer.ggml.{key}_token_id')]}
    template = get('tokenizer.chat_template')
    jinja = SandboxedEnvironment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True,
                                 extensions=[GenerationText])
    rendered = jinja.from_string(template).render(
        messages=[{'role': 'user', 'content': CHAT_MESSAGE}], bos_token=specials['bos'][1],
        eos_token=specials['eos'][1], tools=[], add_generation_prompt=True, enable_thinking=False,
    )
    require(rendered.startswith(specials['bos'][1]) and rendered.endswith('<think></think>'), 'Chat inesperado')
    summary = {'repository': REPO, 'revision': REV, 'sha256': SHA256, 'tensor_counts': budget['tensor_counts'],
               'architecture': h, 'layer_kinds': kinds, 'global_rope_factors': [rope[0], rope[32]],
               'vocab': vocab_count, 'token_types': token_types, 'merge_count': merge_count, 'specials': specials,
               'add_bos': get('tokenizer.ggml.add_bos_token'), 'add_eos': get('tokenizer.ggml.add_eos_token'),
               'chat_template_sha256': hashlib.sha256(template.encode()).hexdigest(), 'chat': rendered}
    return summary, index


def write_new(path, text):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'models' / NAME)
    p.add_argument('--exe', type=Path, help='Coteja los descriptores con el inspector de Tiznara')
    p.add_argument('--table', type=Path, help='TSV nuevo con el inventario completo')
    p.add_argument('--chat', type=Path, help='Archivo UTF-8 nuevo para el exportador de referencia')
    args = p.parse_args()
    summary, rows = audit(args.model.resolve(), args.exe.resolve() if args.exe else None)
    if args.table:
        write_new(args.table, 'tensor\ttipo\tdimensiones_ggml\toffset_absoluto\tbytes\n' +
                  ''.join('\t'.join(map(str, row)) + '\n' for row in rows))
    if args.chat:
        write_new(args.chat, summary['chat'])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
