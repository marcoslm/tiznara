"""Compara el BPE lfm2 de Tiznara con una traza de llama.cpp."""
import argparse
import json
from pathlib import Path
import random
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / 'reference/lfm3'
DEFAULT_FIXTURE = REFERENCES / 'lfm3-tokenizer.tsv'


def request(text, parse=False, show=False):
    return f'{int(parse)}{int(show)}|' + text.encode('utf-8').hex()


def expected(ids, text):
    return ','.join(map(str, ids)) + '|' + text.encode('utf-8').hex()


def run(exe, mode, model, requests):
    result = subprocess.run([exe, mode, model], input=('\n'.join(requests) + '\n').encode('ascii'),
                            capture_output=True, timeout=180)
    if result.returncode:
        log = (result.stdout + result.stderr[-5000:]).decode('utf-8', errors='replace')
        raise RuntimeError(f'{exe} (salida {result.returncode})\n{log}')
    lines = result.stdout.decode('ascii').splitlines()
    if len(lines) != len(requests):
        raise ValueError(f'Cantidad de respuestas inesperada: {len(lines)} vs {len(requests)}')
    return lines


def build_requests(basic):
    samples = [basic['prompt'], basic['chat'], *(case['text'] for case in basic['tokenizer_cases']),
               "I've I'LL she's he'd we'll n't 'Re 'VE", '12345678 １２３４５ ١٢٣٤ Ⅲ²½',
               'one\r\n  two\rthree\n  ', '  !?\r\n--\n \r\nkeep\t',
               'Cafe\u0301 | café | 中文 𐐷 | Привет | عربي', '🐈‍⬛ 😀🌈 👨🏽‍💻 \u2009\u00a0 hi',
               'x\u0085y\x00z\x1b!--', 'a <think>hola</think>  <|im_end|>!',
               '<|startoftext|><|im_start|>assistant\nHello<|im_end|><|endoftext|>',
               'x<function=tool><parameter=name>val</parameter></function>!',
               'aaaabaaaa ababababa abcabcabcabc uozoqgiwdibza', '<|im_starte|> [PAD127999]',
               '\t\tbravo  \r\n\n\t\n!\r\n\u2003', '𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𑽐𑽑𑽒𑽓 𱍐']
    requests = [request(s, parse, show) for s in dict.fromkeys(samples) for parse, show in
                ((False, False), (True, False), (True, True))]
    rng = random.Random(20261130)
    parts = (' word', 'naïve', "'s", "'LL", '1234', '中文', '🐈', 'é', '\u0301', '  ', '\t',
             '\n', '\r\n', '\x00', '??', '<think>', '</think>', '<|im_end|>', '<|not_special|>')
    for i in range(48):
        requests.append(request(''.join(rng.choices(parts, k=2 + i % 13)), i % 2 == 0, i % 3 == 0))
    return list(dict.fromkeys(requests))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('exe', type=Path)
    p.add_argument('--model', type=Path, default=ROOT / 'models/LFM3-1.7B-Q4_0.gguf')
    p.add_argument('--fixture', type=Path, default=DEFAULT_FIXTURE)
    p.add_argument('--regenerar-con', type=Path, metavar='LFM3_REFERENCE')
    args = p.parse_args()
    basic = json.loads((REFERENCES / 'lfm3-q4_0-io.json').read_text(encoding='utf-8'))
    model = args.model.resolve()
    requests = build_requests(basic)
    if args.regenerar_con:
        lines = run(args.regenerar_con.resolve(), '--tokenizer', model, requests)
        with args.fixture.open('x', encoding='ascii', newline='\n') as out:
            for query, answer in zip(requests, lines, strict=True):
                out.write(query + '\t' + answer + '\n')
    rows = dict(line.split('\t') for line in args.fixture.read_text(encoding='ascii').splitlines())
    if list(rows) != requests:
        raise ValueError('Los casos del fixture no coinciden con el generador')
    for case in basic['tokenizer_cases']:
        if rows[request(case['text'])] != expected(case['ids'], case['decoded']):
            raise ValueError(f'Traza inicial distinta: {case["text"]!r}')
    if rows[request(basic['chat'], True, True)] != expected(basic['chat_ids'], basic['chat']):
        raise ValueError('IDs del chat de referencia distintos')
    plain_ids = basic['input_ids'][1:]  # El BOS se añadió manualmente en la prueba integral.
    if rows[request(basic['prompt'])] != expected(plain_ids, basic['prompt']):
        raise ValueError('Tokenización del prompt plano distinta')
    actual = run(args.exe.resolve(), '--test-lfm3-tokenizer', model, requests)
    for query, got in zip(requests, actual, strict=True):
        if got != rows[query]:
            text = bytes.fromhex(query[3:]).decode('utf-8')
            raise ValueError(f'{query[:2]} {text!r}\nesperado: {rows[query]}\nobtenido: {got}')
    print(f'OK | {len(requests)} casos LFM3 | IDs y bytes iguales a llama.cpp')


if __name__ == '__main__':
    main()
