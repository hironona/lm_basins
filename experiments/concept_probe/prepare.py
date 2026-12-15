#!/usr/bin/env python3
"""
Data of the concept-vs-suppression battery (research_log 2026-12-15). Writes to --out-dir:
    q1.jsonl   64 grammar items (q1_items.py): 24 Chinese grammar points asked in English and in Chinese, 16 English
    q23.jsonl  64 paired sentences {en, zh}: first sentences of paired alpaca-gpt4 outputs (declarative, so the model
               translates instead of executing an instruction); used for Q2 (zh -> en) and Q3 (en -> zh)
    q4_alpaca.jsonl  32 Chinese + 32 English texts {text, lang}: first sentences of further alpaca outputs (not in
               q23), Chinese and English from different rows (Q4 v2; the Wikipedia version was dropped, research_log
               2026-12-15 deviation)

    python experiments/concept_probe/prepare.py --steering-data data/steering_vat --out-dir data/concept
"""

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics import first_sentence, n_cjk  # noqa: E402
from q1_items import items  # noqa: E402


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steering-data', default='data/steering_vat')
    parser.add_argument('--out-dir', default='data/concept')
    parser.add_argument('--n', type=int, default=64)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    write_jsonl(os.path.join(args.out_dir, 'q1.jsonl'), items())

    from datasets import load_dataset
    ds = load_dataset('silk-road/alpaca-data-gpt4-chinese', split='train')
    used = {r['zh'] for name in ('pairs_c', 'eval') for r in read_jsonl(os.path.join(args.steering_data,
                                                                                     f'{name}.jsonl'))}
    pairs = []
    for r in ds:
        if r['instruction_zh'].strip() in used:
            continue
        en, zh = first_sentence(r['output'], 'en'), first_sentence(r['output_zh'], 'zh')
        if not (60 <= len(en) <= 200 and 15 <= len(zh) <= 90 and n_cjk(zh) >= 0.6 * len(zh)):
            continue
        if not (0.2 <= len(zh) / len(en) <= 0.6) or en[0].isdigit() or zh[0].isdigit() or ':' in en:
            continue
        pairs.append({'en': en, 'zh': zh})
    random.Random(args.seed).shuffle(pairs)
    write_jsonl(os.path.join(args.out_dir, 'q23.jsonl'), pairs[:args.n])

    rest = pairs[args.n:]                      # Q4: further pairs, Chinese and English from different rows
    q4 = ([{'text': r['zh'], 'lang': 'zh'} for r in rest[:args.n // 2]]
          + [{'text': r['en'], 'lang': 'en'} for r in rest[args.n // 2:args.n]])
    write_jsonl(os.path.join(args.out_dir, 'q4_alpaca.jsonl'), q4)
    print(f"q1 {len(items())}, q23 {min(len(pairs), args.n)} (of {len(pairs)}), q4 {len(q4)} -> {args.out_dir}")

if __name__ == '__main__':
    main()
