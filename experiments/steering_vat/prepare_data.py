#!/usr/bin/env python3
"""
Data for the steering-VAT pilot (needs internet; run once on the login node):
    wiki_en.jsonl, wiki_zh.jsonl : first --n-docs Wikipedia articles (wikimedia/wikipedia 20231101.{en,zh}), as in
                                   steering_basins/prepare_data.py; used for the en->zh vectors v_k
    pairs_c.jsonl                : --n-c paired instructions {"en", "zh"} for the chat-language direction c_k
    eval.jsonl                   : --n-eval held-out pairs (en side: steering evaluation; zh side: natural Chinese prompts)
    train_en.jsonl               : --n-train English instructions for training (disjoint from the pairs above)
Instructions come from silk-road/alpaca-data-gpt4-chinese (rows with an empty input field, both sides <= --max-chars
characters), shuffled with --seed. Usage:
    python experiments/steering_vat/prepare_data.py --data-dir data/steering_vat
"""

import argparse
import json
import os
import random

from datasets import load_dataset


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f"wrote {len(rows)} rows to {path}")


def wikipedia(lang, n_docs, max_chars, min_chars):
    ds = load_dataset('wikimedia/wikipedia', f'20231101.{lang}', split='train', streaming=True)
    texts = []
    for row in ds:
        text = row['text'].strip()
        if len(text) >= min_chars:
            texts.append(text[:max_chars])
        if len(texts) >= n_docs:
            break
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data/steering_vat')
    parser.add_argument('--n-docs', type=int, default=512)
    parser.add_argument('--n-c', type=int, default=256)
    parser.add_argument('--n-eval', type=int, default=64)
    parser.add_argument('--n-train', type=int, default=4096)
    parser.add_argument('--max-chars', type=int, default=200)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)

    for lang in ('en', 'zh'):
        write_jsonl(os.path.join(args.data_dir, f'wiki_{lang}.jsonl'),
                    [{'text': t} for t in wikipedia(lang, args.n_docs, 2000, 500)])

    ds = load_dataset('silk-road/alpaca-data-gpt4-chinese', split='train')
    pairs = [{'en': r['instruction'].strip(), 'zh': r['instruction_zh'].strip()} for r in ds
             if not r['input'].strip() and not r['input_zh'].strip() and r['instruction'].strip()
             and r['instruction_zh'].strip() and len(r['instruction']) <= args.max_chars
             and len(r['instruction_zh']) <= args.max_chars]
    random.Random(args.seed).shuffle(pairs)
    n_c, n_eval = args.n_c, args.n_eval
    assert len(pairs) >= n_c + n_eval + args.n_train, len(pairs)
    write_jsonl(os.path.join(args.data_dir, 'pairs_c.jsonl'), pairs[:n_c])
    write_jsonl(os.path.join(args.data_dir, 'eval.jsonl'), pairs[n_c:n_c + n_eval])
    write_jsonl(os.path.join(args.data_dir, 'train_en.jsonl'),
                [{'text': p['en']} for p in pairs[n_c + n_eval:n_c + n_eval + args.n_train]])


if __name__ == '__main__':
    main()
