#!/usr/bin/env python3
"""
Download English Wikipedia text for the natural contexts (needs internet; run once from the project root):
    python experiments/robust_directions/prepare_data.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from experiments.steering_basins.prepare_data import wikipedia, write_jsonl  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default='data/robust_directions/wiki_en.jsonl')
    parser.add_argument('--n-docs', type=int, default=2048)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_jsonl(args.out, wikipedia('en', args.n_docs, max_chars=4000, min_chars=1000))


if __name__ == '__main__':
    main()
