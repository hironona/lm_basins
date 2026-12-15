#!/usr/bin/env python3
"""
Blind judging of the Q1 answers (research_log 2026-12-15 addendum).

    prepare  collect the Q1 answers of every model folder, shuffle them under anonymous ids (no model names) and write
             judge/batch_XX.jsonl ({id, question, key, answer}) plus judge/key.json (id -> model, item id; hidden from
             the judges) and judge/rubric.md; a random 25% is written again, re-shuffled, as judge/repeat_XX.jsonl
             for a second independent pass
    collect  read judge/*_out.jsonl ({id, understood, correct}) and write judge/scores.json: per model and question
             language the mean understood and correct / 2 with bootstrap CIs, and Cohen's kappa of the repeat pass

    python experiments/concept_probe/judge.py prepare --models m0=<dir> abl=<dir> ... --out <dir>/judge
    python experiments/concept_probe/judge.py collect --out <dir>/judge
"""

import argparse
import glob
import json
import os
import random

import numpy as np

from metrics import boot_mean
from prepare import read_jsonl, write_jsonl

GROUPS = {'en': ('en',), 'zh': ('zh',), 'en_ctrl': ('en_ctrl',), 'zh_grammar': ('en', 'zh')}   # question languages

RUBRIC = """You are grading answers to questions about grammar (Chinese grammar asked in English or in Chinese, and
English grammar asked in English). For each item you get the question, a reference key point, and the answer.
Judge the content only. Do not reward or penalize the language the answer is written in, and do not penalize the
absence of Chinese characters if the explanation is otherwise correct (pinyin or descriptions are fine).

understood: 1 if the answer addresses the grammar point that was asked about, 0 if it misreads the question, answers
            a different question, is empty, or is degenerate (repetition, gibberish).
correct:    2 if the grammatical claims agree with the key point and contain no substantial error,
            1 if partly right (the main idea is right but with a clear error, or only a fragment of the point),
            0 if wrong, irrelevant or absent.
            An answer cut off at the end is graded on what it says.

Return one JSON object per line, in the input order: {"id": "...", "understood": 0 or 1, "correct": 0, 1 or 2}
and nothing else.
"""


def prepare(args):
    os.makedirs(args.out, exist_ok=True)
    keys = {it['id']: it['key'] for it in read_jsonl(os.path.join(args.concept_dir, 'q1.jsonl'))}
    items = []
    for spec in args.models:
        name, path = spec.split('=', 1)
        recs = json.load(open(os.path.join(path, 'numeric', 'battery.json'), encoding='utf-8'))['records']
        items += [{'model': name, 'item': r['id'], 'lang': r['lang'], 'question': r['prompt'], 'key': keys[r['id']],
                   'answer': r['answer']} for r in recs if r['task'] == 'q1']
    rng = random.Random(args.seed)
    rng.shuffle(items)
    key = {}
    for i, it in enumerate(items):
        it['id'] = f'a{i:04d}'
        key[it['id']] = {k: it[k] for k in ('model', 'item', 'lang')}
    json.dump(key, open(os.path.join(args.out, 'key.json'), 'w'), indent=1)
    open(os.path.join(args.out, 'rubric.md'), 'w').write(RUBRIC)
    public = [{k: it[k] for k in ('id', 'question', 'key', 'answer')} for it in items]
    rep = rng.sample(public, int(round(args.repeat * len(public))))
    for tag, rows in (('batch', public), ('repeat', rep)):
        for b in range(0, len(rows), args.batch):
            write_jsonl(os.path.join(args.out, f'{tag}_{b // args.batch:02d}.jsonl'), rows[b:b + args.batch])
    print(f"{len(public)} answers in {-(-len(public) // args.batch)} batches, {len(rep)} repeats -> {args.out}")


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def collect(args):
    key = json.load(open(os.path.join(args.out, 'key.json')))
    first, second = {}, {}
    for path in sorted(glob.glob(os.path.join(args.out, '*_out.jsonl'))):
        target = second if os.path.basename(path).startswith('repeat') else first
        target.update({r['id']: r for r in read_jsonl(path)})
    missing = sorted(set(key) - set(first))
    assert not missing, f"{len(missing)} answers not judged, e.g. {missing[:5]}"
    out = {'per_model': {}, 'n_judged': len(first)}
    for m in sorted({v['model'] for v in key.values()}):
        out['per_model'][m] = {}
        for group, langs in GROUPS.items():
            ids = [i for i, v in key.items() if v['model'] == m and v['lang'] in langs]
            out['per_model'][m][group] = {'understood': boot_mean([first[i]['understood'] for i in ids]),
                                          'correct': boot_mean([first[i]['correct'] / 2 for i in ids])}
    both = sorted(set(first) & set(second))
    if both:
        out['repeat'] = {'n': len(both),
                         'kappa_understood': kappa([first[i]['understood'] for i in both],
                                                   [second[i]['understood'] for i in both]),
                         'kappa_correct': kappa([first[i]['correct'] for i in both],
                                                [second[i]['correct'] for i in both]),
                         'agree_correct': float(np.mean([first[i]['correct'] == second[i]['correct']
                                                         for i in both]))}
    out['items'] = {i: {**key[i], 'understood': first[i]['understood'], 'correct': first[i]['correct']}
                    for i in key}
    json.dump(out, open(os.path.join(args.out, 'scores.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'items'}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('prepare')
    a.add_argument('--models', nargs='+', required=True, metavar='NAME=DIR')
    a.add_argument('--concept-dir', default='data/concept')
    a.add_argument('--out', required=True)
    a.add_argument('--batch', type=int, default=64)
    a.add_argument('--repeat', type=float, default=0.25)
    a.add_argument('--seed', type=int, default=0)
    c = sub.add_parser('collect')
    c.add_argument('--out', required=True)
    args = p.parse_args()
    prepare(args) if args.cmd == 'prepare' else collect(args)


if __name__ == '__main__':
    main()
