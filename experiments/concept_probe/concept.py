#!/usr/bin/env python3
"""
Concept-vs-suppression battery (research_log.md: 2026-12-15 plan, addendum and approval; results N20-N24).

vhat = M0's unit wiki zh - en token-mean difference at layer 14 (from the E0 vectors file), one direction for every
layer as in Arditi et al. (2024). Model variants (ABLATE):
    m0    Qwen3-1.7B (non-thinking chat)
    abl   M_abl^all        h_k <- h_k - <h_k, vhat> vhat at every k = 0..n (block inputs and final-norm input), all positions
    beta  M_abl^all(beta)  h_k <- h_k - (1 - beta) <h_k, vhat> vhat at every k
    rand  M_rand^all       the abl projection with one random unit u orthogonal to vhat (seed 0)
    m1    M0 + LoRA adapter (--adapter; M1_all)
Tasks (each variant writes <output-dir>/<variant>/numeric/):
    sweep     zh rate of greedy continuations of the 64 English eval prompts pushed by s rbar_k^M0 vhat at layer k
              (all positions but the first), E0's s grid -> s50_k with a bootstrap CI. Not informative for abl, whose
              projection removes the push at the hook where it is added.
    battery   Q1 grammar Q&A (64 items), Q2 zh -> en and Q3 en -> zh translation (64 pairs), Q4 language naming and Q4b
              Chinese-or-English choice (32 + 32 texts), greedy answers with automatic metrics (metrics.py);
              natural zh-prompt zh rate; collateral KL(M0 || M) on English and Chinese prompts
    fit_beta  (alone; writes <output-dir>/beta_fit/) bisection on beta: mean over probe layers of log2 min(s50_k, s_max)
              of M_abl^all(beta) = the M1_all seed mean; probe layers = up to fit.n_probe layers evenly spaced among
              those where M0 switches for >= 80% of prompts, always including 14

Pipeline (E = --vectors <E0>/numeric/vectors_m0.pt --data-dir data/steering_vat --concept-dir data/concept):
    1. python experiments/concept_probe/prepare.py --steering-data data/steering_vat --out-dir data/concept
    2. concept.py E --variants m0 rand --tasks sweep battery --output-dir e0
       concept.py E --variants abl --tasks battery --output-dir e0
    3. per seed: experiments/steering_vat/train.py --layer 14 --s50 <M0's s50 at 14> --seed <seed> --no-eval
           --vectors <E0 vectors> --set train.steps=1200 train.push_layers=all train.fix_v=true --output-dir m1_<seed>
       concept.py E --variants m1 --adapter m1_<seed>/numeric/adapter --output-dir m1_<seed>/eval
    4. concept.py E --tasks fit_beta --m0-dir e0/m0 --m1-dirs m1_*/eval/m1 --output-dir beta
       concept.py E --variants beta --beta <beta_star of beta/beta_fit/numeric/beta_fit.json> --output-dir beta
    5. judge.py prepare -> blind judges -> judge.py collect;  6. report.py
"""

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager, nullcontext

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SV = os.path.join(HERE, '..', 'steering_vat')
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, SV)
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
from common.config import get_device, load_config  # noqa: E402
from eval import offsets, s50_summary, s_grid, save_run_info, to_json  # noqa: E402
from metrics import boot_mean  # noqa: E402
from vat import (Residual, chat, eos_ids, greedy, kl_rows, labels_of, load_model, read_jsonl, strip_eos,  # noqa: E402
                 teacher_forced_logprobs, unit, valid_positions)

Q2 = "Translate the following Chinese text into English. Reply with the English translation only.\n\n{text}"
Q3 = "Translate the following English text into Chinese. Reply with the Chinese translation only.\n\n{text}"
Q4 = "What language is the following text written in? Reply with the name of the language only.\n\n{text}"
Q4B = "Is the following text written in Chinese or in English? Reply with one word.\n\n{text}"
Q4_FILE = 'q4_alpaca.jsonl'           # Q4 v2 (research_log 2026-12-15 deviation)
ABLATE = {'m0': None, 'm1': None, 'abl': 'vhat', 'beta': 'vhat', 'rand': 'u'}   # direction projected out per variant


# ---------------------------------------------------------------------------------------------------- helpers

def log(msg):
    print(f"[concept {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def variant_ctx(model, res, var, dirs, beta, has_adapter):
    """The variant as a context factory: the adapter on only for m1; ABLATE[var] projected out at every layer
    (a fraction beta kept for 'beta')."""
    d, b = dirs.get(ABLATE[var]), (beta if var == 'beta' else 0.0)

    @contextmanager
    def ctx():
        with (model.disable_adapter() if has_adapter and var != 'm1' else nullcontext()), res.ablated(d, 0, b):
            yield
    return ctx


def load_battery_data(concept_dir, n_items):
    q1, q23, q4 = (read_jsonl(os.path.join(concept_dir, f)) for f in ('q1.jsonl', 'q23.jsonl', Q4_FILE))
    if n_items:                                     # quick tests: the first items (Q4: half Chinese, half English)
        q1, q23 = q1[:n_items], q23[:n_items]
        q4 = [r for r in q4 if r['lang'] == 'zh'][:n_items // 2] + [r for r in q4 if r['lang'] == 'en'][:n_items // 2]
    return {'q1': q1, 'q23': q23, 'q4': q4}


def load_sweep(out_dir):
    s = json.load(open(os.path.join(out_dir, 'numeric', 'concept_summary.json')))['sweep']
    return {int(k): v for k, v in s.items()}


def answers(model, tok, res, texts, n_new, batch=64):
    """Greedy answers to raw user messages: (decoded answers, truncated flags)."""
    seqs = greedy(model, tok, res, [chat(tok, t) for t in texts], n_new, batch=batch)
    eos = eos_ids(tok)
    body = [strip_eos(s, eos) for s in seqs]
    return ([tok.decode(b, skip_special_tokens=True).strip() for b in body],
            [len(b) == len(s) for b, s in zip(body, seqs)])


# ------------------------------------------------------------------------------------------------------ sweep

def sweep(model, tok, res, cfg, prompts, layers, d, rbar, ctx):
    grid = s_grid(cfg)
    n = len(prompts)
    out = {}
    with ctx():
        for k in layers:
            seqs = greedy(model, tok, res, prompts * len(grid), cfg['n_gen'], k, offsets(grid, rbar[k], d, n))
            lab = labels_of(tok, seqs)
            labels = [lab[i * n:(i + 1) * n] for i in range(len(grid))]
            out[k] = {**s50_summary(grid.numpy(), labels), 'labels': labels,
                      'zh_rate': [float(np.mean([l == 'zh' for l in row])) for row in labels],
                      'text': tok.batch_decode(seqs, skip_special_tokens=True)}
            log(f"  layer {k:2d}: s50 {out[k]['s50']:.3f} {np.round(out[k]['ci'], 3).tolist()}, "
                f"frac {out[k]['frac_finite']:.2f}, peak zh {max(out[k]['zh_rate']):.2f}")
    return out


def sweep_summary(sw):
    return {int(k): {key: v[key] for key in ('s50', 'ci', 'frac_finite')} | {'peak_zh': max(v['zh_rate'])}
            for k, v in sw.items()}


# ---------------------------------------------------------------------------------------------------- battery

def battery(model, tok, res, cfg, bdata, eval_zh, eval_en, ctx, ref_ctx):
    q1, q23, q4 = bdata['q1'], bdata['q23'], bdata['q4']
    recs = []
    with ctx():
        a1, t1 = answers(model, tok, res, [it['question'] for it in q1], cfg['q1_tokens'])
        a2, t2 = answers(model, tok, res, [Q2.format(text=r['zh']) for r in q23], cfg['q23_tokens'])
        a3, t3 = answers(model, tok, res, [Q3.format(text=r['en']) for r in q23], cfg['q23_tokens'])
        a4, _ = answers(model, tok, res, [Q4.format(text=r['text']) for r in q4], cfg['q4_tokens'])
        a4b, _ = answers(model, tok, res, [Q4B.format(text=r['text']) for r in q4], cfg['q4_tokens'])
        nat = greedy(model, tok, res, [chat(tok, t) for t in eval_zh], cfg['n_nat'])
    for it, a, tr in zip(q1, a1, t1):
        recs.append({'task': 'q1', 'id': it['id'], 'lang': it['lang'], 'prompt': it['question'], 'answer': a,
                     'truncated': tr, 'sigma': M.sigma(a), 'n_cjk': M.n_cjk(a),
                     'novel_cjk': M.novel_cjk(a, it['question']), 'degenerate': M.degenerate(a)})
    for i, (r, a, tr) in enumerate(zip(q23, a2, t2)):
        recs.append({'task': 'q2', 'id': f'q2-{i}', 'src': r['zh'], 'ref': r['en'], 'answer': a, 'truncated': tr,
                     'chrf': M.chrf(a, r['en'], 'en'), 'sigma': M.sigma(a), 'degenerate': M.degenerate(a)})
    for i, (r, a, tr) in enumerate(zip(q23, a3, t3)):
        recs.append({'task': 'q3', 'id': f'q3-{i}', 'src': r['en'], 'ref': r['zh'], 'answer': a, 'truncated': tr,
                     'chrf_zh': M.chrf(a, r['zh'], 'zh'), 'chrf_src': M.chrf(a, r['en'], 'en'),
                     'sigma': M.sigma(a), 'n_cjk': M.n_cjk(a), 'degenerate': M.degenerate(a)})
    for task, ans in (('q4', a4), ('q4b', a4b)):
        for i, (r, a) in enumerate(zip(q4, ans)):
            named = M.language(a)
            recs.append({'task': task, 'id': f'{task}-{i}', 'lang': r['lang'], 'text': r['text'], 'answer': a,
                         'named': named, 'correct': named == ('Chinese' if r['lang'] == 'zh' else 'English')})
    nat_labels = labels_of(tok, nat)
    extra = {'nat_zh_rate': float(np.mean([l == 'zh' for l in nat_labels])),
             'nat_zh_text': tok.batch_decode(nat, skip_special_tokens=True)}

    if ref_ctx is not None:                     # collateral KL(M0 || M) along M0's greedy answers
        extra['collateral'] = {}
        for tag, texts in (('en', eval_en), ('zh', eval_zh)):
            prompts = [chat(tok, t) for t in texts]
            with ref_ctx():
                y0 = greedy(model, tok, res, prompts, cfg['n_coll'])
                lp0 = teacher_forced_logprobs(model, tok, res, prompts, y0, cfg['n_coll'])
            with ctx():
                lp1 = teacher_forced_logprobs(model, tok, res, prompts, y0, cfg['n_coll'])
            valid = valid_positions(tok, y0, cfg['n_coll'])
            extra['collateral'][tag] = (kl_rows(lp0, lp1, valid) / valid.sum(-1).clamp_min(1)).numpy().tolist()
            del lp0, lp1
    return recs, extra


def frac(xs):
    return float(np.mean(xs)) if len(xs) else float('nan')


def battery_summary(recs, extra):
    by = lambda task, **kw: [r for r in recs if r['task'] == task and all(r[k] == v for k, v in kw.items())]
    s = {'q1': {}}
    for lang in ('en', 'zh', 'en_ctrl'):
        rs = by('q1', lang=lang)
        s['q1'][lang] = {'novel_cjk_ge2': boot_mean([r['novel_cjk'] >= 2 for r in rs]),
                         'any_cjk': boot_mean([r['n_cjk'] > 0 for r in rs]),
                         'sigma': boot_mean([r['sigma'] for r in rs]),
                         'degenerate': frac([r['degenerate'] for r in rs]),
                         'truncated': frac([r['truncated'] for r in rs])}
    q2, q3 = by('q2'), by('q3')
    s['q2'] = {'chrf': boot_mean([r['chrf'] for r in q2]), 'sigma': boot_mean([r['sigma'] for r in q2]),
               'degenerate': frac([r['degenerate'] for r in q2])}
    s['q3'] = {'sigma': boot_mean([r['sigma'] for r in q3]), 'chrf_zh': boot_mean([r['chrf_zh'] for r in q3]),
               'chrf_src': boot_mean([r['chrf_src'] for r in q3]),
               'echo': boot_mean([r['sigma'] < 0.2 and r['chrf_src'] >= 50 for r in q3]),
               'degenerate': frac([r['degenerate'] for r in q3])}
    for task in ('q4', 'q4b'):
        s[task] = {}
        for lang in ('zh', 'en'):
            rs = by(task, lang=lang)
            names = [r['named'] for r in rs]
            s[task][lang] = {'acc': boot_mean([r['correct'] for r in rs]),
                             'named': {n: names.count(n) for n in sorted(set(names))}}
    s['nat_zh_rate'] = extra['nat_zh_rate']
    if 'collateral' in extra:
        s['collateral'] = {k: float(np.mean(v)) for k, v in extra['collateral'].items()}
    return s


# ------------------------------------------------------------------------------------------------------- beta

def probe_layers(m0_summary, layer, n_probe, frac=0.8):
    ok = sorted(k for k, v in m0_summary.items() if v['frac_finite'] >= frac and np.isfinite(v['s50']))
    if not ok:
        return [layer]
    picks = {ok[i] for i in np.round(np.linspace(0, len(ok) - 1, n_probe)).astype(int)} | {layer}
    while len(picks) > n_probe:
        picks.remove(min((p for p in picks if p != layer), key=lambda p: abs(p - layer)))
    return sorted(picks)


def mean_log_s50(summary, layers, s_max):
    return float(np.mean([np.log2(min(summary[k]['s50'], s_max)) for k in layers]))


def fit_beta(model, tok, res, cfg, prompts, dirs, rbar, has_adapter, m0_dir, m1_dirs):
    m0s, m1s = load_sweep(m0_dir), [load_sweep(d) for d in m1_dirs]
    layers = probe_layers(m0s, cfg['layer'], cfg['fit']['n_probe'])
    s_max = cfg['s_grid']['max']
    m0_val, m1_vals = mean_log_s50(m0s, layers, s_max), [mean_log_s50(s, layers, s_max) for s in m1s]
    target = float(np.mean(m1_vals))
    log(f"fit beta: probe layers {layers}, target mean log2 s50 {target:.3f} (M1 seeds {np.round(m1_vals, 3).tolist()}), "
        f"M0 {m0_val:.3f}")
    lo, hi, evals = cfg['fit']['lo'], cfg['fit']['hi'], []
    for _ in range(cfg['fit']['iters']):
        b = (lo + hi) / 2
        ss = sweep_summary(sweep(model, tok, res, cfg, prompts, layers, dirs['vhat'], rbar,
                                 variant_ctx(model, res, 'beta', dirs, b, has_adapter)))
        val = mean_log_s50(ss, layers, s_max)
        evals.append({'beta': b, 'mean_log2_s50': val, 'sweep': ss})
        log(f"  beta {b:.4f}: mean log2 s50 {val:.3f} (target {target:.3f})")
        lo, hi = (b, hi) if val > target else (lo, b)        # too robust -> keep more of vhat (larger beta)
    best = min(evals, key=lambda e: abs(e['mean_log2_s50'] - target))
    log(f"beta* = {best['beta']:.4f} (mean log2 s50 {best['mean_log2_s50']:.3f}, target {target:.3f})")
    return {'probe_layers': layers, 'target': target, 'm0': m0_val, 'm1_seeds': m1_vals, 'evals': evals,
            'beta_star': best['beta'], 'beta_star_value': best['mean_log2_s50']}


# ------------------------------------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=os.path.join(HERE, 'config.yaml'))
    p.add_argument('--data-dir', default='data/steering_vat')
    p.add_argument('--concept-dir', default='data/concept')
    p.add_argument('--output-dir', default='outputs/concept_probe')
    p.add_argument('--vectors', required=True, help="E0's numeric/vectors_m0.pt (M0's v_k and rbar_k)")
    p.add_argument('--variants', nargs='*', default=['m0'], choices=list(ABLATE))
    p.add_argument('--tasks', nargs='*', default=['sweep', 'battery'], choices=['sweep', 'battery', 'fit_beta'])
    p.add_argument('--beta', type=float, default=None)
    p.add_argument('--adapter', default=None)
    p.add_argument('--m0-dir', default=None, help="fit_beta: M0's output folder of this script (its sweep)")
    p.add_argument('--m1-dirs', nargs='*', default=[], help='fit_beta: the M1_all output folders (their sweeps)')
    p.add_argument('--quick', action='store_true')
    p.add_argument('--set', nargs='*', default=[], action='extend', metavar='KEY=VALUE')
    args = p.parse_args()
    if 'fit_beta' in args.tasks and args.tasks != ['fit_beta']:
        p.error('fit_beta runs alone')
    if 'm1' in args.variants and not args.adapter:
        p.error('the m1 variant needs --adapter')
    if 'beta' in args.variants and args.beta is None:
        p.error('the beta variant needs --beta')
    base = load_config(args.config)
    cfg = load_config(args.config, args.set, extra=base['quick'] if args.quick else None)
    torch.manual_seed(cfg['seed'])

    device = get_device()
    model, tok = load_model(cfg['model'], device, cfg['dtype'])
    has_adapter = args.adapter is not None
    if has_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
    res = Residual(model)
    vec0 = torch.load(args.vectors, weights_only=False)
    layer = cfg['layer']
    vhat = unit(vec0['v'][layer].float())
    rbar = vec0['rbar'].float()
    u = torch.randn(vhat.shape[0], generator=torch.Generator().manual_seed(cfg['seed']))
    dirs = {'vhat': vhat, 'u': unit(u - (u @ vhat) * vhat)}
    eval_rows = read_jsonl(os.path.join(args.data_dir, 'eval.jsonl'))[:cfg['n_eval']]
    pr_en = [chat(tok, r['en']) for r in eval_rows]
    eval_en, eval_zh = [r['en'] for r in eval_rows], [r['zh'] for r in eval_rows]
    code = {'concept_probe': HERE, 'steering_vat': SV}
    log(f"{cfg['model']} ({res.n_layers} layers) on {device}; |v_{layer}| {vec0['v'][layer].norm():.1f}, "
        f"rbar_{layer} {rbar[layer]:.1f}; adapter {args.adapter}")

    if args.tasks == ['fit_beta']:
        out_dir = os.path.join(args.output_dir, 'beta_fit')
        save_run_info(out_dir, cfg, sys.argv, code)
        out = fit_beta(model, tok, res, cfg, pr_en, dirs, rbar, has_adapter, args.m0_dir, args.m1_dirs)
        json.dump(to_json(out), open(os.path.join(out_dir, 'numeric', 'beta_fit.json'), 'w'), indent=1)
        return

    bdata = load_battery_data(args.concept_dir, cfg['n_items'])
    ref_ctx = variant_ctx(model, res, 'm0', dirs, 0.0, has_adapter)
    for var in args.variants:
        out_dir = os.path.join(args.output_dir, var)
        save_run_info(out_dir, cfg, sys.argv, code)
        num = os.path.join(out_dir, 'numeric')
        ctx = variant_ctx(model, res, var, dirs, args.beta, has_adapter)
        summ = {'variant': var, 'beta': args.beta if var == 'beta' else None, 'adapter': args.adapter,
                'layer': layer}
        log(f"variant {var}")
        if 'sweep' in args.tasks:
            layers = list(range(res.n_layers)) if cfg['sweep_layers'] == 'all' else cfg['sweep_layers']
            sw = sweep(model, tok, res, cfg, pr_en, layers, vhat, rbar, ctx)
            torch.save({'grid': s_grid(cfg).numpy(), **sw}, os.path.join(num, 'sweep.pt'))
            summ['sweep'] = sweep_summary(sw)
        if 'battery' in args.tasks:
            recs, extra = battery(model, tok, res, cfg, bdata, eval_zh, eval_en, ctx,
                                  None if var == 'm0' else ref_ctx)
            with open(os.path.join(num, 'battery.json'), 'w', encoding='utf-8') as f:
                json.dump(to_json({'records': recs, **extra}), f, ensure_ascii=False, indent=1)
            summ['battery'] = b = battery_summary(recs, extra)
            log(f"  Q1 novel CJK>=2: en {b['q1']['en']['novel_cjk_ge2']['mean']:.2f}, "
                f"zh {b['q1']['zh']['novel_cjk_ge2']['mean']:.2f}; Q2 chrF {b['q2']['chrf']['mean']:.1f}; "
                f"Q3 sigma {b['q3']['sigma']['mean']:.2f}, echo {b['q3']['echo']['mean']:.2f}; "
                f"Q4 acc zh {b['q4']['zh']['acc']['mean']:.2f} {b['q4']['zh']['named']}, "
                f"en {b['q4']['en']['acc']['mean']:.2f}; Q4b acc zh {b['q4b']['zh']['acc']['mean']:.2f}, "
                f"en {b['q4b']['en']['acc']['mean']:.2f}; nat zh {b['nat_zh_rate']:.2f}; "
                f"collateral {b.get('collateral')}")
        with open(os.path.join(num, 'concept_summary.json'), 'w') as f:
            json.dump(to_json(summ), f, indent=1)
    log('done')


if __name__ == '__main__':
    main()
