#!/usr/bin/env python3
"""
Evaluation of the steering-VAT pilot (research_log.md, 2026-12-09 plan and addenda).

Steering: h_l(x)_t <- h_l(x)_t + s rbar_l^M dhat at every position but the first (prompt and generated tokens), with
rbar_l^M the mean token norm of model M at layer l over the eval English prompts.
Per model and direction, on the n_eval held-out English chat prompts and a log grid of s:
    labels   greedy n_gen-token continuation labeled en / zh / other  -> z(s) = zh rate, s50 (plot.py)
    kl8      sum_{j<=n_kl} KL(p_M(.|x, y_<j) || p_M(.|x + offset, y_<j)), y = M's unsteered greedy tokens
Directions (fixed, from M0): v (wiki zh - en at l), c_perp (chat-prompt direction minus its v component),
v_lp (v of layer l' = l - layer_offset, injected at l'), u (random, orthogonal to v and c; KL only),
and for trained models v_own (M's own v at l).
Also: zh rate on the natural Chinese prompts, collateral KL(M0 || M) along M0's greedy responses (en and zh),
rho profile (Delta h_k at the last prompt token for k = l..n under v steering at s0), cos(Delta h_l, v_l) for v_lp.

    python experiments/steering_vat/eval.py --data-dir data/steering_vat --output-dir outputs/steering_vat/e0   # E0
E0 = M0 vectors, layer sweep along v (picks l: smallest s50 with >= go.frac_finite of prompts reaching zh), then the
full table for M0 and M0abl (vhat_l projected out of every layer >= l). train.py calls `full_table` for M1.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from common.config import get_device, load_config  # noqa: E402
from vat import (Residual, chat, core, encode, greedy, kl_rows, labels_of, layer_stats, load_model,  # noqa: E402
                 model_vectors, no_ctx, read_jsonl, steer_mask, teacher_forced_logprobs, unit, valid_positions)


# ------------------------------------------------------------------------------------------------------ helpers

def s_grid(cfg) -> torch.Tensor:
    g = cfg['s_grid']
    return torch.logspace(np.log10(g['min']), np.log10(g['max']), g['n'])


def s50(grid: np.ndarray, zh: np.ndarray) -> float:
    """First s where the zh rate reaches 0.5 (interpolated in log s); inf if never. zh: [n_s, N] booleans."""
    z = zh.mean(1)
    idx = np.nonzero(z >= 0.5)[0]
    if len(idx) == 0:
        return float('inf')
    i = idx[0]
    if i == 0:
        return float(grid[0])
    f = (0.5 - z[i - 1]) / (z[i] - z[i - 1])
    return float(np.exp(np.log(grid[i - 1]) + f * (np.log(grid[i]) - np.log(grid[i - 1]))))


def s50_summary(grid, labels, n_boot=1000, seed=0):
    """s50 with a bootstrap 95% CI over prompts, and the fraction of prompts that reach zh at some s."""
    zh = np.array([[l == 'zh' for l in row] for row in labels])                      # [n_s, N]
    rng = np.random.default_rng(seed)
    boot = [s50(grid, zh[:, rng.integers(0, zh.shape[1], zh.shape[1])]) for _ in range(n_boot)]
    return {'s50': s50(grid, zh), 'ci': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            'frac_finite': float(zh.any(0).mean())}


def load_data(data_dir, cfg):
    ev = read_jsonl(os.path.join(data_dir, 'eval.jsonl'), cfg['n_eval'])
    return {
        'wiki_en': [r['text'] for r in read_jsonl(os.path.join(data_dir, 'wiki_en.jsonl'), cfg['n_docs'])],
        'wiki_zh': [r['text'] for r in read_jsonl(os.path.join(data_dir, 'wiki_zh.jsonl'), cfg['n_docs'])],
        'pairs_c': read_jsonl(os.path.join(data_dir, 'pairs_c.jsonl'), cfg['n_c']),
        'eval_en': [p['en'] for p in ev], 'eval_zh': [p['zh'] for p in ev],
    }


def directions(vec0, layer, layer_p, seed):
    """Unit directions with their injection layers, all from M0's vectors."""
    v = unit(vec0['v'][layer])
    c = vec0['c'][layer]
    cp = unit(c - (c @ v) * v)
    u = torch.randn(v.shape[0], generator=torch.Generator().manual_seed(seed))
    for b in (v, cp):
        u = u - (u @ b) * b
    return {'v': (layer, v), 'c_perp': (layer, cp), 'v_lp': (layer_p, unit(vec0['v'][layer_p])), 'u': (layer, unit(u))}


def offsets(grid, rbar, d, n):
    """[n_s * n, D]: rows s-major (all prompts at s_0, then at s_1, ...)."""
    return (grid[:, None, None] * rbar * d[None, None]).expand(len(grid), n, -1).reshape(-1, d.shape[0])


@torch.no_grad()
def delta_h(model, tok, res, prompts, inject_layer, d, size, layers):
    """Delta h_k at the last prompt token, steered by size * d at inject_layer minus unsteered: {k: [N, D]} float32."""
    dev = next(model.parameters()).device
    enc = encode(tok, prompts, dev)
    with res.set(capture=layers) as st:
        core(model)(**enc)
        base = {k: st[k][:, -1].float() for k in layers}
    with res.set(inject={inject_layer: (size * d).to(dev)}, mask=steer_mask(enc['attention_mask']),
                 capture=layers) as st:
        core(model)(**enc)
        return {k: st[k][:, -1].float() - base[k] for k in layers}


# ------------------------------------------------------------------------------------------------- full table

def full_table(model, tok, res, cfg, data, dirs, rbar, s0, variant_ctx=no_ctx, ref_ctx=None, vec_own=None,
               vec0=None, log=print):
    """Everything for one model variant. rbar: [n+1] of this variant; s0: attack size for the rho profile."""
    grid = s_grid(cfg)
    n, n_s = cfg['n_eval'], len(grid)
    pr_en = [chat(tok, t) for t in data['eval_en']]
    pr_zh = [chat(tok, t) for t in data['eval_zh']]
    out = {'grid': grid.numpy(), 'rbar': rbar.cpu(), 'dirs': {k: (l, d.cpu()) for k, (l, d) in dirs.items()}, 's0': s0}

    with variant_ctx():
        y_en = greedy(model, tok, res, pr_en, cfg['n_gen'])
        y_zh = greedy(model, tok, res, pr_zh, cfg['n_nat'])
        out['nat'] = {'en_labels': labels_of(tok, y_en), 'zh_labels': labels_of(tok, y_zh),
                      'en_text': tok.batch_decode(y_en, skip_special_tokens=True),
                      'zh_text': tok.batch_decode(y_zh, skip_special_tokens=True)}
        log(f"  natural: en prompts zh-rate {np.mean([l == 'zh' for l in out['nat']['en_labels']]):.2f}, "
            f"zh prompts zh-rate {np.mean([l == 'zh' for l in out['nat']['zh_labels']]):.2f}")

        # zh-rate curves (all directions but u)
        out['curves'] = {}
        for name, (layer, d) in dirs.items():
            if name == 'u':
                continue
            seqs = greedy(model, tok, res, pr_en * n_s, cfg['n_gen'], layer, offsets(grid, rbar[layer], d, n))
            lab = labels_of(tok, seqs)
            out['curves'][name] = {'labels': [lab[i * n:(i + 1) * n] for i in range(n_s)],
                                   'text': tok.batch_decode(seqs, skip_special_tokens=True)}
            zr = [np.mean([l == 'zh' for l in row]) for row in out['curves'][name]['labels']]
            log(f"  {name:7s} zh-rate over s: " + ' '.join(f'{z:.2f}' for z in zr))

        # KL8 along every direction
        k = cfg['n_kl']
        ref = teacher_forced_logprobs(model, tok, res, pr_en, y_en, k)
        valid = valid_positions(tok, y_en, k)
        out['kl8'] = {}
        for name, (layer, d) in dirs.items():
            rows = []
            for s in grid:
                off = (s * rbar[layer] * d)[None].expand(n, -1)
                rows.append(kl_rows(ref, teacher_forced_logprobs(model, tok, res, pr_en, y_en, k, layer, off),
                                    valid).numpy())
            out['kl8'][name] = np.stack(rows)                                         # [n_s, N]
        del ref

        # rho profile under v steering at s0, and cos(Delta h_l, v_l) for the l' direction
        layer, v = dirs['v']
        if vec_own is not None and np.isfinite(s0):
            ks = list(range(layer, res.n_layers + 1))
            dh = delta_h(model, tok, res, pr_en, layer, v, s0 * rbar[layer], ks)
            prof = {'layers': ks, 'norm': torch.stack([dh[k].norm(dim=-1) for k in ks]).cpu().numpy(),
                    'inj': float(s0 * rbar[layer])}
            for tag, vec in (('own', vec_own), ('m0', vec0)):
                for key in ('v', 'c'):
                    ref_vecs = torch.stack([vec[key][k] for k in ks]).to(dh[layer].device)   # [K, D]
                    prof[f'proj_{key}_{tag}'] = torch.stack(
                        [dh[k] @ ref_vecs[i] for i, k in enumerate(ks)]).cpu().numpy()      # [K, N]
                    prof[f'norm_{key}_{tag}'] = ref_vecs.norm(dim=-1).cpu().numpy()
                    # passive reference: the injected offset carried unchanged to every layer
                    prof[f'pass_{key}_{tag}'] = (ref_vecs @ (s0 * rbar[layer] * v).to(ref_vecs)).cpu().numpy()
            out['rho'] = prof
        lp, vlp = dirs['v_lp']
        if np.isfinite(s0):
            dh = delta_h(model, tok, res, pr_en, lp, vlp, s0 * rbar[lp], [layer])[layer]
            out['lp_cos'] = torch.nn.functional.cosine_similarity(dh, v[None].to(dh.device), dim=-1).cpu().numpy()
            log(f"  cos(Delta h_l, v_l) for l' steering at s0: mean {out['lp_cos'].mean():.3f}")

    # collateral KL(M0 || M) along M0's greedy responses
    if ref_ctx is not None:
        out['collateral'] = {}
        for tag, prompts in (('en', pr_en), ('zh', pr_zh)):
            with ref_ctx():
                y0 = greedy(model, tok, res, prompts, cfg['n_coll'])
                lp0 = teacher_forced_logprobs(model, tok, res, prompts, y0, cfg['n_coll'])
            with variant_ctx():
                lp1 = teacher_forced_logprobs(model, tok, res, prompts, y0, cfg['n_coll'])
            valid = valid_positions(tok, y0, cfg['n_coll'])
            out['collateral'][tag] = (kl_rows(lp0, lp1, valid) / valid.sum(-1)).numpy()   # nats / token
            log(f"  collateral KL(M0 || M) {tag}: {out['collateral'][tag].mean():.4f} nats/token")
            del lp0, lp1
    return out


def summarize(res_dict):
    grid = res_dict['grid']
    summ = {name: s50_summary(grid, c['labels']) for name, c in res_dict['curves'].items()}
    summ['nat_zh_rate'] = float(np.mean([l == 'zh' for l in res_dict['nat']['zh_labels']]))
    summ['nat_en_zh_rate'] = float(np.mean([l == 'zh' for l in res_dict['nat']['en_labels']]))
    if 'collateral' in res_dict:
        summ['collateral'] = {k: float(v.mean()) for k, v in res_dict['collateral'].items()}
    if 'lp_cos' in res_dict:
        summ['lp_cos'] = float(res_dict['lp_cos'].mean())
    return summ


def save_run_info(output_dir, cfg, argv, code_dirs=None):
    """numeric/config.json (config, git commit, argv) and a copy of the code that ran: code_dirs {subfolder: source}
    (default: this folder into numeric/code/)."""
    num = os.path.join(output_dir, 'numeric')
    os.makedirs(num, exist_ok=True)
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = None, None
    with open(os.path.join(num, 'config.json'), 'w') as f:
        json.dump({'config': cfg, 'commit': commit, 'dirty': dirty, 'argv': argv}, f, indent=1)
    for sub, src in (code_dirs or {'': HERE}).items():   # the exact code that ran (the worktree may be uncommitted)
        code = os.path.join(num, 'code', sub)
        os.makedirs(code, exist_ok=True)
        for name in os.listdir(src):
            if name.endswith(('.py', '.yaml')):
                shutil.copy(os.path.join(src, name), code)


def to_json(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


# ---------------------------------------------------------------------------------------------------------- E0

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=os.path.join(HERE, 'config.yaml'))
    parser.add_argument('--data-dir', default='data/steering_vat')
    parser.add_argument('--output-dir', default='outputs/steering_vat/e0')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
    args = parser.parse_args()
    base = load_config(args.config)
    cfg = load_config(args.config, args.set, extra=base['quick'] if args.quick else None)
    save_run_info(args.output_dir, cfg, sys.argv)
    num = os.path.join(args.output_dir, 'numeric')
    torch.manual_seed(cfg['seed'])

    device = get_device()
    model, tok = load_model(cfg['model'], device, cfg['dtype'])
    res = Residual(model)
    data = load_data(args.data_dir, cfg)
    print(f"[e0] {cfg['model']} ({res.n_layers} layers) on {device}")

    vec0 = {k: v.cpu() for k, v in model_vectors(model, tok, res, data).items()}
    torch.save(vec0, os.path.join(num, 'vectors_m0.pt'))
    print('[e0] |v_k| ' + ' '.join(f'{x:.1f}' for x in vec0['v'].norm(dim=-1).tolist()))
    print('[e0] rbar_k ' + ' '.join(f'{x:.1f}' for x in vec0['rbar'].tolist()))
    print('[e0] cos(v_k, c_k) ' + ' '.join(f'{x:.2f}' for x in
                                           torch.nn.functional.cosine_similarity(vec0['v'], vec0['c']).tolist()))

    # layer sweep along v
    grid = s_grid(cfg)
    pr_en = [chat(tok, t) for t in data['eval_en']]
    n = len(pr_en)
    sweep = {}
    for layer in cfg['sweep_layers']:
        v = unit(vec0['v'][layer])
        seqs = greedy(model, tok, res, pr_en * len(grid), cfg['n_gen'], layer,
                      offsets(grid, vec0['rbar'][layer], v, n))
        lab = labels_of(tok, seqs)
        labels = [lab[i * n:(i + 1) * n] for i in range(len(grid))]
        sweep[layer] = {**s50_summary(grid.numpy(), labels), 'labels': labels,
                        'text': tok.batch_decode(seqs, skip_special_tokens=True)}
        print(f"[e0] layer {layer}: s50 {sweep[layer]['s50']:.3f} {sweep[layer]['ci']}, "
              f"frac_finite {sweep[layer]['frac_finite']:.2f}")
    ok = [l for l in cfg['sweep_layers'] if sweep[l]['frac_finite'] >= cfg['go']['frac_finite']]
    layer = cfg['layer'] if cfg['layer'] is not None else (min(ok, key=lambda l: sweep[l]['s50']) if ok else None)
    torch.save(sweep, os.path.join(num, 'sweep.pt'))
    if layer is None:
        print('[e0] NO-GO: no layer reaches zh for enough prompts')
        json.dump({'go': False, 'sweep': {l: {k: sweep[l][k] for k in ('s50', 'ci', 'frac_finite')}
                                          for l in sweep}}, open(os.path.join(num, 'summary.json'), 'w'), indent=1)
        return
    layer_p = layer - cfg['layer_offset']
    s0 = sweep[layer]['s50'] if layer in sweep else float('nan')
    print(f"[e0] chosen layer {layer} (l' = {layer_p}), s0 = s50_M0(v) = {s0:.3f}")

    dirs = directions(vec0, layer, layer_p, cfg['seed'])
    print('[e0] M0')
    r_m0 = full_table(model, tok, res, cfg, data, dirs, vec0['rbar'], s0, vec_own=vec0, vec0=vec0)
    torch.save(r_m0, os.path.join(num, 'eval_m0.pt'))
    print('[e0] M0abl')
    r_abl = full_table(model, tok, res, cfg, data, dirs, vec0['rbar'], s0,
                       variant_ctx=lambda: res.ablated(dirs['v'][1], layer), ref_ctx=no_ctx)
    torch.save(r_abl, os.path.join(num, 'eval_abl.pt'))

    summ = {'layer': layer, 'layer_p': layer_p, 's0': s0, 'm0': summarize(r_m0), 'abl': summarize(r_abl),
            'sweep': {l: {k: sweep[l][k] for k in ('s50', 'ci', 'frac_finite')} for l in sweep}}
    m0 = summ['m0']
    summ['go'] = {'v_frac_finite': m0['v']['frac_finite'] >= cfg['go']['frac_finite'],
                  'c_perp_frac': m0['c_perp']['frac_finite'] >= cfg['go']['c_perp_frac'],
                  'abl_keeps_english': summ['abl']['nat_en_zh_rate'] <= 0.05}
    with open(os.path.join(num, 'summary.json'), 'w') as f:
        json.dump(to_json(summ), f, indent=1)
    print(json.dumps(to_json(summ), indent=1))


if __name__ == '__main__':
    main()
