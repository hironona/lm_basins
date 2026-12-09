#!/usr/bin/env python3
"""
Plots and decision metrics of the steering-VAT pilot from one or more result folders (each with numeric/):
    sweep.png     E0: zh rate along v against s for each candidate layer
    curves.png    zh rate against s per direction: M0, M0abl, M1 seeds
    kl8.png       KL8 against s per direction (incl. the random direction u)
    rho.png       rho_k (layer-wise zh direction v_k and chat direction c_k) with the passive reference, |Delta h_k|
    train.png     training curves of the M1 seeds
    decision.json G(v), E(c_perp), E(v_lp), E(v_own), K(u), H_shared excess, per seed (definitions in research_log.md)

    python experiments/steering_vat/plot.py <e0 dir> [<m1 dirs> ...] --output-dir <dir>/plots
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from matplotlib.ticker import MaxNLocator  # noqa: E402

from common.plotting import CATEGORICAL, plt, save  # noqa: E402
from eval import s50_summary  # noqa: E402

COLORS = {'m0': '#555555', 'abl': CATEGORICAL[1], 'm1': CATEGORICAL[0]}
NAMES = {'m0': 'M0', 'abl': 'M0abl', 'm1': 'M1'}
DIR_TITLES = {'v': r'$\hat v$ at $\ell$', 'c_perp': r'$\hat c_\perp$ at $\ell$', 'v_lp': r"$\hat v_{\ell'}$ at $\ell'$",
              'v_own': r"M1's own $\hat v$", 'u': r'random $\hat u$'}


def load(dirs):
    runs = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, 'numeric', 'eval_*.pt'))):
            r = torch.load(path, weights_only=False)
            tag = os.path.basename(path)[5:-3]
            kind = 'm1' if tag.startswith('m1') else tag
            runs.append({'kind': kind, 'seed': r.get('seed'), 'r': r, 'dir': d})
    return runs


def zh_rate(labels):
    return np.array([np.mean([l == 'zh' for l in row]) for row in labels])


def kl_at(grid, kl, s):
    """Mean KL8 over prompts at s, interpolated in log s / log KL."""
    m = np.maximum(kl.mean(1), 1e-12)
    return float(np.exp(np.interp(np.log(s), np.log(grid), np.log(m))))


def log2r(a, b):
    if not np.isfinite(b):
        return float('nan')
    return float(np.log2(a / b)) if np.isfinite(a) else float('inf')


def decision(runs):
    by = {k: [r for r in runs if r['kind'] == k] for k in ('m0', 'abl', 'm1')}
    if not by['m0']:
        return {}
    m0, abl = by['m0'][0]['r'], (by['abl'][0]['r'] if by['abl'] else None)
    grid, s0 = m0['grid'], m0['s0']
    s50 = lambda r, d: s50_summary(r['grid'], r['curves'][d]['labels'], n_boot=1)['s50']  # noqa: E731
    nat = lambda r: np.mean([l == 'zh' for l in r['nat']['zh_labels']])  # noqa: E731
    out = {'s0': s0, 'm0': {d: s50(m0, d) for d in m0['curves']}, 'nat_zh_m0': nat(m0)}
    if abl is not None:
        out['abl'] = {d: s50(abl, d) for d in abl['curves']}
        out['nat_zh_abl'] = nat(abl)
    out['m1'] = []
    for run in by['m1']:
        r = run['r']
        row = {'seed': run['seed'], 's50': {d: s50(r, d) for d in r['curves']}, 'nat_zh': nat(r)}
        row['G_v'] = log2r(row['s50']['v'], out['m0']['v'])
        row['G_v_own'] = log2r(row['s50']['v_own'], out['m0']['v']) if 'v_own' in r['curves'] else None
        if abl is not None:
            for d in ('c_perp', 'v_lp'):
                row[f'E_{d}'] = log2r(row['s50'][d], out['abl'][d])
                row[f'G_{d}'] = log2r(row['s50'][d], out['m0'][d])
            row['H_shared_excess'] = (out['nat_zh_m0'] - row['nat_zh']) - (out['nat_zh_m0'] - out['nat_zh_abl'])
        row['K_u'] = kl_at(grid, r['kl8']['u'], s0) / kl_at(grid, m0['kl8']['u'], s0)
        row['K_v'] = kl_at(grid, r['kl8']['v'], s0) / kl_at(grid, m0['kl8']['v'], s0)
        row['K_c_perp'] = kl_at(grid, r['kl8']['c_perp'], s0) / kl_at(grid, m0['kl8']['c_perp'], s0)
        if 'collateral' in r:
            row['collateral'] = {k: float(v.mean()) for k, v in r['collateral'].items()}
        out['m1'].append(row)
    return out


def plot_sweep(dirs, out):
    for d in dirs:
        p = os.path.join(d, 'numeric', 'sweep.pt')
        if not os.path.exists(p):
            continue
        sweep = torch.load(p, weights_only=False)
        grid = torch.load(glob.glob(os.path.join(d, 'numeric', 'eval_m0.pt'))[0], weights_only=False)['grid'] \
            if glob.glob(os.path.join(d, 'numeric', 'eval_m0.pt')) else None
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        for i, (layer, sw) in enumerate(sorted(sweep.items())):
            g = grid if grid is not None and len(grid) == len(sw['labels']) else np.arange(len(sw['labels']))
            z = zh_rate(sw['labels'])
            ax.plot(g, z, color=CATEGORICAL[i % len(CATEGORICAL)], lw=1.6)
            ax.text(g[-1] * 1.08, z[-1], f'l={layer}', color=CATEGORICAL[i % len(CATEGORICAL)], va='center',
                    fontsize=8)
        ax.set_xscale('log')
        ax.set_xlim(right=ax.get_xlim()[1] * 2)
        ax.set_xlabel(r'offset norm $s$ (units of $\bar r_\ell$)')
        ax.set_ylabel('zh rate (64 prompts)')
        ax.set_title(r'M0: steering along $\hat v$ by layer', loc='left')
        save(fig, os.path.join(out, 'sweep.png'))


def plot_curves(runs, out, key, fname, ylabel, logy=False):
    names = [d for d in ('v', 'c_perp', 'v_lp', 'v_own', 'u')
             if any(d in (r['r']['curves'] if key == 'labels' else r['r']['kl8']) for r in runs)]
    if key == 'labels':
        names = [d for d in names if d != 'u']
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 2.8), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], names):
        for run in runs:
            r = run['r']
            if key == 'labels':
                if d not in r['curves']:
                    continue
                y = zh_rate(r['curves'][d]['labels'])
            else:
                if d not in r['kl8']:
                    continue
                y = r['kl8'][d].mean(1)
            lw = 1.0 if run['kind'] == 'm1' else 1.8
            ax.plot(r['grid'], y, color=COLORS[run['kind']], lw=lw, alpha=0.85 if run['kind'] == 'm1' else 1.0)
        if 's0' in runs[0]['r'] and np.isfinite(runs[0]['r']['s0']):
            ax.axvline(runs[0]['r']['s0'], color='#bbbbbb', lw=0.8, ls=':')
        ax.set_xscale('log')
        if logy:
            ax.set_yscale('log')
        ax.set_title(DIR_TITLES[d], loc='left')
        ax.set_xlabel(r'$s$')
    axes[0][0].set_ylabel(ylabel)
    kinds = sorted({r['kind'] for r in runs}, key=['m0', 'abl', 'm1'].index)
    for i, k in enumerate(kinds):
        axes[0][-1].text(1.03, 0.95 - 0.1 * i, NAMES[k] + (' (seeds)' if k == 'm1' else ''), color=COLORS[k],
                         transform=axes[0][-1].transAxes, fontsize=8, va='top')
    fig.tight_layout()
    save(fig, os.path.join(out, fname))


def rho_curves(prof, key, tag):
    """rho_k = alpha_k / alpha_l with alpha_k = <Delta h_k, ref_k> / |ref_k|^2 (mean over prompts), and the passive one."""
    norm2 = prof[f'norm_{key}_{tag}'] ** 2
    alpha = prof[f'proj_{key}_{tag}'].mean(1) / norm2
    alpha_pass = prof[f'pass_{key}_{tag}'] / norm2
    return alpha / alpha[0], alpha_pass / alpha_pass[0]


def plot_rho(runs, out):
    runs = [r for r in runs if 'rho' in r['r']]
    if not runs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8))
    for run in runs:
        prof, c = run['r']['rho'], COLORS[run['kind']]
        ks = prof['layers']
        for ax, key in zip(axes[:2], ('v', 'c')):
            rho, rho_pass = rho_curves(prof, key, 'own')
            ax.plot(ks, rho, color=c, lw=1.0 if run['kind'] == 'm1' else 1.8)
            ax.plot(ks, rho_pass, color=c, lw=0.8, ls='--')
        axes[2].plot(ks, prof['norm'].mean(1) / prof['inj'], color=c, lw=1.0 if run['kind'] == 'm1' else 1.8)
    axes[0].set_title(r'$\rho_k$, ref. $v_k$ (dashed: passive)', loc='left')
    axes[1].set_title(r'$\rho_k$, ref. $c_k$ (dashed: passive)', loc='left')
    axes[2].set_title(r'$\|\Delta h_k\| / (s_0\bar r_\ell)$', loc='left')
    for ax in axes:
        ax.set_xlabel('layer $k$')
        ax.axhline(1, color='#cccccc', lw=0.6)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    save(fig, os.path.join(out, 'rho.png'))


def plot_train(dirs, out):
    logs = []
    for d in dirs:
        p = os.path.join(d, 'numeric', 'train_log.json')
        if os.path.exists(p):
            logs.append(json.load(open(p)))
    if not logs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.6))
    for log in logs:
        st = [r['step'] for r in log]
        axes[0].plot(st, [r['kl_steer'] for r in log], color=COLORS['m1'], lw=0.8)
        axes[1].plot(st, [r['kl_anchor'] for r in log], color=COLORS['m1'], lw=0.8)
        cv = [(r['step'], r['cos_v']) for r in log if 'cos_v' in r]
        if cv:
            axes[2].plot(*zip(*cv), color=COLORS['m1'], marker='o', lw=0.8)
    for ax, t in zip(axes, ('steered KL (nats/token)', 'anchor KL (nats/token)', r'cos($\hat v_t, \hat v_0$)')):
        ax.set_title(t, loc='left')
        ax.set_xlabel('step')
    axes[0].set_yscale('log')
    axes[1].set_yscale('log')
    fig.tight_layout()
    save(fig, os.path.join(out, 'train.png'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dirs', nargs='+')
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    runs = load(args.dirs)
    plot_sweep(args.dirs, args.output_dir)
    if runs:
        plot_curves(runs, args.output_dir, 'labels', 'curves.png', 'zh rate (64 prompts)')
        plot_curves(runs, args.output_dir, 'kl8', 'kl8.png', r'KL$_8$ (nats, mean)', logy=True)
        plot_rho(runs, args.output_dir)
    plot_train(args.dirs, args.output_dir)
    dec = decision(runs)
    if dec:
        path = os.path.join(args.output_dir, 'decision.json')
        with open(path, 'w') as f:
            json.dump(dec, f, indent=1, default=float)
        print(json.dumps(dec, indent=1, default=float))


if __name__ == '__main__':
    main()
