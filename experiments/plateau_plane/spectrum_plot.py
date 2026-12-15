#!/usr/bin/env python3
"""
Plots for spectrum_compute.py (no model needed).

Per result file (next to it):
    *_spectrum.png  participation ratio of J_l = dh_l/dx0 against layer l (last tick = the ln_final output), and the
                    normalized gain spectrum gamma_i of the ln_final output, one line per start point by category
With --bands OUT.png: n_tenth and n_band at the ln_final output, per run and category.
With --layer-bands OUT.png: n_tenth and n_band against layer l.

Definitions (s = singular values of J, sorted descending):
    PR  = (sum_i s_i^2)^2 / sum_i s_i^4         (1 = one direction survives, d = all equally)
    gamma_i = s_i ||x0|| / ||f(x0)||            (relative output change per relative input change along v_i;
                                                 < 1: the direction is compressed relative to the point's own scale)
    n_tenth = #{i : gamma_i >= 0.1},  n_band = #{i : 0.1 <= gamma_i < 1}
Run: python experiments/plateau_plane/spectrum_plot.py <file>_spectrum.pt [...] [--bands out.png] [--layer-bands out.png]
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from common.plotting import CATEGORICAL, GREY, TEXT, save  # noqa: E402

COLORS = {'anchor': TEXT, 'low': CATEGORICAL[0], 'high': CATEGORICAL[1], 'random': GREY}
NAMES = {'anchor': 'sentence anchors', 'low': 'low sensitivity (plateau)', 'high': 'high sensitivity (boundary)',
         'random': 'random grid points (random init)'}
OFFSETS = {'anchor': -0.24, 'low': -0.08, 'high': 0.08, 'random': 0.24}  # x offsets of the categories in --bands


def pr(s):
    s2 = s.astype(np.float64) ** 2
    return s2.sum(-1) ** 2 / (s2 ** 2).sum(-1)


def gamma(data):
    """Normalized gains [P, n_out, d] of every output (index into out_layers)."""
    s = data['spectra'].numpy().astype(np.float64)
    return s * (data['x0_norm'].numpy()[:, None, None] / data['out_norms'].numpy()[:, :, None])


def band_counts(gm):
    """n_tenth and n_band over the last axis of the normalized gains."""
    return {'n_tenth': (gm >= 0.1).sum(-1), 'n_band': ((gm >= 0.1) & (gm < 1)).sum(-1)}


def run_name(data):
    c = data['config']
    prompt = '“' + c['prefix'] + ' ___”'
    return f"{c['model'].split('/')[-1]}{' (random init)' if data['random_init'] else ''} · {prompt}"


def layer_ticks(ax, labels):
    x = np.arange(len(labels))
    ticks = x[::max(1, len(x) // 6)].tolist()
    if x[-1] not in ticks:
        ticks.append(x[-1])
    ax.set_xticks(ticks, [str(labels[t]) for t in ticks])


def per_file(path):
    data = torch.load(path, weights_only=False)
    stem = os.path.splitext(path)[0]
    s = data['spectra'].numpy()  # [P, n_out, d]
    gm = gamma(data)[:, -1]  # [P, d] ln_final output
    cnt = band_counts(gm)
    cats = np.array(data['categories'])
    out_layers = data['out_layers']
    present = [c for c in COLORS if (cats == c).any()]
    d = s.shape[-1]

    print(f"{run_name(data)} (d={d}): median over points [min..max]")
    for c in present:
        sel = cats == c
        row = []
        for j, name in ((-2, 'h_L'), (-1, 'LN')):
            v = pr(s[sel, j])
            row.append(f"PR({name}) {np.median(v):.1f} [{v.min():.1f}..{v.max():.1f}]")
        for key in ('n_tenth', 'n_band'):
            v = cnt[key][sel]
            row.append(f"{key}(LN) {np.median(v):.0f} [{v.min()}..{v.max()}]")
        row.append(f"gamma_1(LN) {np.median(gm[sel, 0]):.2f}")
        lmin = np.array(out_layers[:-1])[np.argmin(pr(s[sel, :-1]), axis=1)]
        print(f"  {c:7s} n={int(sel.sum()):2d}: " + '  '.join(row) + f"  layer of min PR: {lmin.tolist()}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    ax = axes[0]
    x = np.arange(len(out_layers))
    for c in present:
        vals = pr(s[cats == c])  # [n, n_out]
        for v in vals:
            ax.plot(x, v, color=COLORS[c], lw=0.6, alpha=0.35)
        ax.plot(x, np.median(vals, 0), color=COLORS[c], lw=2.0)
    ax.set_yscale('log')
    ax.set_ylabel('participation ratio of J_l')
    layer_ticks(ax, out_layers)
    ax.set_xlabel('layer l (last tick: ln_final output)')
    ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    ax = axes[1]
    i = np.arange(1, d + 1)
    for c in present:
        for v in gm[cats == c]:
            ax.plot(i, v, color=COLORS[c], lw=0.7, alpha=0.6)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_ylim(max(1e-6, np.percentile(gm[:, -1], 5) * 0.5), gm.max() * 2)
    ax.axhline(1.0, color='#888888', lw=0.8, ls=':')
    ax.set_xlabel('singular value index i')
    ax.set_ylabel('γ_i = s_i ‖x₀‖ / ‖f(x₀)‖  (ln_final output)', fontsize=8)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    handles = [Line2D([], [], color=COLORS[c], lw=2, label=f"{NAMES[c]} (n={int((cats == c).sum())})") for c in present]
    fig.legend(handles=handles, loc='outside lower center', ncol=2)
    fig.suptitle(f"{run_name(data)} · J_l = ∂h_l/∂x₀ from layer {data['config']['layer']} (thin: points, thick: median)")
    save(fig, f"{stem}.png")
    return data


def bands(datas, path):
    """Per run and category: n_tenth = #{gamma >= 0.1} and n_band = #{0.1 <= gamma < 1} at the ln_final output."""
    runs = [run_name(d) for d in datas]
    fig, axes = plt.subplots(2, 1, figsize=(max(7, 0.9 * len(runs) + 3), 5.6), sharex=True, layout='constrained')
    print('band counts (ln_final output), median n_tenth/n_band per category')
    for r, data in enumerate(datas):
        cats = np.array(data['categories'])
        counts = band_counts(gamma(data)[:, -1])
        for ax, key in zip(axes, ('n_tenth', 'n_band')):
            for cat in COLORS:
                if (cats == cat).any():
                    v = np.maximum(counts[key][cats == cat], 0.5)  # 0 drawn at 0.5 on the log axis
                    ax.scatter(np.full(len(v), r + OFFSETS[cat]), v, s=12, color=COLORS[cat], alpha=0.7, linewidths=0)
                    ax.plot([r + OFFSETS[cat] - 0.06, r + OFFSETS[cat] + 0.06], [np.median(v)] * 2, color=COLORS[cat],
                            lw=2)
        parts = [f"{cat} {np.median(counts['n_tenth'][cats == cat]):.0f}/{np.median(counts['n_band'][cats == cat]):.0f}"
                 for cat in COLORS if (cats == cat).any()]
        print(f"  {runs[r]:44s} " + '  '.join(parts))
    axes[0].set_ylabel('#{γ_i ≥ 0.1}', fontsize=9)
    axes[1].set_ylabel('#{0.1 ≤ γ_i < 1}', fontsize=9)
    for ax in axes:
        ax.set_yscale('log')
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    axes[-1].set_xticks(range(len(runs)), runs, rotation=30, ha='right', fontsize=8)
    handles = [Line2D([], [], marker='o', ls='none', color=COLORS[c], label=NAMES[c]) for c in COLORS]
    fig.legend(handles=handles, loc='outside lower center', ncol=4)
    fig.suptitle('Directions kept (γ ≥ 0.1) and moderately compressed (0.1 ≤ γ < 1) at the ln_final output '
                 '(bar: median)')
    save(fig, path)


def layer_bands(datas, path):
    """
    n_tenth = #{gamma_i(l) >= 0.1} and n_band = #{0.1 <= gamma_i(l) < 1} against layer l, where
    gamma_i(l) = s_i(J_l) ||x0|| / ||h_l(x0)|| (last tick: ln_final output, normalized by ||LN(h_L(x0))||).
    Layer 0 is the identity map (gamma_i = 1 for all i): n_tenth = d, n_band = 0, drawn as the first point of n_tenth.
    Grid: one row per model, columns (prompt, metric). Random-init runs are overlaid in grey on their trained run.
    """
    trained = [d for d in datas if not d['random_init']]
    rand = {(d['config']['model'], d['config']['prefix']): d for d in datas if d['random_init']}
    models = list(dict.fromkeys(d['config']['model'] for d in trained))
    prompts = list(dict.fromkeys(d['config']['prefix'] for d in trained))
    metrics = (('n_tenth', '$n_{0.1} = \\#\\{\\gamma_i \\geq 0.1\\}$'),
               ('n_band', '$n_{[0.1,1)} = \\#\\{0.1 \\leq \\gamma_i < 1\\}$'))
    fig, axes = plt.subplots(len(models), len(prompts) * 2, figsize=(3.3 * len(prompts) * 2, 2.5 * len(models)),
                             layout='constrained', squeeze=False)

    def counts(data):  # [P, 1 + n_out] per metric, layer 0 (identity) first
        out = band_counts(gamma(data))
        P, d = data['spectra'].shape[0], data['spectra'].shape[-1]
        return {'n_tenth': np.concatenate([np.full((P, 1), d), out['n_tenth']], 1),
                'n_band': np.concatenate([np.zeros((P, 1), int), out['n_band']], 1)}

    print('median n_tenth / n_band per layer (ln_final last)')
    for r, model in enumerate(models):
        for p, prefix in enumerate(prompts):
            data = next((d for d in trained if d['config']['model'] == model and d['config']['prefix'] == prefix), None)
            if data is None:
                continue
            d = data['spectra'].shape[-1]
            cats = np.array(data['categories'])
            labels = ['0'] + [str(l) for l in data['out_layers']]
            x = np.arange(len(labels))
            cnt = counts(data)
            series = [(c, cnt, cats) for c in ('anchor', 'low', 'high') if (cats == c).any()]
            rd = rand.get((model, prefix))
            if rd is not None:
                series.insert(0, ('random', counts(rd), np.array(rd['categories'])))
            for m, (key, ylabel) in enumerate(metrics):
                ax = axes[r, 2 * p + m]
                k0 = 0 if key == 'n_tenth' else 1  # n_band at layer 0 is 0 by definition: not drawn
                lo = np.inf
                for c, cn, cc in series:
                    vals = np.maximum(cn[key][cc == c][:, k0:], 0.5)  # 0 drawn at 0.5 on the log axis
                    lo = min(lo, vals.min())
                    for v in vals:
                        ax.plot(x[k0:], v, color=COLORS[c], lw=0.5, alpha=0.25)
                    ax.plot(x[k0:], np.median(vals, 0), color=COLORS[c], lw=1.2 if c == 'random' else 1.8)
                ax.set_yscale('log')
                ax.set_ylim(lo * 0.6, d * 1.6)
                ax.axhline(d, color='#888888', lw=0.6, ls=':')
                layer_ticks(ax, labels)
                ax.grid(axis='y', color='#e6e6e6', lw=0.6)
                if r == 0:
                    ax.set_title(f"“{prefix} ___” · {ylabel}", fontsize=9, loc='left')
                if r == len(models) - 1:
                    ax.set_xlabel('layer l (last: ln_final)')
                if 2 * p + m == 0:
                    ax.set_ylabel(f"{model.split('/')[-1]} (d={d})", fontsize=9)
            for c in ('low', 'high'):
                for key in ('n_tenth', 'n_band'):
                    med = np.median(cnt[key][cats == c], 0).astype(int).tolist()
                    print(f"  {model.split('/')[-1]:14s} {prefix:13s} {c:4s} {key:7s} {med}")
    handles = [Line2D([], [], color=COLORS[c], lw=2, label=NAMES[c]) for c in COLORS]
    fig.legend(handles=handles, loc='outside lower center', ncol=4)
    fig.suptitle('Directions kept by the start → layer-l Jacobian, '
                 '$\\gamma_i(l) = s_i(J_l)\\,\\| x_0\\| / \\| h_l(x_0)\\|$ '
                 '(thin: points, thick: median; dotted: d)')
    save(fig, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', nargs='+', help='*_spectrum*.pt files written by spectrum_compute.py')
    parser.add_argument('--bands', help='also write the ln_final band-count figure (n_tenth, n_band) to this path')
    parser.add_argument('--layer-bands', help='also write n_tenth and n_band against layer to this path')
    args = parser.parse_args()
    datas = [per_file(p) for p in args.results]
    if args.bands:
        bands(datas, args.bands)
    if args.layer_bands:
        layer_bands(datas, args.layer_bands)


if __name__ == '__main__':
    main()
