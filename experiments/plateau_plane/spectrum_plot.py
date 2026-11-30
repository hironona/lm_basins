#!/usr/bin/env python3
"""
Plots for spectrum_compute.py (no model needed).

Per result file (next to it):
    *_spectrum.png  effective dimension of J_l = dh_l/dx0 against layer l (participation ratio and k90; last tick = the
                    ln_final output), and the normalized gain spectrum gamma_i of the last residual and of the ln_final
                    output, one line per start point by category
    *_finite_r.png  semi-axes of the image of a radius-r sphere: gain ||h_L(x0 + r v_i) - h_L(x0)|| / r along right
                    singular vectors v_i for each r, next to the linear limit s_i (median over the category's points)
With --summary OUT.png and several files: last-layer effective dimension per run and category.
With --bands OUT.png: n_tenth and n_band per run and category, with a uniform-gain control (see bands()).

Definitions (s = singular values of J, sorted descending):
    PR  = (sum_i s_i^2)^2 / sum_i s_i^4         (1 = one direction survives, d = all equally)
    k90 = min k such that sum_{i<=k} s_i^2 >= 0.9 sum_i s_i^2
    n01 = #{i : s_i / s_1 > 0.01}               (directions keeping >= 1% of the largest gain)
    gamma_i = s_i ||x0|| / ||f(x0)||            (relative output change per relative input change along v_i;
                                                 < 1: the direction is compressed relative to the point's own scale)
    n_keep = #{i : gamma_i >= 1},  n_tenth = #{i : gamma_i >= 0.1},  n_band = #{i : 0.1 <= gamma_i < 1}
Run: python experiments/plateau_plane/spectrum_plot.py <file>_spectrum.pt [...] [--summary out.png]
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from common.plotting import CATEGORICAL, GREY, SEQUENTIAL, TEXT, save  # noqa: E402

COLORS = {'anchor': TEXT, 'low': CATEGORICAL[0], 'high': CATEGORICAL[1], 'random': GREY}
NAMES = {'anchor': 'sentence anchors', 'low': 'low sensitivity (plateau)', 'high': 'high sensitivity (boundary)',
         'random': 'random grid points (random init)'}


def pr(s):
    s2 = s.astype(np.float64) ** 2
    return s2.sum(-1) ** 2 / (s2 ** 2).sum(-1)


def k90(s):
    s2 = s.astype(np.float64) ** 2
    return (np.cumsum(s2, -1) / s2.sum(-1, keepdims=True) < 0.9).sum(-1) + 1


def n01(s):
    return (s / s[..., :1] > 0.01).sum(-1)


def gamma(data, j):
    """Normalized gains [P, d] of output j (index into out_layers)."""
    s = data['spectra'].numpy()[:, j].astype(np.float64)
    return s * (data['x0_norm'].numpy()[:, None] / data['out_norms'].numpy()[:, j][:, None])


def run_name(data):
    c = data['config']
    prompt = '“' + c['prefix'] + ' ___”'
    return f"{c['model'].split('/')[-1]}{' (random init)' if data['random_init'] else ''} · {prompt}"


def per_file(path):
    data = torch.load(path, weights_only=False)
    stem = os.path.splitext(path)[0]
    s = data['spectra'].numpy()  # [P, n_out, d]
    cats = np.array(data['categories'])
    out_layers = data['out_layers']
    x = np.arange(len(out_layers))
    present = [c for c in COLORS if (cats == c).any()]
    d = s.shape[-1]

    print(f"{run_name(data)} (d={d}): last-layer h_L / LN output, median over points [min..max]")
    for c in present:
        sel = s[cats == c]
        row = []
        for j, name in ((-2, 'h_L'), (-1, 'LN')):
            for f, fname in ((pr, 'PR'), (k90, 'k90'), (n01, 'n01')):
                v = f(sel[:, j])
                row.append(f"{fname}({name}) {np.median(v):.1f} [{v.min():.1f}..{v.max():.1f}]")
        for j, name in ((-2, 'h_L'), (-1, 'LN')):
            gm = gamma(data, j)[cats == c]
            for thr, tname in ((1.0, 'n_keep'), (0.1, 'n_tenth')):
                v = (gm >= thr).sum(1)
                row.append(f"{tname}({name}) {np.median(v):.0f} [{v.min()}..{v.max()}]")
            row.append(f"gamma_1({name}) {np.median(gm[:, 0]):.2f}")
        lmin = np.array(out_layers[:-1])[np.argmin(pr(sel[:, :-1]), axis=1)]
        print(f"  {c:7s} n={len(sel):2d}: " + '  '.join(row) + f"  layer of min PR: {lmin.tolist()}")

    # Figure 1: effective dimension by layer + last-layer spectrum
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6), layout='constrained')
    for ax, f, label in ((axes[0], pr, 'participation ratio of J_l'), (axes[1], k90, 'k90 of J_l')):
        for c in present:
            vals = f(s[cats == c])  # [n, n_out]
            for v in vals:
                ax.plot(x, v, color=COLORS[c], lw=0.6, alpha=0.35)
            ax.plot(x, np.median(vals, 0), color=COLORS[c], lw=2.0)
        ax.set_yscale('log')
        ax.set_ylabel(label)
        ticks = x[::max(1, len(x) // 7)].tolist()
        if x[-1] not in ticks:
            ticks.append(x[-1])
        ax.set_xticks(ticks, [str(out_layers[t]) for t in ticks])
        ax.set_xlabel('layer l (last tick: ln_final output)')
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    i = np.arange(1, d + 1)
    for ax, j, name in ((axes[2], -2, 'last residual h_L'), (axes[3], -1, 'ln_final output')):
        gm = gamma(data, j)
        for c in present:
            for v in gm[cats == c]:
                ax.plot(i, v, color=COLORS[c], lw=0.7, alpha=0.6)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_ylim(max(1e-6, np.percentile(gm[:, -1], 5) * 0.5), gm.max() * 2)
        ax.axhline(1.0, color='#888888', lw=0.8, ls=':')
        ax.set_xlabel('singular value index i')
        ax.set_ylabel(f'γ_i = s_i ‖x₀‖ / ‖f(x₀)‖  ({name})', fontsize=8)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    handles = [Line2D([], [], color=COLORS[c], lw=2, label=f"{NAMES[c]} (n={int((cats == c).sum())})") for c in present]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles))
    fig.suptitle(f"{run_name(data)} · J_l = ∂h_l/∂x₀ from layer {data['config']['layer']} (thin: points, thick: median)")
    save(fig, f"{stem}.png")

    # Figure 2: finite r vs linear gains along singular directions
    n_sv = len(data['sv_index'])
    gains = data['gains'].numpy()[:, :n_sv, :, :, 0].mean(axis=3)  # [P, n_sv, n_r] h_L, mean over the two signs
    lin = data['linear_gains'].numpy()[:, :n_sv, 0]  # [P, n_sv] = s_i
    rand_g = data['gains'].numpy()[:, n_sv:, :, :, 0].mean(axis=(1, 3))  # [P, n_r] random directions
    rand_lin = data['linear_gains'].numpy()[:, n_sv:, 0].mean(axis=1)
    radii = data['config']['spectrum']['radii']
    idx = data['sv_index'].numpy() + 1
    cats_fr = [c for c in present if c != 'anchor'] or present
    fig, axes = plt.subplots(1, len(cats_fr), figsize=(4.6 * len(cats_fr), 3.6), sharey=True, layout='constrained',
                             squeeze=False)
    rcolors = SEQUENTIAL(np.linspace(0.3, 1.0, len(radii)))
    for ax, c in zip(axes[0], cats_fr):
        sel = cats == c
        ax.plot(idx, np.median(lin[sel], 0), color=TEXT, lw=2.2, label='r → 0 (s_i)')
        for k, r in enumerate(radii):
            ax.plot(idx, np.median(gains[sel][:, :, k], 0), color=rcolors[k], lw=1.3, marker='o', ms=3, label=f"r = {r}")
            ax.scatter([d * 1.25], [np.median(rand_g[sel][:, k])], color=rcolors[k], marker='s', s=18, zorder=4)
        ax.scatter([d * 1.25], [np.median(rand_lin[sel])], color=TEXT, marker='s', s=18, zorder=4)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('index i of the input direction v_i (square: random directions)')
        ax.set_title(NAMES[c], fontsize=9)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    axes[0, 0].set_ylabel('‖h_L(x₀ + r v_i) − h_L(x₀)‖ / r')
    axes[0, -1].legend(title='r (× anchor triangle)', loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"{run_name(data)} · finite-r semi-axes of the sphere image vs the linear limit (median over points)")
    save(fig, f"{stem}_finite_r.png")
    return data


def summary(datas, path):
    runs = [run_name(d) for d in datas]
    keep = lambda dt, j: (gamma(dt, j) >= 1.0).sum(1)  # noqa: E731
    metrics = (('PR', lambda dt, j: pr(dt['spectra'].numpy()[:, j]), -2, 'PR of J_L (last residual)'),
               ('PR', lambda dt, j: pr(dt['spectra'].numpy()[:, j]), -1, 'PR of ∂LN(h_L)/∂x₀'),
               ('n_keep', keep, -1, '#{γ_i ≥ 1} (ln_final output)'))
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(7, 0.9 * len(runs) + 3), 2.6 * len(metrics)),
                             sharex=True, layout='constrained')
    offsets = {'anchor': -0.24, 'low': -0.08, 'high': 0.08, 'random': 0.24}
    for ax, (_, f, j, label) in zip(axes, metrics):
        for r, data in enumerate(datas):
            cats = np.array(data['categories'])
            vals = f(data, j)
            for c in COLORS:
                if (cats == c).any():
                    v = np.maximum(vals[cats == c], 0.5)  # 0 counts drawn at 0.5 on the log axis
                    ax.scatter(np.full(len(v), r + offsets[c]), v, s=12, color=COLORS[c], alpha=0.7, linewidths=0)
                    ax.plot([r + offsets[c] - 0.06, r + offsets[c] + 0.06], [np.median(v)] * 2, color=COLORS[c], lw=2)
        ax.set_yscale('log')
        ax.set_ylabel(label, fontsize=8)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    axes[-1].set_xticks(range(len(runs)), runs, rotation=30, ha='right', fontsize=8)
    handles = [Line2D([], [], marker='o', ls='none', color=COLORS[c], label=NAMES[c]) for c in COLORS]
    fig.legend(handles=handles, loc='outside lower center', ncol=4)
    fig.suptitle('Effective dimension of the start → last-layer Jacobian at each start point (bar: median)')
    save(fig, path)


def gain_ratio(data, j=-1):
    """
    Uniform gain factor c of high- over low-sensitivity points: median over i in [10, d/4] of
    median_high(gamma_i) / median_low(gamma_i) (None if a group is missing).
    """
    cats = np.array(data['categories'])
    if not ((cats == 'low').any() and (cats == 'high').any()):
        return None
    gm = gamma(data, j)
    d = gm.shape[1]
    i = np.arange(9, d // 4)
    return float(np.median(np.median(gm[cats == 'high'][:, i], 0) / np.median(gm[cats == 'low'][:, i], 0)))


def bands(datas, path, j=-1):
    """
    Per run and category: n_tenth = #{gamma >= 0.1} and n_band = #{0.1 <= gamma < 1} (ln_final output). Control: the
    band count the high points would have if they differed from the low points only by the uniform gain c
    (each low point's spectrum times c), drawn as hollow diamonds.
    """
    runs = [run_name(d) for d in datas]
    fig, axes = plt.subplots(2, 1, figsize=(max(7, 0.9 * len(runs) + 3), 5.6), sharex=True, layout='constrained')
    offsets = {'anchor': -0.24, 'low': -0.08, 'high': 0.08, 'random': 0.24}
    print('band counts (ln_final output), median per category; scale-only control for high = low spectra x c')
    for r, data in enumerate(datas):
        cats = np.array(data['categories'])
        gm = gamma(data, j)
        counts = {'n_tenth': (gm >= 0.1).sum(1), 'n_band': ((gm >= 0.1) & (gm < 1)).sum(1)}
        c = gain_ratio(data, j)
        pred = None
        if c is not None:
            g_low = gm[cats == 'low'] * c
            pred = {'n_tenth': (g_low >= 0.1).sum(1), 'n_band': ((g_low >= 0.1) & (g_low < 1)).sum(1)}
        for ax, key in zip(axes, ('n_tenth', 'n_band')):
            for cat in COLORS:
                if (cats == cat).any():
                    v = np.maximum(counts[key][cats == cat], 0.5)  # 0 drawn at 0.5 on the log axis
                    ax.scatter(np.full(len(v), r + offsets[cat]), v, s=12, color=COLORS[cat], alpha=0.7, linewidths=0)
                    ax.plot([r + offsets[cat] - 0.06, r + offsets[cat] + 0.06], [np.median(v)] * 2, color=COLORS[cat],
                            lw=2)
            if pred is not None:
                ax.scatter([r + 0.2], [max(np.median(pred[key]), 0.5)], marker='D', s=36, facecolors='none',
                           edgecolors=COLORS['high'], linewidths=1.3, zorder=5)
        parts = []
        for cat in ('anchor', 'low', 'high', 'random'):
            if (cats == cat).any():
                parts.append(f"{cat} {np.median(counts['n_tenth'][cats == cat]):.0f}/"
                             f"{np.median(counts['n_band'][cats == cat]):.0f}")
        extra = '' if c is None else (f"  | c = {c:.2f}, high predicted from low x c: "
                                      f"{np.median(pred['n_tenth']):.0f}/{np.median(pred['n_band']):.0f}")
        print(f"  {runs[r]:44s} n_tenth/n_band: " + '  '.join(parts) + extra)
    axes[0].set_ylabel('#{γ_i ≥ 0.1}', fontsize=9)
    axes[1].set_ylabel('#{0.1 ≤ γ_i < 1}', fontsize=9)
    for ax in axes:
        ax.set_yscale('log')
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    axes[-1].set_xticks(range(len(runs)), runs, rotation=30, ha='right', fontsize=8)
    handles = [Line2D([], [], marker='o', ls='none', color=COLORS[c], label=NAMES[c]) for c in COLORS]
    handles.append(Line2D([], [], marker='D', ls='none', mfc='none', mec=COLORS['high'],
                          label='high predicted from low × uniform gain c'))
    fig.legend(handles=handles, loc='outside lower center', ncol=3)
    fig.suptitle('Directions kept (γ ≥ 0.1) and moderately compressed (0.1 ≤ γ < 1) at the ln_final output '
                 '(bar: median)')
    save(fig, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', nargs='+', help='*_spectrum*.pt files written by spectrum_compute.py')
    parser.add_argument('--summary', help='also write a cross-run summary figure to this path')
    parser.add_argument('--bands', help='also write the band-count figure (n_tenth, n_band) to this path')
    args = parser.parse_args()
    datas = [per_file(p) for p in args.results]
    if args.summary:
        summary(datas, args.summary)
    if args.bands:
        bands(datas, args.bands)


if __name__ == '__main__':
    main()
