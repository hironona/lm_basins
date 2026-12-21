#!/usr/bin/env python3
"""
Plots and summary table for offsurface_compute.py (no model needed).

    offsurface_pr_ln.png   PR of d LN(h_L)/dx0 against the off-surface angle phi (x theta_A), one panel per base group;
                           thin lines: one base point and direction type, thick: median
    offsurface_delta.png   delta(x) = min_t ||x - e_t|| / median ||e_t|| against phi; grey band: real tokens' own
                           nearest-other-token distance (5-95%, line = median)
    offsurface_layers.png  median PR(J_l) against layer l, one line per phi; rows: direction type
    numeric/offsurface_summary.csv  per group x direction x phi: medians and paired differences to phi = 0
PR = (sum s_i^2)^2 / sum s_i^4 over the singular values s_i of the Jacobian.
Run: python experiments/plateau_plane/offsurface_plot.py <output-dir>/numeric/offsurface.pt
"""

import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from common.plotting import CATEGORICAL, GREY, SEQUENTIAL, TEXT, save  # noqa: E402

GROUPS = {'anchor': 'sentence anchors', 'low': 'low sensitivity (plateau)', 'high': 'high sensitivity (boundary)',
          'token': 'random real tokens'}
DIR_COLORS = {'random': CATEGORICAL[0], 'data': CATEGORICAL[1]}
DIR_NAMES = {'random': 'random n', 'data': 'data n (e_t - e_t\')'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('result', help='numeric/offsurface.pt written by offsurface_compute.py')
    parser.add_argument('--output-dir', help='default: the folder above numeric/')
    args = parser.parse_args()
    data = torch.load(args.result, weights_only=False)
    out = args.output_dir or os.path.dirname(os.path.dirname(os.path.abspath(args.result)))
    plot_dir = os.path.join(out, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    base = data['base'].numpy()
    dirs = np.array(data['direction'])
    phis = data['phi_rel'].numpy()
    prs = data['pr'].numpy()  # [P, n_out]
    delta, sens, top = data['delta'].numpy(), data['sensitivity'].numpy(), data['top_token'].numpy()
    groups = [g for g in GROUPS if g in data['base_category']]
    kinds = [k for k in DIR_COLORS if k in dirs]
    phi_levels = sorted(set(phis.tolist()))
    xpos = {p: i for i, p in enumerate(phi_levels)}
    base_row = {b: int(np.flatnonzero((base == b) & (dirs == 'none'))[0]) for b in set(base.tolist())}
    model, prefix = data['config']['model'], data['config']['prefix']
    title = f"{model} · “{prefix} ___” · start layer {data['config']['layer']} · θ_A = {data['theta_A']:.2f} rad"

    def path_of(b, kind):
        """Rows of base b along direction `kind`, ordered by phi (phi = 0 first)."""
        rows = [base_row[b]] + [p for p in np.flatnonzero((base == b) & (dirs == kind))]
        return sorted(rows, key=lambda p: phis[p])

    # Summary table
    summary = []
    print(title)
    print(f"{'group':7s} {'dir':6s} {'phi':>4s}  n  PR_LN med  dPR_LN med  #pos  delta med  sens ratio  argmax kept")
    for g in groups:
        bs = sorted({b for b in base_row if data['base_category'][b] == g})
        for kind in kinds:
            for phi in phi_levels:
                rows = [p for b in bs for p in path_of(b, kind) if phis[p] == phi]
                b0 = [base_row[base[p]] for p in rows]
                dpr = prs[rows, -1] - prs[b0, -1]
                rec = dict(group=g, direction=kind, phi_rel=phi, n=len(rows),
                           PR_LN=np.median(prs[rows, -1]), dPR_LN=np.median(dpr), n_pos=int((dpr > 0).sum()),
                           log10_PR_ratio=np.median(np.log10(prs[rows, -1] / prs[b0, -1])),
                           PR_first=np.median(prs[rows, 0]), delta=np.median(delta[rows]),
                           sens_ratio=np.median(sens[rows] / sens[b0]), argmax_kept=float(np.mean(top[rows] == top[b0])))
                summary.append(rec)
                print(f"{g:7s} {kind:6s} {phi:4.1f} {len(rows):2d}  {rec['PR_LN']:9.2f}  {rec['dPR_LN']:+10.2f}  "
                      f"{rec['n_pos']:2d}/{len(rows):<2d} {rec['delta']:9.3f}  {rec['sens_ratio']:10.3g}  "
                      f"{rec['argmax_kept']:.2f}")
    ref = data['delta_ref'].numpy()
    print(f"delta of real tokens to their nearest other token: median {np.median(ref):.3f}, "
          f"5-95% {np.quantile(ref, 0.05):.3f}-{np.quantile(ref, 0.95):.3f}")
    with open(os.path.join(os.path.dirname(os.path.abspath(args.result)), 'offsurface_summary.csv'), 'w',
              newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # Figures 1 and 2: PR(LN) and delta against phi
    for name, values, ylabel, ylog in (('pr_ln', prs[:, -1], 'PR of J_LN (ln_final output)', True),
                                       ('delta', delta, 'δ = min_t ‖x − e_t‖ / median ‖e_t‖', False)):
        fig, axes = plt.subplots(1, len(groups), figsize=(3.3 * len(groups), 3.2), sharey=True, layout='constrained')
        axes = np.atleast_1d(axes)
        for ax, g in zip(axes, groups):
            bs = sorted({b for b in base_row if data['base_category'][b] == g})
            if name == 'delta':
                ax.axhspan(np.quantile(ref, 0.05), np.quantile(ref, 0.95), color=GREY, alpha=0.35, lw=0)
                ax.axhline(np.median(ref), color=GREY, lw=1)
            for kind in kinds:
                paths = [path_of(b, kind) for b in bs]
                xs = [xpos[float(phis[p])] for p in paths[0]]
                for rows in paths:
                    ax.plot(xs, values[rows], color=DIR_COLORS[kind], lw=0.7, alpha=0.35)
                ax.plot(xs, np.median(np.array([values[r] for r in paths]), axis=0), color=DIR_COLORS[kind], lw=2.2)
            ax.set_title(f"{GROUPS[g]} (n={len(bs)})")
            ax.set_xticks(range(len(phi_levels)), [f"{p:g}" for p in phi_levels])
            ax.set_xlabel('φ / θ_A (angle off the base point)')
            if ylog:
                ax.set_yscale('log')
            ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        axes[0].set_ylabel(ylabel)
        handles = [Line2D([], [], color=DIR_COLORS[k], lw=2.2, label=DIR_NAMES[k]) for k in kinds]
        if name == 'delta':
            handles.append(Line2D([], [], color=GREY, lw=6, alpha=0.5, label='real tokens (5-95%, median)'))
        fig.legend(handles=handles, loc='outside lower center', ncol=len(handles))
        fig.suptitle(title + ' · thin: one base, thick: median')
        save(fig, os.path.join(plot_dir, f'offsurface_{name}.png'))

    # Figure 3: PR(J_l) against layer, median per phi
    out_layers = data['out_layers']
    colors = {phi: (TEXT if phi == 0 else SEQUENTIAL(0.35 + 0.65 * i / max(1, len(phi_levels) - 1)))
              for i, phi in enumerate(phi_levels)}
    fig, axes = plt.subplots(len(kinds), len(groups), figsize=(3.3 * len(groups), 2.9 * len(kinds)), sharex=True,
                             sharey=True, layout='constrained', squeeze=False)
    for r, kind in enumerate(kinds):
        for c, g in enumerate(groups):
            ax = axes[r, c]
            bs = sorted({b for b in base_row if data['base_category'][b] == g})
            for phi in phi_levels:
                rows = [p for b in bs for p in path_of(b, kind) if phis[p] == phi]
                ax.plot(range(len(out_layers)), np.median(prs[rows], axis=0), color=colors[phi], lw=1.8,
                        label=f"φ = {phi:g} θ_A")
            ax.set_yscale('log')
            ax.set_xticks(range(len(out_layers)), [str(l) for l in out_layers], fontsize=7)
            ax.grid(axis='y', color='#e6e6e6', lw=0.6)
            if r == 0:
                ax.set_title(f"{GROUPS[g]} (n={len(bs)})")
            if r == len(kinds) - 1:
                ax.set_xlabel('layer l (last tick: ln_final output)')
            if c == 0:
                ax.set_ylabel(f"PR of J_l, median\n({DIR_NAMES[kind]})")
    handles = [Line2D([], [], color=colors[p], lw=1.8, label=f"φ = {p:g} θ_A") for p in phi_levels]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles))
    fig.suptitle(title)
    save(fig, os.path.join(plot_dir, 'offsurface_layers.png'))


if __name__ == '__main__':
    main()
