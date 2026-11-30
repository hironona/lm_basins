#!/usr/bin/env python3
"""
Anchor robustness of the residual-shift arrows (no model needed; reads arrows_compute.py's file).

For an anchor a, arrow_a(h) = P_h[Δ(h) - Δ(a)] (Δ = f - id over blocks layer..last). Anchors:
    sentence   the three sentence activations (big, large, in)
    zone       n_random random grid points from each anchor's argmax zone (seeded)
    uniform    n_random random grid points over the whole grid (control)
    mean       anchor-free control: Δ(a) replaced by the grid mean of Δ
Outputs (next to the input file):
    *_arrows_fields.png  small multiples of arrow fields on the argmax map, anchor marked
    *_arrows_scores.png  attraction score of each field toward its own anchor, the sentence anchors, and random targets
    *_arrows_metrics.json
Attraction score of a field toward a target t: mean over grid points h (farther than 2 grid cells from t) of
cos(arrow(h), t - h) in chart coordinates. 1 = every arrow points at t, 0 = unrelated. The local score uses only
grid points within LOCAL_RADIUS of t (is t a sink of the field?); the global one all grid points.
Run: python experiments/plateau_plane/arrows_plot.py outputs/plateau_plane/gpt2/<file>_arrows.pt
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from common.plotting import CATEGORICAL, GREY, TEXT, draw_arrows, draw_boundaries, heatmap, save  # noqa: E402

N_TARGETS_NULL = 300  # random target points for the null distribution of the attraction score
EXCLUDE_CELLS = 2  # grid points within this many cells of the target are left out of the score
LOCAL_RADIUS = 0.15  # chart units; the local score uses only grid points within this distance of the target


def cos_rows(x, y):
    """Row-wise cosine of [..., 2] arrays (NaN where either is zero)."""
    nx, ny = np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (x * y).sum(-1) / (nx * ny)


def attraction(field, grid, target, min_dist, max_dist=np.inf):
    """Mean cos(arrow(h), target - h) over grid points with min_dist < |target - h| <= max_dist."""
    to_t = target[None] - grid
    dist = np.linalg.norm(to_t, axis=-1)
    keep = (dist > min_dist) & (dist <= max_dist)
    return float(np.nanmean(cos_rows(field[keep], to_t[keep])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('result', help='*_arrows.pt file written by arrows_compute.py')
    args = parser.parse_args()
    data = torch.load(args.result, weights_only=True)
    stem = os.path.splitext(args.result)[0]
    cfg = data['config']
    rng = np.random.default_rng(cfg['arrows']['seed'])
    k_rand = cfg['arrows']['n_random']

    u, v = data['axis_u'].numpy(), data['axis_v'].numpy()
    res = len(u)
    vv, uu = np.meshgrid(v, u, indexing='ij')
    grid = np.stack([uu.reshape(-1), vv.reshape(-1)], axis=1)  # [N, 2] chart coords, row-major like the data
    labels = data['labels'].numpy()
    proj = torch.linalg.pinv(data['jac_s']).numpy()  # [N, 2, k]: P_h in S-coordinates
    delta_s = data['delta_s'].numpy()  # [N, k]
    ts = data['token_strings']
    words = cfg['words']
    anchor_coords = data['anchor_coords'].numpy().astype(np.float64)
    anchor_tokens = data['anchor_labels'].tolist()
    min_dist = EXCLUDE_CELLS * (u[1] - u[0])

    def field(ref_s):
        return np.einsum('nik,nk->ni', proj, delta_s - ref_s[None])  # [N, 2]

    # Zones: argmax regions of the sentence anchors' tokens (the three largest regions if they share a token)
    zone_tokens = list(dict.fromkeys(anchor_tokens))
    ids, counts = np.unique(labels, return_counts=True)
    for t in ids[np.argsort(-counts)]:
        if len(zone_tokens) >= 3:
            break
        if t not in zone_tokens:
            zone_tokens.append(int(t))

    # Anchors: (kind, name, chart coords, Δ in S)
    anchors = []
    for a, w in enumerate(words):
        anchors.append(dict(kind='sentence', name=w, row=a, coord=anchor_coords[a],
                            ref=data['anchor_delta_s'][a].numpy()))
    for z, tok in enumerate(zone_tokens):
        idx = rng.choice(np.flatnonzero(labels == tok), size=k_rand, replace=False)
        for i in idx:
            anchors.append(dict(kind='zone', name=f"zone {ts[tok]!r}", row=z, coord=grid[i], ref=delta_s[i]))
    for i in rng.choice(len(grid), size=k_rand, replace=False):
        anchors.append(dict(kind='uniform', name='uniform', row=3, coord=grid[i], ref=delta_s[i]))
    anchors.append(dict(kind='mean', name='grid mean Δ', row=3, coord=None, ref=delta_s.mean(0)))
    fields = [field(a['ref']) for a in anchors]

    # Sanity: a sentence anchor's field matches the field of its nearest grid point
    for a in range(3):
        i = np.argmin(np.linalg.norm(grid - anchor_coords[a], axis=1))
        c = np.nanmean(cos_rows(fields[a], field(delta_s[i])))
        print(f"sanity: field(sentence {words[a]}) vs field(nearest grid point): mean cos {c:.3f}")
    for f, a in zip(fields, anchors):  # arrow is 0 at a grid anchor
        if a['kind'] in ('zone', 'uniform'):
            i = np.argmin(np.linalg.norm(grid - a['coord'], axis=1))
            assert np.linalg.norm(f[i]) < 1e-8 * np.linalg.norm(f, axis=1).max()

    # Metrics
    null_targets = grid[rng.choice(len(grid), size=N_TARGETS_NULL, replace=False)]
    rows = []
    for f, a in zip(fields, anchors):
        null = np.array([attraction(f, grid, t, min_dist) for t in null_targets])
        null_loc = np.array([attraction(f, grid, t, min_dist, LOCAL_RADIUS) for t in null_targets])
        rows.append(dict(
            own_local=None if a['coord'] is None else attraction(f, grid, a['coord'], min_dist, LOCAL_RADIUS),
            to_sentence_local={w: attraction(f, grid, anchor_coords[s], min_dist, LOCAL_RADIUS)
                               for s, w in enumerate(words)},
            null_local_p05=float(np.percentile(null_loc, 5)), null_local_p95=float(np.percentile(null_loc, 95)),
            null_local_max=float(null_loc.max()), best_local_target=null_targets[int(np.argmax(null_loc))].tolist(),
            kind=a['kind'], name=a['name'], coord=None if a['coord'] is None else a['coord'].tolist(),
            own=None if a['coord'] is None else attraction(f, grid, a['coord'], min_dist),
            to_sentence={w: attraction(f, grid, anchor_coords[s], min_dist) for s, w in enumerate(words)},
            null_p05=float(np.percentile(null, 5)), null_p95=float(np.percentile(null, 95)),
            null_max=float(null.max()), best_target=null_targets[int(np.argmax(null))].tolist(),
            median_norm=float(np.median(np.linalg.norm(f, axis=1)))))
    norms = np.stack([np.linalg.norm(f, axis=1) for f in fields])
    n_a = len(fields)
    agree = np.array([[np.nanmean(cos_rows(fields[i], fields[j])) for j in range(n_a)] for i in range(n_a)])
    offset = np.array([[np.linalg.norm(np.einsum('nik,k->ni', proj, anchors[i]['ref'] - anchors[j]['ref']),
                                       axis=1).mean() for j in range(n_a)] for i in range(n_a)])
    # Size of the identity term -(h - a) next to f(h) - f(a), both in S (sentence anchor 0)
    dh = data['points_s'].numpy() - data['anchor_points_s'][0].numpy()
    df = delta_s - data['anchor_delta_s'][0].numpy() + dh
    full = (data['delta'] - data['anchor_delta'][0]).double().norm(dim=1).numpy()
    metrics = dict(
        zone_tokens=[ts[t] for t in zone_tokens], anchor_tokens=[ts[t] for t in anchor_tokens],
        fields=rows, agreement_mean_cos=agree.tolist(), offset_mean_norm=offset.tolist(),
        median_arrow_norm=float(np.median(norms)),
        identity_to_f_ratio_median=float(np.median(np.linalg.norm(dh, axis=1) / np.linalg.norm(df, axis=1))),
        in_subspace_fraction_median=float(np.median(np.linalg.norm(delta_s - data['anchor_delta_s'][0].numpy(),
                                                                   axis=1) / full)))
    with open(f"{stem}_metrics.json", 'w') as fh:
        json.dump(metrics, fh, indent=1)
    print(f"saved {stem}_metrics.json")
    for r in rows:
        own = 'n/a ' if r['own'] is None else f"{r['own']:+.2f}"
        sent = ' '.join(f"{w}:{s:+.2f}" for w, s in r['to_sentence'].items())
        print(f"{r['kind']:8s} {r['name']:14s} own {own}  {sent}  null[5,95]=[{r['null_p05']:+.2f},"
              f"{r['null_p95']:+.2f}] max {r['null_max']:+.2f}")
        own = 'n/a ' if r['own_local'] is None else f"{r['own_local']:+.2f}"
        sent = ' '.join(f"{w}:{s:+.2f}" for w, s in r['to_sentence_local'].items())
        print(f"{'  local':8s} {'':14s} own {own}  {sent}  null[5,95]=[{r['null_local_p05']:+.2f},"
              f"{r['null_local_p95']:+.2f}] max {r['null_local_max']:+.2f}")
    kinds = np.array([a['kind'] for a in anchors])
    off = ~np.eye(n_a, dtype=bool)
    print(f"agreement (mean cos between fields), all pairs: {agree[off].mean():.2f}; "
          f"offset/median arrow: {offset[off].mean() / np.median(norms):.2f}; "
          f"|h-a|/|f(h)-f(a)| in S: {metrics['identity_to_f_ratio_median']:.3f}; "
          f"in-S fraction of Δ(h)-Δ(a): {metrics['in_subspace_fraction_median']:.2f}")

    # Figure 1: fields on the zone map
    classes = np.full(labels.shape, 3)
    for z, tok in enumerate(zone_tokens):
        classes[labels == tok] = z
    classes = classes.reshape(res, res)
    zone_colors = [CATEGORICAL[0], CATEGORICAL[1], CATEGORICAL[2], GREY]
    cmap = ListedColormap(zone_colors)
    log_range = (float(np.log10(norms[norms > 0]).min()), float(np.log10(norms.max())))
    layout = [[a for a in range(n_a) if anchors[a]['row'] == r] for r in range(4)]
    # row r: sentence anchor (or the mean field) first, then the random anchors
    layout = [sorted(row, key=lambda a: anchors[a]['kind'] not in ('sentence', 'mean')) for row in layout]
    ncol = max(len(row) for row in layout)
    fig, axes = plt.subplots(4, ncol, figsize=(2.6 * ncol, 2.6 * 4), sharex=True, sharey=True,
                             layout='constrained')
    for r, row in enumerate(layout):
        for c in range(ncol):
            ax = axes[r, c]
            if c >= len(row):
                ax.axis('off')
                continue
            a = anchors[row[c]]
            heatmap(ax, classes, u, v, cmap=cmap, vmin=-0.5, vmax=3.5, alpha=0.35)
            draw_boundaries(ax, u, v, classes)
            draw_arrows(ax, u, v, fields[row[c]].reshape(res, res, 2), n_per_axis=14, log_range=log_range)
            ax.scatter(anchor_coords[:, 0], anchor_coords[:, 1], s=22, c=TEXT, edgecolors='white', lw=0.8, zorder=5)
            for (cu, cv), w in zip(anchor_coords, words):
                ax.annotate(w, (cu, cv), xytext=(3, 3), textcoords='offset points', fontsize=7, color=TEXT)
            if a['coord'] is not None:
                ax.scatter(*a['coord'], s=120, marker='*', c=CATEGORICAL[3], edgecolors=TEXT, lw=0.6, zorder=7)
            own = '' if rows[row[c]]['own'] is None else f" · attr {rows[row[c]]['own']:+.2f}"
            label = f"anchor: {a['name']}" if a['kind'] == 'sentence' else a['name']
            ax.set_title(f"{label}{own}", fontsize=8)
            ax.set_aspect('equal')
            ax.grid(False)
    for ax in axes[-1]:
        ax.set_xlabel('e₁ (rad)')
    for ax in axes[:, 0]:
        ax.set_ylabel('e₂ (rad)')
    handles = [Patch(color=zone_colors[z], alpha=0.5, label=f"argmax {ts[t]!r}") for z, t in enumerate(zone_tokens)]
    handles += [Patch(color=GREY, alpha=0.5, label='other'),
                Line2D([], [], marker='*', ls='none', ms=10, mfc=CATEGORICAL[3], mec=TEXT, label='anchor a'),
                Line2D([], [], marker=r'$\rightarrow$', ls='none', ms=10, color=TEXT,
                       label=f"P_h[Δ(h) − Δ(a)], length ∝ log₁₀ norm ({log_range[0]:.1f}…{log_range[1]:.1f})")]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, fontsize=8)
    fig.suptitle(f"{cfg['model']} · layer {cfg['layer']} → last · “{cfg['prefix']} ___” · {cfg['surface']}  "
                 f"(rows 1–3: argmax zones; row 4: uniform anchors, first panel anchor-free)")
    save(fig, f"{stem}_fields.png")

    # Figure 2: attraction scores, global and local
    fig, axes = plt.subplots(2, 1, figsize=(max(6, 0.45 * n_a + 2), 6.2), sharex=True, layout='constrained')
    x = np.arange(n_a)
    for ax, sfx, what in ((axes[0], '', 'all grid points'), (axes[1], '_local', f'within {LOCAL_RADIUS} rad')):
        lo = 'null_local_p05' if sfx else 'null_p05'
        hi = 'null_local_p95' if sfx else 'null_p95'
        ax.vlines(x, [r[lo] for r in rows], [r[hi] for r in rows], color=GREY, lw=6, label='random targets (5–95%)')
        for s, w in enumerate(words):
            ax.scatter(x + (s - 1) * 0.12, [r['to_sentence' + sfx][w] for r in rows], s=14, color=CATEGORICAL[s],
                       label=f"toward '{w}' activation", zorder=4)
        ax.scatter(x, [np.nan if r['own' + sfx] is None else r['own' + sfx] for r in rows], s=60, marker='*',
                   color=CATEGORICAL[3], edgecolors=TEXT, lw=0.5, label='toward own anchor a', zorder=5)
        ax.axhline(0, color='#888888', lw=0.6)
        ax.set_ylabel(f'attraction score\n({what})')
        ax.set_ylim(-1, 1)
    axes[1].set_xticks(x, [f"{r['name']}" if r['kind'] in ('sentence', 'mean') else f"{r['name']} #{i}"
                           for i, r in enumerate(rows)], rotation=60, ha='right', fontsize=7)
    axes[0].legend(loc='upper left', bbox_to_anchor=(1.01, 1))
    axes[0].set_title('Mean cos(arrow(h), target − h): does each field converge on its own anchor?')
    save(fig, f"{stem}_scores.png")


if __name__ == '__main__':
    main()
