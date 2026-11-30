#!/usr/bin/env python3
"""
Plots for layers_compute.py (no model needed):
    *_stack3d.png   layer planes stacked vertically (semi-transparent) with each point's trajectory, colored by its
                    start-layer argmax zone; left: anchor planes, right: control planes (3 random points)
    *_planes.png    the same data as 2D small multiples (rows: anchor / control planes, columns: shown layers)
    *_spread.png    per layer: ambient within-zone spread / anchor triangle size, within-zone / total spread, and
                    the fraction of the cloud's variance inside each plane
Run: python experiments/plateau_plane/layers_plot.py outputs/plateau_plane/gpt2/<file>_layers_res50.pt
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
from common.plotting import CATEGORICAL, GREY, TEXT, save  # noqa: E402

ZONE_COLORS = [CATEGORICAL[0], CATEGORICAL[1], CATEGORICAL[2]]  # same zone colors as arrows_plot.py
CLIP_PCT = (1, 99)  # plane extent: percentiles of the shown points' coordinates


def extent(coords, refs):
    lo = np.minimum(np.percentile(coords, CLIP_PCT[0], axis=0), refs.min(0))
    hi = np.maximum(np.percentile(coords, CLIP_PCT[1], axis=0), refs.max(0))
    pad = 0.08 * (hi - lo)
    return lo - pad, hi + pad


def draw_stack(ax, data, key, ref_key, lines, title):
    layers, show = data['layers'], data['show']
    coords, refs = data[key].numpy(), data[ref_key].numpy()
    zone = data['zone'].numpy()
    steps = [layers.index(l) for l in show]
    # common extent over shown layers so the planes line up
    los, his = zip(*(extent(coords[s], refs[s]) for s in steps))
    lo, hi = np.min(los, axis=0), np.max(his, axis=0)
    gap = 1.0
    for s, l in zip(steps, show):
        z = layers.index(l) * gap
        xx, yy = np.meshgrid([lo[0], hi[0]], [lo[1], hi[1]])
        ax.plot_surface(xx, yy, np.full_like(xx, z), color='#9a9a9a', alpha=0.10, shade=False, edgecolor='none')
        ax.plot([lo[0], hi[0], hi[0], lo[0], lo[0]], [lo[1], lo[1], hi[1], hi[1], lo[1]], z, color='#9a9a9a', lw=0.5)
        ax.text(hi[0], lo[1], z, f' layer {l}', fontsize=7, color=TEXT)
    zs = np.arange(len(layers)) * gap
    for z_id, idx in lines.items():
        for i in idx:
            c = np.clip(coords[:, i], lo, hi)  # keep outliers on the frame instead of off the axes
            ax.plot(c[:, 0], c[:, 1], zs, color=ZONE_COLORS[z_id], lw=0.35, alpha=0.35)
    for s, l in zip(steps, show):
        inside = zone >= 0
        c = np.clip(coords[s][inside], lo, hi)
        ax.scatter(c[:, 0], c[:, 1], layers.index(l) * gap, s=1.2, c=[ZONE_COLORS[k] for k in zone[inside]],
                   alpha=0.5, depthshade=False, linewidths=0)
    for a in range(3):  # reference trajectories
        ax.plot(refs[:, a, 0], refs[:, a, 1], zs, color=TEXT, lw=1.4)
        ax.scatter(refs[steps, a, 0], refs[steps, a, 1], zs[steps], s=14, c=TEXT, depthshade=False)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(zs[0], zs[-1])
    ax.set_zticks([]); ax.set_xticks([]); ax.set_yticks([])
    ax.xaxis.pane.set_visible(False); ax.yaxis.pane.set_visible(False); ax.zaxis.pane.set_visible(False)
    ax.grid(False)
    ax.view_init(elev=18, azim=-60)
    ax.set_box_aspect((1, 1, 1.6))
    ax.set_title(title, fontsize=9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('result', help='*_layers_res*.pt file written by layers_compute.py')
    args = parser.parse_args()
    data = torch.load(args.result, weights_only=False)
    stem = os.path.splitext(args.result)[0]
    cfg, lcfg = data['config'], data['config']['layers']
    rng = np.random.default_rng(lcfg['seed'])
    layers, show = data['layers'], data['show']
    zone = data['zone'].numpy()
    ts, words = data['token_strings'], cfg['words']
    zone_names = [repr(ts[t]) for t in data['zone_tokens']]
    head = f"{cfg['model']} · “{cfg['prefix']} ___” · start layer {cfg['layer']} ({cfg['surface']})"
    lines = {z: rng.choice(np.flatnonzero(zone == z), size=min(lcfg['lines_per_zone'], int((zone == z).sum())),
                           replace=False) for z in range(3)}
    zone_handles = [Line2D([], [], color=ZONE_COLORS[z], lw=1.5, label=f"start argmax {zone_names[z]}")
                    for z in range(3)]
    ref_handle = [Line2D([], [], color=TEXT, lw=1.4, marker='o', ms=3, label='reference points (plane through them)')]

    # 3D stack
    fig = plt.figure(figsize=(11, 7.5))
    ax0 = fig.add_subplot(1, 2, 1, projection='3d')
    ax1 = fig.add_subplot(1, 2, 2, projection='3d')
    draw_stack(ax0, data, 'coords', 'ref_coords', lines,
               f"planes through the anchors ({', '.join(words)}) at each layer")
    draw_stack(ax1, data, 'coords_ctrl', 'ref_coords_ctrl', lines,
               'control: planes through 3 random points (one per zone)')
    fig.legend(handles=zone_handles + ref_handle, loc='lower center', ncol=4)
    fig.suptitle(f"{head} · {lcfg['lines_per_zone']} random trajectories per zone · coords / triangle size", y=0.95)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.07, top=0.92, wspace=0.0)
    save(fig, f"{stem}_stack3d.png")

    # 2D small multiples
    steps = [layers.index(l) for l in show]
    fig, axes = plt.subplots(2, len(show), figsize=(2.5 * len(show), 5.4), layout='constrained')
    for row, (key, rkey, name) in enumerate((('coords', 'ref_coords', 'anchor planes'),
                                              ('coords_ctrl', 'ref_coords_ctrl', 'control planes'))):
        for col, (s, l) in enumerate(zip(steps, show)):
            ax = axes[row, col]
            c, r = data[key][s].numpy(), data[rkey][s].numpy()
            other = zone < 0
            ax.scatter(c[other, 0], c[other, 1], s=1.5, c=GREY, linewidths=0, alpha=0.6)
            for z in range(3):
                ax.scatter(c[zone == z, 0], c[zone == z, 1], s=1.5, c=ZONE_COLORS[z], linewidths=0, alpha=0.7)
            ax.scatter(r[:, 0], r[:, 1], s=28, c=TEXT, edgecolors='white', lw=0.8, zorder=5)
            if row == 0:
                for (u, v), w in zip(r, words):
                    ax.annotate(w, (u, v), xytext=(3, 3), textcoords='offset points', fontsize=7, color=TEXT)
            lo, hi = extent(c, r)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
            ax.set_aspect('equal'); ax.grid(False)
            ax.tick_params(labelsize=7)
            ax.set_title(f"layer {l}" + (f" · {name}" if col == 0 else ''), fontsize=8)
    fig.legend(handles=[Line2D([], [], marker='o', ls='none', color=ZONE_COLORS[z], label=f"start argmax {zone_names[z]}")
                        for z in range(3)] + [Line2D([], [], marker='o', ls='none', color=GREY, label='other')],
               loc='outside lower center', ncol=4)
    fig.suptitle(f"{head} · plane coords / reference triangle size")
    save(fig, f"{stem}_planes.png")

    # In-plane shape of each zone: RMS spread along its two principal axes (point -> both small; line -> one small)
    print('in-plane zone spread along principal axes (major, minor), coords / triangle size')
    for key in ('coords', 'coords_ctrl'):
        print(f"  {key}")
        for s, l in enumerate(layers):
            parts = []
            for z in range(3):
                c = data[key][s].numpy()[zone == z]
                ev = np.sqrt(np.clip(np.linalg.eigvalsh(np.cov(c.T)), 0, None))[::-1]
                parts.append(f"{zone_names[z]} ({ev[0]:.3f}, {ev[1]:.3f})")
            print(f"    layer {l:2d}: " + '  '.join(parts))

    # Spread metrics
    zs, tot, tri = data['zone_spread'].numpy(), data['total_spread'].numpy(), data['triangle'].numpy()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout='constrained')
    for z in range(3):
        axes[0].plot(layers, zs[:, z] / tri, color=ZONE_COLORS[z], label=zone_names[z])
        axes[1].plot(layers, zs[:, z] / tot, color=ZONE_COLORS[z], label=zone_names[z])
    axes[0].set_ylabel('zone spread / anchor triangle')
    axes[1].set_ylabel('zone spread / total spread')
    axes[2].plot(layers, data['in_plane'].numpy(), color=TEXT, label='anchor planes')
    axes[2].plot(layers, data['in_plane_ctrl'].numpy(), color=GREY, lw=1.2, label='control planes')
    axes[2].set_ylabel('variance fraction in plane')
    for ax in axes:
        ax.set_xlabel('layer')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    axes[2].set_ylim(0, 1)
    axes[0].legend(title='start argmax zone')
    axes[2].legend()
    fig.suptitle(f"{head} · ambient RMS spreads (no projection) and in-plane variance")
    save(fig, f"{stem}_spread.png")


if __name__ == '__main__':
    main()
