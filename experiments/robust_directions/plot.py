#!/usr/bin/env python3
"""
Figures and table from the compute.py results of one model (no model needed):
    radius.png     robust radius t_c per direction kind: the first ||r|| with KL(f(.|x) || f(.|x + r)) >= tau
    flip.png       the first ||r|| at which the argmax token changes
    linearity.png  t_lin / t_c: radius predicted by the slope at x over the actual one. 1 = linear (case 2 of the note),
                   >> 1 = flat at x, then a boundary the slope does not see (case 1), < 1 = saturation
    rays.png       KL and change of log f(y|.) along selected directions; dashed: the linear null
    optimum.png    r*(c) and flip_min: cosine with grad S(x), cosine with e_y, share of the skip connection, variance of
                   real x along them (contexts with y != argmax; r*(c) is dropped where f(y|x + r*) > 0.99 in most contexts,
                   because many directions then tie for the maximum)
    summary.csv    all medians per layer, y group and direction kind
Medians are over contexts (after a median over the draws of a context), with bootstrap 95% intervals. Radii are in
units of E||Att||. A ray that never reaches tau counts as an infinite radius, so medians stay valid under censoring.
Run: python experiments/robust_directions/plot.py outputs/robust_directions/gpt2/additive_logp [--tau 0.1]
"""

import argparse
import csv
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from common.plotting import CATEGORICAL, GREY, TEXT, save  # noqa: E402
from rays import GROUPS, crossing, unit  # noqa: E402

GROUP_COLOR = dict(zip(GROUPS, ['#8a8983', CATEGORICAL[0], CATEGORICAL[2], CATEGORICAL[1]]))
RAYS = {'random': '#8a8983', 'act_diff': CATEGORICAL[0], 'attn_own': CATEGORICAL[2], 'grad_up': CATEGORICAL[3],
        'flip_min': CATEGORICAL[1]}
SATURATED = 0.99  # f(y|x + r*) above this: the maximum on the sphere is not unique
Y_GROUPS = {'y ≠ argmax': False, 'y = argmax': True}
N_BOOT = 1000


def median(a, axis=None):
    """Median that treats inf as a (largest) value: the lower middle of an even count, so inf and finite never mix."""
    return np.quantile(a, 0.5, axis=axis, method='lower')


def per_context(values, kinds, kind):
    """[N, D] -> [N]: median over the context's directions of this kind, ignoring undefined rays."""
    v = values[:, [k == kind for k in kinds]]
    return np.array([median(row[~np.isnan(row)]) if (~np.isnan(row)).any() else np.nan for row in v])


def interval(v, seed=0):
    """Median and bootstrap 95% interval over contexts."""
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    boot = median(v[np.random.default_rng(seed).integers(len(v), size=(N_BOOT, len(v)))], axis=1)
    return median(v), np.quantile(boot, 0.025, method='lower'), np.quantile(boot, 0.975, method='higher')


def ray_metrics(d, tau):
    """Per-ray numbers [N, D] from one layer's curves."""
    t, unit_r = d['t'], d['attn_norm']
    t_c, t_lin = crossing(t, d['kl'], tau), crossing(d['t_lin'], d['kl_lin'], tau)
    at_one = int((t - unit_r).abs().argmin())  # step closest to ||r|| = E||Att||
    dt = torch.diff(t, prepend=t.new_zeros(1))
    after = t[None, None] > t_c[..., None]
    out = {
        'radius': t_c / unit_r,  # inf if tau is never reached
        'linearity': torch.where(t_c.isinf(), torch.nan, t_lin / t_c),  # defined only for rays that cross
        'flip_radius': torch.where(d['flipped'].any(-1), t[d['flipped'].int().argmax(-1)], torch.inf) / unit_r,
        'crossed': (~t_c.isinf()).float(),
        'reentry': torch.where(t_c.isinf(), torch.nan, ((d['kl'] < tau) & after).any(-1).float()),  # back inside later
        'kl_at_1': d['kl'][..., at_one], 'dlogp_at_1': d['dlogp'][..., at_one], 'dlogit_at_1': d['dlogit'][..., at_one],
        'sharpness': d['speed'].max(-1).values / ((d['speed'] * dt).sum(-1) / t[-1]),  # peak / mean slope over the ray
        'natural_acts': d['natural_acts'], 'natural_attn': d['natural_attn'],
    }
    return {k: v.double().numpy() for k, v in out.items()}


def rows_of(d):
    """Direction kinds from top to bottom of the dot plots, with their group."""
    present = list(dict.fromkeys(d['kinds']))
    return [(k, g) for g, names in GROUPS.items() for n in names for k in present if k.split('@')[0] == n]


def dot_panels(layers, metric, xlabel, title, path, reference=None, distance=False):
    """One panel per layer; a row per direction kind; filled: y != argmax, open: y = argmax."""
    rows = rows_of(layers[0][0])
    fig, axes = plt.subplots(1, len(layers), figsize=(1.6 + 2.5 * len(layers), 0.21 * len(rows) + 1.3), sharey=True,
                             sharex=True, squeeze=False)
    stats = [[[interval(per_context(m[metric][g], d['kinds'], k)) for k, _ in rows] for g in d['groups'].values()]
             for d, m in layers]
    finite = np.array(stats)[np.isfinite(stats)]
    lo, hi = finite[finite > 0].min() / 1.3, finite.max() * 1.6
    for ax, (d, _), per_group in zip(axes[0], layers, stats):
        for (filled, offset), values in zip(((True, -0.17), (False, 0.17)), per_group):
            for i, ((_, g), (mid, low, high)) in enumerate(zip(rows, values)):
                if np.isnan(mid):
                    continue
                c, face = GROUP_COLOR[g], GROUP_COLOR[g] if filled else 'white'
                ax.plot([max(low, lo), min(high, hi)], [i + offset] * 2, color=c, lw=1.1, zorder=2)
                ax.plot(min(mid, hi), i + offset, '>' if np.isinf(mid) else 'o', ms=4.5, mfc=face, mec=c, zorder=3)
        if reference is not None:
            ax.axvline(reference, color=TEXT, lw=0.8, zorder=1)
        if distance:
            ax.axvline(d['distance'] / d['attn_norm'], color=TEXT, lw=0.8, ls=':', zorder=1)
        ax.set_xscale('log')
        ax.set_xlim(lo, hi * 1.15)
        ax.set_title(f"layer {d['layer']}", loc='left')
        ax.grid(axis='x', color='#ececec', lw=0.6)
        ax.set_axisbelow(True)
    ax = axes[0, 0]
    ax.set_yticks(range(len(rows)), [k for k, _ in rows])
    for label, (_, g) in zip(ax.get_yticklabels(), rows):
        label.set_color(GROUP_COLOR[g])
    ax.invert_yaxis()
    fig.suptitle(title, x=0.01, ha='left')
    fig.supxlabel(xlabel, fontsize=10)
    fig.tight_layout()
    save(fig, path)


def ray_panels(layers, tau, path):
    """Median KL (dashed: linear null) and change of log f(y|.) along selected rays, contexts with y != argmax."""
    fig, axes = plt.subplots(2, len(layers), figsize=(1.2 + 2.5 * len(layers), 4.6), sharex='col', sharey='row',
                             squeeze=False)
    for col, (d, _) in enumerate(layers):
        x, x_lin = d['t'] / d['attn_norm'], d['t_lin'] / d['attn_norm']
        use = list(d['groups'].values())[0]
        for name, color in RAYS.items():
            pick = torch.tensor([k == name for k in d['kinds']])
            for ax, curves in ((axes[0, col], d['kl']), (axes[1, col], d['dlogp'])):
                v = curves[use][:, pick].flatten(0, 1)
                lo, mid, hi = torch.quantile(v, torch.tensor([0.25, 0.5, 0.75]), dim=0)
                ax.plot(x, mid, color=color, lw=1.6, label=name)
                ax.fill_between(x, lo, hi, color=color, alpha=0.12, lw=0)
            axes[0, col].plot(x_lin, d['kl_lin'][use][:, pick].flatten(0, 1).median(0).values, color=color, lw=1, ls='--')
        axes[0, col].axhline(tau, color=GREY, lw=0.8)
        axes[0, col].set_xlim(0, x[-1])
        axes[0, col].set_yscale('log')
        axes[0, col].set_ylim(1e-4, 20)
        axes[1, col].axhline(0, color=GREY, lw=0.8)
        axes[0, col].set_title(f"layer {d['layer']}", loc='left')
    axes[0, 0].set_ylabel('KL from clean (nats)')
    axes[1, 0].set_ylabel('Δ log f(y | x + r)')
    axes[0, -1].legend(loc='upper left', bbox_to_anchor=(1, 1))
    fig.supxlabel('‖r‖ / E‖Att‖', fontsize=10)
    fig.tight_layout()
    save(fig, path)


def optimum_panels(layers, path):
    """r*(c) = argmax S(x + r) on ||r|| = c for every c, and flip_min, over layers; median and 95% interval."""
    kinds = [k for k in layers[0][0]['opt_kinds'] if k.startswith('opt_up')] + ['flip_min']
    colors = ['#9ec5f4', '#3987e5', '#184f95', '#0b2a55'][4 - len(kinds):-1] + [CATEGORICAL[1]]
    depth = [d['layer'] for d, _ in layers]

    def column(d, k):
        use, j = d['groups']['y ≠ argmax'], d['kinds'].index(k)
        if k == 'flip_min':  # at its own boundary
            t_at = torch.where(d['flipped'][:, j].any(-1), d['flipped'][:, j].int().argmax(-1), len(d['t']) - 1)
        else:
            t_at = (d['t'] - float(k.split('@')[1]) * d['attn_norm']).abs().argmin().expand(len(d['u']))
        rows = torch.arange(len(d['u']))
        at = {name: d[name][rows, j, t_at][use] for name in ('direct', 'dlogit', 'dlogp')}
        return d['u'][use, j], at, d['p_y'][use] * at['dlogp'].exp(), d['natural_acts'][use, j]

    def values(d, k):
        u, at, p, natural = column(d, k)
        use = d['groups']['y ≠ argmax']
        out = torch.stack([(u * d['u'][use, d['kinds'].index('grad_up')]).sum(-1), (u * unit(d['e_y'][use])).sum(-1),
                           at['direct'] / at['dlogit'], natural])
        if k != 'flip_min' and (p > SATURATED).float().mean() > 0.5:
            out[:] = torch.nan
        return out.double().numpy()

    def cos_other(d, k='flip_min'):  # cosine of the same r with the unembeddings of the other contexts' y
        c = d['u'][:, d['kinds'].index(k)] @ unit(d['e_y']).T
        ids = torch.tensor([i['y_id'] for i in d['contexts']])
        return np.quantile(c[ids[:, None] != ids[None]].numpy(), [0.025, 0.975])

    titles = ['cos(r*, ∇S(x))', 'cos(r*, e_y)', 'skip-connection share of ΔS', 'variance of real x along r*\n(1 = random)']
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 2.9))
    for k, color in zip(kinds, colors):
        stats = np.array([[interval(v) for v in values(d, k)] for d, _ in layers])  # [layers, panels, 3]
        for ax, (mid, lo, hi) in zip(axes, stats.transpose(1, 2, 0)):
            ax.plot(depth, mid, 'o-', color=color, lw=1.6, ms=4,
                    label='nearest flip to y' if k == 'flip_min' else f"c = {k.split('@')[1]} E‖Att‖")
            ax.fill_between(depth, lo, hi, color=color, alpha=0.15, lw=0)
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc='left')
        ax.set_xlabel('start layer')
        ax.set_xticks(depth)
    axes[1].fill_between(depth, *np.array([cos_other(d) for d, _ in layers]).T, color=GREY, alpha=0.5, lw=0,
                         label='with other tokens (95%)')
    axes[3].set_yscale('log')
    axes[3].axhline(1, color=GREY, lw=0.8)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[3].legend(handles, labels, loc='upper left', bbox_to_anchor=(1, 1))
    fig.tight_layout()
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results', help='folder with the layerXX.pt files of compute.py')
    parser.add_argument('--tau', type=float, default=0.1, help='KL threshold of the robust radius, nats')
    args = parser.parse_args()
    files = sorted(glob.glob(os.path.join(args.results, 'layer*.pt')))
    assert files, f'no layer*.pt in {args.results}'

    layers, table = [], []
    for path in files:
        d = torch.load(path, weights_only=True)
        top1 = np.array([c['top1'] for c in d['contexts']])
        d['groups'] = {name: np.flatnonzero(top1 == flag) for name, flag in Y_GROUPS.items()}
        m = ray_metrics(d, args.tau)
        layers.append((d, m))
        for group, use in d['groups'].items():
            for kind, g in rows_of(d):
                row = {'layer': d['layer'], 'y_group': group, 'kind': kind, 'direction_group': g, 'n': len(use)}
                for name, values in m.items():
                    v = per_context(values[use], d['kinds'], kind)
                    if name in ('crossed', 'reentry'):  # rates: mean over all rays
                        row[name] = np.nanmean(values[use][:, [k == kind for k in d['kinds']]]) if (~np.isnan(v)).any() else np.nan
                    else:
                        row[name] = interval(v)[0]
                row['radius_lo'], row['radius_hi'] = interval(per_context(m['radius'][use], d['kinds'], kind))[1:]
                table.append(row)
        print(f"layer {d['layer']}: E||Att|| = {d['attn_norm']:.1f}, median ||x|| = {d['x_norm']:.1f}, distance between "
              f"two real x = {d['distance']:.1f}. r*(c): cos(r*, gradient there) / cos between the two starts (medians)")
        for k, c, g in zip(d['opt_kinds'], d['ascent_stationarity'].median(0).values, d['ascent_cos_starts'].median(0).values):
            print(f'    {k:<13}{c:5.2f} / {g:.2f}' + ('   <- no unique optimum' if min(c, g) < 0.8 else ''))

    out = os.path.join(args.results, 'summary.csv')
    with open(out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows({k: f'{v:.4g}' if isinstance(v, float) else v for k, v in r.items()} for r in table)
    print(f'saved {out}')
    model = layers[0][0]['config']['model']
    dot_panels(layers, 'radius', '‖r‖ / E‖Att‖ at which KL reaches τ   (▸ not reached; dotted: distance between two real x)',
               f'{model} · robust radius, τ = {args.tau:g} nats   (● y ≠ argmax   ○ y = argmax)',
               os.path.join(args.results, 'radius.png'), distance=True)
    dot_panels(layers, 'flip_radius', '‖r‖ / E‖Att‖ at which the argmax changes   (▸ never; dotted: distance between two real x)',
               f'{model} · distance to a decision boundary   (● y ≠ argmax   ○ y = argmax)',
               os.path.join(args.results, 'flip.png'), distance=True)
    dot_panels(layers, 'linearity', 'radius predicted by the slope at x / actual radius   (1 = linear, ≫ 1 = plateau)',
               f'{model} · does the local slope predict the boundary?   (● y ≠ argmax   ○ y = argmax)',
               os.path.join(args.results, 'linearity.png'), reference=1)
    ray_panels(layers, args.tau, os.path.join(args.results, 'rays.png'))
    optimum_panels(layers, os.path.join(args.results, 'optimum.png'))


if __name__ == '__main__':
    main()
