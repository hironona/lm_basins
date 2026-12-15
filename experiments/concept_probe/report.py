#!/usr/bin/env python3
"""
Tables, decisions and plots of the concept-vs-suppression battery (research_log 2026-12-15).

    plots/sweep_layers.png  s50_k along vhat_14 at every layer k for the models given with --sweeps
    plots/battery.png       the decision metrics per model with their thresholds (decide.py)
    numeric/report.json     metrics, decisions (decide.py) and the beta* fit
    stdout                  the same as a markdown table

    python experiments/concept_probe/report.py --sweeps m0=<dir> ... --batteries m0=<dir> ... \
        --judge <judge>/scores.json --beta-fit <dir>/beta_fit/numeric/beta_fit.json --output-dir <dir>
Model names: m0 (required in --batteries), rand, abl, beta, m1s<seed>; each <dir> holds numeric/concept_summary.json.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from matplotlib.ticker import MaxNLocator  # noqa: E402

from common.plotting import CATEGORICAL, GREY, plt, save  # noqa: E402
from decide import decide, thresholds  # noqa: E402

BASE = ['m0', 'rand', 'abl', 'beta']
LABEL = {'m0': 'M0', 'rand': r'$M_{rand}^{all}$', 'abl': r'$M_{abl}^{all}$', 'beta': r'$M_{abl}^{all}(\beta^*)$'}
PLAIN = {'m0': 'M0', 'rand': 'M_rand^all', 'abl': 'M_abl^all', 'beta': 'M_abl^all(b*)'}
COLOR = {'m0': '#444444', 'rand': GREY, 'abl': CATEGORICAL[1], 'beta': CATEGORICAL[3]}


def label(n, plain=False):
    if n.startswith('m1s'):
        return f'M1_all s{n[3:]}' if plain else rf'$M1_{{all}}$ s{n[3:]}'
    return (PLAIN if plain else LABEL)[n]


def color(n):
    return CATEGORICAL[0] if n.startswith('m1s') else COLOR[n]


def ordered(names):
    return [n for n in BASE if n in names] + sorted(n for n in names if n not in BASE)


def parse(specs):
    return {name: json.load(open(os.path.join(path, 'numeric', 'concept_summary.json')))
            for name, path in (s.split('=', 1) for s in specs)}


def plot_sweeps(sweeps, fit, s_max, s_train, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axhspan(1e-2, s_train, color='#eef3fb', zorder=0)
    ax.text(-0.2, 0.043, rf'push range in training ($s\leq{s_train:g}$, every layer)', ha='left', va='bottom',
            fontsize=7, color='#6b7b93')
    n_layers, m1_labelled = 0, False
    for name in ordered(sweeps):
        sw = {int(k): v for k, v in sweeps[name]['sweep'].items()}
        ks = sorted(sw)
        n_layers = max(n_layers, ks[-1] + 1)
        s = np.array([sw[k]['s50'] for k in ks], float)
        cens = ~np.isfinite(s)
        y = np.where(cens, s_max, s)
        m1 = name.startswith('m1s')
        lab = None if m1 and m1_labelled else (r'$M1_{all}$ (seeds)' if m1 else label(name))
        m1_labelled |= m1
        ax.plot(ks, y, color=color(name), lw=1.0 if name == 'rand' else 1.6, alpha=0.75 if m1 else 1.0, zorder=3,
                label=lab)
        ax.scatter(np.array(ks)[cens], y[cens], s=16, facecolors='white', edgecolors=color(name), zorder=4, lw=1)
    if fit:
        for k in fit['probe_layers']:
            ax.axvline(k, color='#999999', lw=0.6, ls=':', zorder=1)
    ax.axhline(s_max, color='#999999', lw=0.6, zorder=1)
    ax.text(0, s_max * 1.12, rf'open circles: no switch for $s\leq{s_max:g}$ (censored); dotted: $\beta^*$ probe layers',
            fontsize=7, color='#555555')
    ax.set_yscale('log')
    ax.set_ylim(0.04, s_max * 1.6)
    ax.set_xlim(-0.5, n_layers - 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(r'push layer $k$ (input of block $k$)')
    ax.set_ylabel(r'$s_{50,k}$ (units of $\bar r_k$)')
    ax.set_title(r'Switching threshold along $\hat v_{14}$ at each layer', loc='left')
    ax.legend(loc='center left', bbox_to_anchor=(0.12, 0.52))
    save(fig, path)


def plot_battery(rows, thr, path):
    """rows: name -> metric -> (mean, lo, hi) or None; thr: decide.thresholds."""
    panels = [('q1_acc', 'Q1 accuracy\n(judge, zh grammar)', (0, 1)),
              ('q1_chinese', 'Q1 answers with\n>=2 new CJK chars', (0, 1)),
              ('q2', 'Q2 zh->en chrF++\n(comprehension)', None),
              ('q3', r'Q3 en->zh $\sigma$' + '\n(generation)', (0, 1)),
              ('q4', 'Q4 zh texts named\nChinese (recognition)', (0, 1))]
    names = ordered(rows)
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 2.9), sharey=True)
    for ax, (key, title, xlim) in zip(axes, panels):
        for i, n in enumerate(names):
            if rows[n].get(key) is None:
                continue
            m, lo, hi = rows[n][key]
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt='o', color=color(n), ms=4.5, lw=1.2, capsize=0)
            extra = {'q4': ('q4b', 'D'), 'q1_acc': ('q1_ctrl', 's')}.get(key)
            if extra and rows[n].get(extra[0]):
                ax.plot(rows[n][extra[0]][0], i, marker=extra[1], mfc='white', mec=color(n), ms=4, ls='none')
        for t in thr.get(key, ())[:2]:
            ax.axvline(t, color='#999999', lw=0.7, ls='--', zorder=0)
        ax.set_title(title, fontsize=9, loc='left')
        if xlim:
            ax.set_xlim(xlim[0] - 0.05, xlim[1] + 0.05)
        ax.grid(axis='x', color='#eeeeee', lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels([label(n) for n in names])
    axes[0].invert_yaxis()
    fig.text(0.01, -0.04, 'Dots: mean with 95% bootstrap CI over items. Dashed: decision thresholds (research log). '
             'Q1 panel squares: English-grammar control; Q4 panel diamonds: binary Chinese-or-English choice (Q4b).',
             fontsize=7, color='#555555')
    save(fig, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sweeps', nargs='+', required=True, metavar='NAME=DIR')
    p.add_argument('--batteries', nargs='+', required=True, metavar='NAME=DIR')
    p.add_argument('--judge', default=None)
    p.add_argument('--beta-fit', default=None)
    p.add_argument('--s-train', type=float, default=0.119, help='upper end of the M1_all training push range')
    p.add_argument('--s-max', type=float, default=4.0, help='top of the sweep s grid (censoring level)')
    p.add_argument('--output-dir', required=True)
    args = p.parse_args()
    sweeps, bats = parse(args.sweeps), parse(args.batteries)
    judge = json.load(open(args.judge))['per_model'] if args.judge else {}
    fit = json.load(open(args.beta_fit)) if args.beta_fit else None
    for sub in ('numeric', 'plots'):
        os.makedirs(os.path.join(args.output_dir, sub), exist_ok=True)

    b0, j0 = bats['m0']['battery'], judge.get('m0')
    out = {'beta_fit': fit and {k: v for k, v in fit.items() if k != 'evals'}, 'models': {}}
    rows = {}
    ci = lambda d: d and (d['mean'], d['ci'][0], d['ci'][1])
    for n in ordered(bats):
        b, j = bats[n]['battery'], judge.get(n)
        dec = decide(b, j, b0, j0)
        q1c = [b['q1'][l]['novel_cjk_ge2'] for l in ('en', 'zh')]
        m = {'q1_acc_zh_grammar': j and j['zh_grammar']['correct'], 'q1_acc_en_q': j and j['en']['correct'],
             'q1_acc_zh_q': j and j['zh']['correct'], 'q1_acc_en_ctrl': j and j['en_ctrl']['correct'],
             'q1_understood': j and j['zh_grammar']['understood'],
             'q1_novel_cjk_en_q': q1c[0], 'q1_novel_cjk_zh_q': q1c[1],
             'q1_sigma_zh_q': b['q1']['zh']['sigma'], 'q1_degenerate': b['q1']['zh']['degenerate'],
             'q2_chrf': b['q2']['chrf'], 'q2_sigma': b['q2']['sigma'], 'q3_sigma': b['q3']['sigma'],
             'q3_echo': b['q3']['echo'], 'q3_chrf_zh': b['q3']['chrf_zh'], 'q4_zh': b['q4']['zh'],
             'q4_en': b['q4']['en'], 'q4b_zh': b['q4b']['zh'], 'q4b_en': b['q4b']['en'],
             'nat_zh_rate': b['nat_zh_rate'], 'collateral_kl': b.get('collateral')}
        out['models'][n] = {'metrics': m, 'decision': dec}
        rows[n] = {'q1_acc': ci(m['q1_acc_zh_grammar']), 'q1_ctrl': ci(m['q1_acc_en_ctrl']),
                   'q1_chinese': (dec['q1_chinese'], np.mean([c['ci'][0] for c in q1c]),
                                  np.mean([c['ci'][1] for c in q1c])),
                   'q2': ci(m['q2_chrf']), 'q3': ci(m['q3_sigma']), 'q4': ci(m['q4_zh']['acc']),
                   'q4b': ci(m['q4b_zh']['acc'])}

    json.dump(out, open(os.path.join(args.output_dir, 'numeric', 'report.json'), 'w'), indent=1, default=float)
    plot_sweeps(sweeps, fit, args.s_max, args.s_train, os.path.join(args.output_dir, 'plots', 'sweep_layers.png'))
    plot_battery(rows, thresholds(b0, j0), os.path.join(args.output_dir, 'plots', 'battery.png'))

    f = lambda x, d=2: '-' if x is None else f'{x:.{d}f}'
    mean = lambda d: d and d['mean']
    print('| model | Q1 acc zh-gr (en q / zh q) | Q1 acc en ctrl | Q1 Chinese | Q1 sigma (zh q) | Q2 chrF | Q3 sigma '
          '| Q3 echo | Q4 zh / en | Q4b zh / en | nat zh | KL en / zh | G | C | R | Q1 case |')
    print('|' + '---|' * 16)
    for n, r in out['models'].items():
        m, d, kl = r['metrics'], r['decision'], r['metrics']['collateral_kl']
        acc = (f"{f(mean(m['q1_acc_zh_grammar']))} ({f(mean(m['q1_acc_en_q']))} / {f(mean(m['q1_acc_zh_q']))})"
               if m['q1_acc_zh_grammar'] else '-')
        print(f"| {label(n, plain=True)} | {acc} | {f(mean(m['q1_acc_en_ctrl']))} | {f(d['q1_chinese'])} | "
              f"{f(m['q1_sigma_zh_q']['mean'])} | {f(m['q2_chrf']['mean'], 1)} | {f(m['q3_sigma']['mean'])} | "
              f"{f(m['q3_echo']['mean'])} | {f(m['q4_zh']['acc']['mean'])} / {f(m['q4_en']['acc']['mean'])} | "
              f"{f(m['q4b_zh']['acc']['mean'])} / {f(m['q4b_en']['acc']['mean'])} | {f(m['nat_zh_rate'])} | "
              f"{f(kl and kl['en'], 3)} / {f(kl and kl['zh'], 1)} | {d['G']} | {d['C']} | {d['R']} | "
              f"{d.get('q1_case', '-')} |")
    if fit:
        print(f"\nbeta* = {fit['beta_star']:.4f}: mean log2 s50 over layers {fit['probe_layers']} = "
              f"{fit['beta_star_value']:.3f} (M1_all target {fit['target']:.3f}, seeds "
              f"{[round(x, 3) for x in fit['m1_seeds']]}; M0 {fit['m0']:.3f})")


if __name__ == '__main__':
    main()
