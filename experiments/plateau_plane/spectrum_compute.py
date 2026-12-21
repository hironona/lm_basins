#!/usr/bin/env python3
"""
Plane-free compression of a start point's neighbourhood: how many input directions survive to the last layer?

A small d-dim sphere of radius r around a start point x0 (the last-token activation at the start layer) is mapped by
blocks start..l to an ellipsoid with semi-axes r * s_i(l) (r -> 0), where s_i(l) are the singular values of the
Jacobian J_l = dh_l / dx0 (d x d). For each start point this script computes J_l exactly for every layer l > start
(forward mode over the d basis tangents) and for LN(h_L) (ln_final output), and stores the full singular value
spectrum of each.
Start points: the three sentence activations, plus grid points drawn at random from the bottom (`low`) and top (`high`)
quantile of the sensitivity map ||dp/dx||_F written by compute.py. With --random-init the model's weights are
re-drawn (GPT-2 init: N(0, 0.02) weights, unit LayerNorm gains, zero biases) and the points are the anchors plus
random grid points (category `random`).

Run from the project root:
    python experiments/plateau_plane/spectrum_compute.py outputs/plateau_plane/<model>/<map>.pt [--random-init]
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from common.config import get_device, load_config  # noqa: E402
from common.last_token import anchor_activations, residuals_from_layer  # noqa: E402
from common.lm import load_model  # noqa: E402
from common.surfaces import surface_grid  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compute import sentence_tokens  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INIT_STD = 0.02  # GPT-2's initializer range


def randomize(model, seed):
    """Re-draw all weights: W_* ~ N(0, INIT_STD), LayerNorm gains 1, biases 0."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            leaf = name.split('.')[-1]
            if leaf.startswith('W_'):
                p.normal_(0.0, INIT_STD)
            elif leaf == 'w':
                p.fill_(1.0)
            else:
                p.zero_()


def outputs(model, z, layer, contexts):
    """Start activations z [N, d] -> [N, n_layers - layer + 1, d]: h_l for l = layer+1..n_layers, then LN(h_L)."""
    out = residuals_from_layer(model, z, layer, contexts)[1:]
    out.append(model.ln_final(out[-1][:, None])[:, 0])
    return torch.stack(out, dim=1)


def pick_points(smap, cfg, rng):
    """[(category, grid index)]: cfg n_low / n_high points drawn at random from the bottom / top `quantile` of
    log10 ||dp/dx||_F on the sensitivity map smap (plateau interior / sensitive boundary)."""
    logs = np.log10(smap['prob_jacobian_norm'].numpy())
    lo, hi = np.quantile(logs, [cfg['quantile'], 1 - cfg['quantile']])
    picks = []
    for cat, pool, n in (('low', np.flatnonzero(logs <= lo), cfg['n_low']),
                         ('high', np.flatnonzero(logs >= hi), cfg['n_high'])):
        picks += [(cat, int(i)) for i in rng.choice(pool, size=n, replace=False)]
    return picks


def jacobians(model, x0, layer, contexts, chunk):
    """Exact Jacobians of every output w.r.t. x0 [d] -> [n_out, d_out, d_in] (forward mode, d basis tangents)."""
    d = x0.shape[0]
    eye = torch.eye(d, device=x0.device, dtype=x0.dtype)
    f = lambda z: outputs(model, z, layer, contexts)  # noqa: E731
    cols = [torch.func.jvp(f, (x0[None].expand(min(chunk, d - s), d).contiguous(),), (eye[s:s + chunk],))[1]
            for s in range(0, d, chunk)]
    return torch.cat(cols).permute(1, 2, 0)  # [n_out, d_out, d_in]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('map', help='.pt file written by compute.py (sensitivity map)')
    parser.add_argument('--random-init', action='store_true', help='re-draw the weights (control)')
    parser.add_argument('--config', default=os.path.join(HERE, 'config.yaml'), help='source of the spectrum block')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='spectrum.* overrides')
    args = parser.parse_args()
    smap = torch.load(args.map, weights_only=True)
    config = smap['config']
    config['spectrum'] = load_config(args.config, args.set)['spectrum']
    cfg, layer = config['spectrum'], config['layer']
    rng = np.random.default_rng(cfg['seed'])

    device = get_device()
    model = load_model(config['model'], device)
    if args.random_init:
        randomize(model, cfg['seed'])
    tokens = sentence_tokens(model, config['prefix'], config['words'])
    anchors, contexts, _ = anchor_activations(model, tokens, layer)
    _, axis_u, axis_v, _, grid = surface_grid(anchors, config['surface'], config['resolution'], config['margin'])
    if not args.random_init:
        assert torch.allclose(axis_u, smap['axis_u']) and torch.allclose(axis_v, smap['axis_v']), 'grid mismatch'

    # Start points
    cats, idx = ['anchor'] * 3, [-1] * 3
    if args.random_init:
        pick = rng.choice(len(grid), size=cfg['n_random_init'], replace=False)
        cats += ['random'] * len(pick); idx += pick.tolist()
    else:
        for cat, i in pick_points(smap, cfg, rng):
            cats.append(cat); idx.append(i)
    x0s = torch.cat([anchors, grid[[i for i in idx if i >= 0]]])
    print(f"{config['model']}{' (random init)' if args.random_init else ''}: {len(cats)} start points, "
          f"d={model.cfg.d_model}, {model.cfg.n_layers - layer + 1} outputs each")

    spectra, out_norms = [], []
    t0 = time.time()
    for p, x0 in enumerate(x0s):
        s = torch.linalg.svdvals(jacobians(model, x0, layer, contexts, cfg['chunk']))  # [n_out, d]
        spectra.append(s.cpu())
        with torch.no_grad():
            out_norms.append(outputs(model, x0[None], layer, contexts)[0].norm(dim=-1).cpu())
        s_last = s[-2]  # pre-LN last residual
        print(f"  point {p + 1}/{len(cats)} ({cats[p]}): PR(last) "
              f"{(s_last.pow(2).sum().pow(2) / s_last.pow(4).sum()).item():.2f}, {time.time() - t0:.0f}s")

    data = {
        'config': config, 'random_init': args.random_init, 'map': args.map,
        'categories': cats, 'grid_index': idx,  # grid_index: row of the map's grid (-1 = sentence anchor)
        'out_layers': list(range(layer + 1, model.cfg.n_layers + 1)) + ['LN'],
        'spectra': torch.stack(spectra).float(),  # [P, n_out, d] singular values of J_l, then of d LN(h_L)/dx0
        'x0_norm': x0s.norm(dim=-1).cpu().float(),  # [P] ||x0||
        'out_norms': torch.stack(out_norms).float(),  # [P, n_out] ||h_l(x0)||, then ||LN(h_L(x0))||
    }
    stem = os.path.splitext(args.map)[0]
    path = f"{stem}_spectrum{'_randinit' if args.random_init else ''}.pt"
    torch.save(data, path)
    print(f"saved {path}")


if __name__ == '__main__':
    main()
