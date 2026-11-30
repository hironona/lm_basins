#!/usr/bin/env python3
"""
Plane-free compression of a start point's neighbourhood: how many input directions survive to the last layer?

A small d-dim sphere of radius r around a start point x0 (the last-token activation at the start layer) is mapped by
blocks start..l to an ellipsoid with semi-axes r * s_i(l), where s_i(l) are the singular values of the Jacobian
J_l = dh_l / dx0 (d x d). For each start point this script computes
    - J_l exactly for every layer l > start (forward mode over the d basis tangents) and for LN(h_L) (ln_final output),
      and stores the full singular value spectrum of each;
    - finite-r gains ||h(x0 + r u) - h(x0)|| / r along right singular vectors u = v_i of J_L (log-spaced i) and along
      random unit directions, for r = radii x (start-layer anchor triangle size), both signs (the r -> 0 limit is s_i).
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
from common.last_token import anchor_activations  # noqa: E402
from common.lm import load_model  # noqa: E402
from common.surfaces import build_surface, grid_coords, make_plane_grid  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compute import sentence_tokens  # noqa: E402
from layers_compute import triangle_size  # noqa: E402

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
    out, x = [], z
    for k in range(layer, model.cfg.n_layers):
        seq = torch.cat([contexts[k][None].expand(x.shape[0], -1, -1), x[:, None]], dim=1)
        x = model.blocks[k](seq)[:, -1]
        out.append(x)
    out.append(model.ln_final(x[:, None])[:, 0])
    return torch.stack(out, dim=1)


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
    surface = build_surface(anchors, config['surface'])
    axis_u, axis_v = make_plane_grid(surface.to_coords(anchors).cpu(), config['resolution'], config['margin'])
    if not args.random_init:
        assert torch.allclose(axis_u, smap['axis_u']) and torch.allclose(axis_v, smap['axis_v']), 'grid mismatch'
    coords = grid_coords(axis_u, axis_v).to(device)
    grid = surface.to_ambient(coords).float()

    # Start points
    cats, idx = ['anchor'] * 3, [-1] * 3
    if args.random_init:
        pick = rng.choice(len(grid), size=cfg['n_random_init'], replace=False)
        cats += ['random'] * len(pick); idx += pick.tolist()
    else:
        logs = np.log10(smap['prob_jacobian_norm'].numpy())
        lo, hi = np.quantile(logs, [cfg['quantile'], 1 - cfg['quantile']])
        for cat, pool, n in (('low', np.flatnonzero(logs <= lo), cfg['n_low']),
                             ('high', np.flatnonzero(logs >= hi), cfg['n_high'])):
            pick = rng.choice(pool, size=n, replace=False)
            cats += [cat] * n; idx += pick.tolist()
    x0s = torch.cat([anchors, grid[[i for i in idx if i >= 0]]])
    labels = smap['labels'] if not args.random_init else None
    print(f"{config['model']}{' (random init)' if args.random_init else ''}: {len(cats)} start points, "
          f"d={model.cfg.d_model}, {model.cfg.n_layers - layer + 1} outputs each")

    # Directions and radii for the finite-r probes
    d = model.cfg.d_model
    sv_index = np.unique(np.round(np.logspace(0, np.log10(d), cfg['n_sv_dirs'])).astype(int)) - 1  # 0-based
    scale = float(triangle_size(anchors.double()))
    radii = torch.tensor(cfg['radii'], dtype=torch.float32) * scale
    g = torch.Generator().manual_seed(cfg['seed'])
    rand_dirs = torch.randn(cfg['n_random_dirs'], d, generator=g)
    rand_dirs = (rand_dirs / rand_dirs.norm(dim=1, keepdim=True)).to(device)

    spectra, gains, lin_gains, out_norms = [], [], [], []
    t0 = time.time()
    for p, x0 in enumerate(x0s):
        jac = jacobians(model, x0, layer, contexts, cfg['chunk'])  # [n_out, d, d]
        spectra.append(torch.linalg.svdvals(jac).cpu())  # [n_out, d]
        _, s_last, vh = torch.linalg.svd(jac[-2])  # pre-LN last residual
        dirs = torch.cat([vh[sv_index], rand_dirs])  # [n_dirs, d]
        lin_gains.append(torch.stack([(jac[-2] @ dirs.T).norm(dim=0), (jac[-1] @ dirs.T).norm(dim=0)], -1).cpu())
        steps = (radii.to(device)[None, :, None, None] * torch.tensor([1.0, -1.0], device=device)[None, None, :, None]
                 * dirs[:, None, None, :])  # [n_dirs, n_r, 2, d]
        with torch.no_grad():
            at_x0 = outputs(model, x0[None], layer, contexts)[0]  # [n_out, d]
            out_norms.append(at_x0.norm(dim=-1).cpu())
            base = at_x0[-2:]  # [2, d]
            moved = outputs(model, (x0 + steps).reshape(-1, d), layer, contexts)[:, -2:]
        disp = (moved - base).norm(dim=-1).reshape(*steps.shape[:3], 2)  # [n_dirs, n_r, 2 signs, 2 outputs]
        gains.append((disp / radii.to(device)[None, :, None, None]).cpu())
        print(f"  point {p + 1}/{len(cats)} ({cats[p]}): PR(last) "
              f"{(s_last.pow(2).sum().pow(2) / s_last.pow(4).sum()).item():.2f}, {time.time() - t0:.0f}s")

    out_layers = list(range(layer + 1, model.cfg.n_layers + 1)) + ['LN']
    data = {
        'config': config, 'random_init': args.random_init, 'map': args.map,
        'categories': cats, 'grid_index': idx, 'out_layers': out_layers,
        'start_label': [None] * 3 + ([int(labels[i]) for i in idx[3:]] if labels is not None else [None] * (len(idx) - 3)),
        'sensitivity': [None] * 3 + ([float(smap['prob_jacobian_norm'][i]) for i in idx[3:]] if labels is not None
                                     else [None] * (len(idx) - 3)),
        'spectra': torch.stack(spectra).float(),  # [P, n_out, d] singular values of J_l, then of d LN(h_L)/dx0
        'x0_norm': x0s.norm(dim=-1).cpu().float(),  # [P] ||x0||
        'out_norms': torch.stack(out_norms).float(),  # [P, n_out] ||h_l(x0)||, then ||LN(h_L(x0))||
        'sv_index': torch.from_numpy(sv_index),  # [n_sv] 0-based indices of the probed right singular vectors
        'n_random_dirs': cfg['n_random_dirs'],
        'radii': radii, 'radius_scale': scale,  # absolute radii = cfg radii x start anchor triangle size
        'gains': torch.stack(gains).float(),  # [P, n_dirs, n_r, 2 signs, 2 outputs (h_L, LN)] ||Δ|| / r
        'linear_gains': torch.stack(lin_gains).float(),  # [P, n_dirs, 2 outputs] ||J u|| (r -> 0 limit)
        'token_strings': {i: model.to_string([i]) for i in
                          sorted({s for s in ([] if labels is None else [int(labels[i]) for i in idx[3:]])})},
    }
    stem = os.path.splitext(args.map)[0]
    path = f"{stem}_spectrum{'_randinit' if args.random_init else ''}.pt"
    torch.save(data, path)
    print(f"saved {path}")


if __name__ == '__main__':
    main()
