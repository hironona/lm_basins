#!/usr/bin/env python3
"""
Jacobian spectra at on-manifold start points and at points moved off the anchor surface (2026-12-04 plan).

Start layer L (config of the map; the plan uses L = 1 = resid_post_0). Base points x_s ("on-manifold"):
    anchor  the three sentence activations a_0, a_1, a_2
    low     grid points from the bottom `quantile` of ||dp/dx||_F on the sensitivity map (plateau interior)
    high    grid points from the top `quantile` (sensitive boundary)
    token   e_t, the layer-L last-token activation of prefix + t for random vocabulary tokens t (in-distribution)
Off points, for each base, direction type and angle phi:
    x(phi) = ||x_s|| (cos phi x_s/||x_s|| + sin phi n),   n unit, n orthogonal to span(a_0, a_1, a_2, x_s)
so the norm is kept and phi is the angle from x_s (and, for surface bases, from the anchor span S, which contains the
whole spherical surface). phi = phi_rel * theta_A, theta_A = max pairwise angle between the anchors.
    random  n from a Gaussian vector
    data    n from e_t - e_t' of two random tokens (a direction along which real activations vary)
At every point: singular values of J_l = dh_l/dx0 for l = L+1..n_layers and of d LN(h_L)/dx0 (exact, forward mode),
the exact ||dp/dx||_F (closed form from d LN/dx0), the argmax token, and the distance to the nearest real token
    delta(x) = min_t ||x - e_t|| / median_t ||e_t||   (over all vocabulary tokens t).
Writes <output-dir>/numeric/offsurface.pt, offsurface_points.csv and config.json. Run from the project root:
    python experiments/plateau_plane/offsurface_compute.py <map>.pt [--quick] [--output-dir outputs/offsurface]
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from common.config import deep_update, get_device, load_config  # noqa: E402
from common.last_token import anchor_activations, prob_jacobian_norm  # noqa: E402
from common.lm import block_input, encode, load_model  # noqa: E402
from common.surfaces import surface_grid  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compute import sentence_tokens  # noqa: E402
from spectrum_compute import jacobians, outputs, pick_points  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def pr(s):
    """Participation ratio over the last axis: (sum s^2)^2 / sum s^4."""
    s2 = s.double() ** 2
    return s2.sum(-1) ** 2 / (s2 ** 2).sum(-1)


def k90(s):
    s2 = s.double() ** 2
    return ((s2.cumsum(-1) / s2.sum(-1, keepdim=True)) < 0.9).sum(-1) + 1


@torch.no_grad()
def token_activations(model, prefix, layer, batch):
    """Layer-`layer` last-token activation of prefix + t for every vocabulary token t -> [V, d]."""
    prefix_ids = encode(model, prefix)
    V = model.cfg.d_vocab
    out = []
    for s in range(0, V, batch):
        t = torch.arange(s, min(s + batch, V), device=prefix_ids.device)
        toks = torch.cat([prefix_ids[None].expand(len(t), -1), t[:, None]], dim=1)
        out.append(block_input(model, toks, layer)[:, -1])
    return torch.cat(out)


def orth_unit(v, Q):
    """v [d] with the column space of Q [d, k] (orthonormal) removed, normalized."""
    v = v - Q @ (Q.T @ v)
    v = v - Q @ (Q.T @ v)  # second pass for numerical orthogonality
    return v / v.norm()


def nearest_token(x, E, med):
    """delta(x) and the nearest token id, for rows x [N, d] against E [V, d]."""
    d = torch.cdist(x.float(), E.float())  # [N, V]
    m, i = d.min(dim=1)
    return (m / med).cpu(), i.cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('map', help='.pt file written by compute.py (sensitivity map at the start layer)')
    parser.add_argument('--config', default=os.path.join(HERE, 'config.yaml'), help='source of the offsurface block')
    parser.add_argument('--output-dir', default='outputs/offsurface')
    parser.add_argument('--quick', action='store_true', help='one base per group, one angle (end-to-end test)')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='offsurface.* overrides')
    args = parser.parse_args()
    smap = torch.load(args.map, weights_only=True)
    config = smap['config']
    full = load_config(args.config, args.set)
    # low / high bases: the spectrum block's selection rule, seed and chunk, so the bases are spectrum's start points
    cfg = {**{k: full['spectrum'][k] for k in ('n_low', 'n_high', 'quantile', 'chunk', 'seed')}, **full['offsurface']}
    if args.quick:
        cfg = deep_update(cfg, cfg['quick'])
    config['offsurface'] = cfg
    layer = config['layer']
    num_dir = os.path.join(args.output_dir, 'numeric')
    os.makedirs(num_dir, exist_ok=True)
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(num_dir, 'config.json'), 'w') as f:
        json.dump({'config': config, 'map': args.map, 'commit': commit, 'argv': sys.argv}, f, indent=2)

    device = get_device()
    model = load_model(config['model'], device)
    d, V = model.cfg.d_model, model.cfg.d_vocab
    tokens = sentence_tokens(model, config['prefix'], config['words'])
    anchors, contexts, _ = anchor_activations(model, tokens, layer)
    _, axis_u, axis_v, _, grid = surface_grid(anchors, config['surface'], config['resolution'], config['margin'])
    assert torch.allclose(axis_u, smap['axis_u']) and torch.allclose(axis_v, smap['axis_v']), 'grid mismatch'
    log(f"{config['model']}, layer {layer}, d={d}, {grid.shape[0]} grid points on {device}")

    # Real-token activations; known-answer check: the anchor words reproduce the anchors
    E = token_activations(model, config['prefix'], layer, cfg['token_batch'])  # [V, d]
    word_ids = tokens[:, -1]
    err = (E[word_ids] - anchors).abs().max().item()
    assert err < 1e-3 * anchors.abs().max().item(), f"token activations differ from the anchors: {err}"
    E_norm = E.norm(dim=1)
    med = E_norm.median()
    log(f"token activations: median ||e_t|| {med:.2f}, anchors ||a|| {anchors.norm(dim=1).tolist()}")

    # Anchor span S (contains the spherical surface) and the anchor angle
    S = torch.linalg.qr(anchors.double().T).Q  # [d, 3]
    off_span = (grid.double() - (grid.double() @ S) @ S.T).norm(dim=1) / grid.double().norm(dim=1)
    assert off_span.max() < 1e-5, f"grid leaves the anchor span: {off_span.max():.2e}"
    unit = anchors.double() / anchors.double().norm(dim=1, keepdim=True)
    cos = (unit @ unit.T).clamp(-1, 1)
    theta_A = float(torch.acos(cos[torch.triu_indices(3, 3, 1).unbind()]).max())
    log(f"theta_A = {theta_A:.3f} rad ({np.degrees(theta_A):.1f} deg)")

    # Base points
    rng = np.random.default_rng(cfg['seed'])
    bases, base_cat, base_ref = list(anchors), ['anchor'] * 3, [int(t) for t in word_ids]
    for cat, i in pick_points(smap, cfg, rng):
        bases.append(grid[i]); base_cat.append(cat); base_ref.append(i)
    excl = set(base_ref[:3])
    tok_pool = np.array([t for t in range(V) if t not in excl])
    toks = rng.choice(tok_pool, size=cfg['n_tokens'], replace=False)
    bases += [E[t] for t in toks]; base_cat += ['token'] * len(toks); base_ref += toks.tolist()
    bases = torch.stack(bases).double()  # [B, d]

    # Off points (one n per base and direction type, shared over phi)
    g = torch.Generator().manual_seed(cfg['seed'])
    rows = []  # (base, direction, phi_rel)
    points = []
    for b, xs in enumerate(bases):
        rows.append((b, 'none', 0.0)); points.append(xs)
        Q = torch.linalg.qr(torch.cat([anchors.double(), xs[None]]).T).Q  # [d, 4]
        xs_hat = xs / xs.norm()
        for kind in cfg['directions']:
            if kind == 'random':
                v = torch.randn(d, generator=g, dtype=torch.float64).to(device)
            elif kind == 'data':
                t1, t2 = rng.choice(V, size=2, replace=False)
                v = (E[t1] - E[t2]).double()
            else:
                raise ValueError(kind)
            n = orth_unit(v, Q)
            for phi_rel in cfg['phi']:
                phi = phi_rel * theta_A
                x = xs.norm() * (np.cos(phi) * xs_hat + np.sin(phi) * n)
                assert abs(x.norm() / xs.norm() - 1) < 1e-9
                assert abs(float(torch.acos((x @ xs_hat / x.norm()).clamp(-1, 1))) - phi) < 1e-6
                rows.append((b, kind, phi_rel)); points.append(x)
    X = torch.stack(points).float()  # [P, d]
    log(f"{len(bases)} bases ({', '.join(f'{c} {base_cat.count(c)}' for c in dict.fromkeys(base_cat))}), "
        f"{len(X)} points")

    # Distance to real tokens; reference: real tokens to their nearest other token
    delta, nn_tok = nearest_token(X, E, med)
    ref_idx = torch.from_numpy(rng.choice(V, size=cfg['n_delta_ref'], replace=False)).to(device)
    dref = torch.cdist(E[ref_idx].float(), E.float())
    dref[torch.arange(len(ref_idx)), ref_idx] = float('inf')
    delta_ref = (dref.min(dim=1).values / med).cpu()
    span_angle = torch.asin(((X.double() - (X.double() @ S) @ S.T).norm(dim=1) / X.double().norm(dim=1)).clamp(max=1))

    # Spectra, exact sensitivity, argmax
    W_U, b_U = model.W_U, model.b_U
    spectra, out_norms, sens, top, p_top, entropy = [], [], [], [], [], []
    for p, x0 in enumerate(X):
        jac = jacobians(model, x0, layer, contexts, cfg['chunk'])  # [n_out, d, d]
        spectra.append(torch.linalg.svdvals(jac).cpu())
        with torch.no_grad():
            h = outputs(model, x0[None], layer, contexts)[0]  # [n_out, d]
            z = h[-1] @ W_U + b_U
            prob = torch.softmax(z.double(), -1)
            A = (W_U.T @ jac[-1]).double()  # [V, d] d logits / dx0
            Jp = prob[:, None] * (A - (prob @ A)[None])  # d p / dx0
            sens.append(float(Jp.pow(2).sum().sqrt()))
        out_norms.append(h.norm(dim=-1).cpu())
        top.append(int(prob.argmax())); p_top.append(float(prob.max()))
        entropy.append(float(-(prob * prob.clamp_min(1e-300).log()).sum()))
        if p % 20 == 0 or p == len(X) - 1:
            b, kind, phi_rel = rows[p]
            log(f"  point {p + 1}/{len(X)} ({base_cat[b]}, {kind}, phi {phi_rel}): PR(LN) "
                f"{pr(spectra[-1][-1]).item():.2f}, ||dp/dx|| {sens[-1]:.3g}, delta {delta[p]:.3f}")
    spectra = torch.stack(spectra)  # [P, n_out, d]

    # Check the closed-form sensitivity against the Hutchinson estimator at the bases (phi = 0)
    base_rows = [p for p, r in enumerate(rows) if r[1] == 'none']
    hutch = prob_jacobian_norm(model, X[base_rows].to(device), layer, contexts, cfg['check_probes'],
                               torch.Generator().manual_seed(cfg['seed'])).cpu().numpy()
    exact = np.array(sens)[base_rows]
    log(f"sensitivity check, {cfg['check_probes']} probes vs exact: median |log10 ratio| "
        f"{np.median(np.abs(np.log10(hutch / exact))):.3f}")

    out_layers = list(range(layer + 1, model.cfg.n_layers + 1)) + ['LN']
    pr_all, k90_all = pr(spectra), k90(spectra)
    data = {
        'config': config, 'map': args.map, 'commit': commit, 'out_layers': out_layers, 'theta_A': theta_A,
        'base_category': base_cat, 'base_ref': base_ref,  # grid index (low/high) or token id (anchor/token)
        'base_string': [model.to_string([r]) if c in ('anchor', 'token') else None for c, r in zip(base_cat, base_ref)],
        'base': torch.tensor([r[0] for r in rows]), 'direction': [r[1] for r in rows],
        'phi_rel': torch.tensor([r[2] for r in rows]),
        'spectra': spectra.float(),  # [P, n_out, d] singular values of J_l (l in out_layers), then of d LN(h_L)/dx0
        'x_norm': X.norm(dim=1).cpu(), 'out_norms': torch.stack(out_norms).float(),
        'pr': pr_all.float(), 'k90': k90_all,  # [P, n_out]
        'sensitivity': torch.tensor(sens), 'sensitivity_hutchinson_bases': torch.from_numpy(hutch),
        'top_token': torch.tensor(top), 'p_top': torch.tensor(p_top), 'entropy': torch.tensor(entropy),
        'delta': delta, 'nearest_token': nn_tok, 'delta_ref': delta_ref, 'span_angle': span_angle.float().cpu(),
        'median_token_norm': float(med),
    }
    data['top_string'] = {i: model.to_string([i]) for i in set(top)}
    torch.save(data, os.path.join(num_dir, 'offsurface.pt'))
    with open(os.path.join(num_dir, 'offsurface_points.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['point', 'base', 'category', 'direction', 'phi_rel', 'span_angle', 'delta', 'sensitivity',
                    'top_token', 'p_top', 'PR_first', 'PR_hL', 'PR_LN', 'k90_LN'])
        for p, (b, kind, phi_rel) in enumerate(rows):
            w.writerow([p, b, base_cat[b], kind, phi_rel, f"{span_angle[p]:.4f}", f"{delta[p]:.4f}",
                        f"{sens[p]:.4g}", model.to_string([top[p]]), f"{p_top[p]:.4f}", f"{pr_all[p, 0]:.3f}",
                        f"{pr_all[p, -2]:.3f}", f"{pr_all[p, -1]:.3f}", int(k90_all[p, -1])])
    log(f"saved {num_dir}/offsurface.pt and offsurface_points.csv")


if __name__ == '__main__':
    main()
