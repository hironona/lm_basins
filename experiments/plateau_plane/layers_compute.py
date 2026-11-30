#!/usr/bin/env python3
"""
Trajectories of the plateau_plane surface's points through the layers.

Start from a grid on the surface through the three sentence activations at the start layer (`layer`), push every grid
point (as the last-token activation of the shared context) through the remaining blocks, and keep its residual at every
layer l = layer..n_layers. At each layer, every point is projected onto a flat plane through three reference points of
that same layer:
    anchor   the three sentence activations at layer l (their own trajectories)
    control  the layer-l activations of three random grid points, one per argmax zone (seeded)
Plane coordinates are divided by the reference triangle's size (RMS of its three side lengths), so layers with
different residual norms are comparable. Also stored per layer: the fraction of the point cloud's variance inside each
plane, and plane-free (ambient) spreads of each zone.

Run from the project root:
    python experiments/plateau_plane/layers_compute.py [--set layer=0 layers.resolution=50]
"""

import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from common.config import get_device, load_config  # noqa: E402
from common.last_token import anchor_activations  # noqa: E402
from common.lm import load_model  # noqa: E402
from common.surfaces import build_plane_basis, build_surface, grid_coords, make_plane_grid  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compute import output_path, sentence_tokens  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH = 256


@torch.no_grad()
def trajectories(model, x, layer, contexts):
    """Last-token activations x [B, d] at `layer` -> residuals [n_layers - layer + 1, B, d] and final logits [B, V]."""
    out = [x]
    for k in range(layer, model.cfg.n_layers):
        seq = torch.cat([contexts[k][None].expand(x.shape[0], -1, -1), x[:, None]], dim=1)
        x = model.blocks[k](seq)[:, -1]
        out.append(x)
    return torch.stack(out), model.unembed(model.ln_final(x[:, None]))[:, 0]


def triangle_size(refs):
    """RMS of the three side lengths of the triangle refs [3, d]."""
    sides = torch.stack([refs[0] - refs[1], refs[1] - refs[2], refs[2] - refs[0]]).norm(dim=1)
    return sides.pow(2).mean().sqrt()


def project(points, refs):
    """
    points [N, d], refs [3, d] -> plane coords [N, 2] / triangle size, refs' coords [3, 2], and the fraction of the
    points' variance (around their mean) that lies in the plane.
    """
    origin, basis = build_plane_basis(refs)
    scale = triangle_size(refs.double())
    coords = (points.double() - origin) @ basis.T / scale
    ref_coords = (refs.double() - origin) @ basis.T / scale
    centered = points.double() - points.double().mean(0)
    in_plane = (centered @ basis.T).pow(2).sum() / centered.pow(2).sum()
    return coords, ref_coords, in_plane


def resolve_show(show, layers):
    """'auto' -> 5 evenly spaced layers from the start layer to the last; explicit lists are kept as given."""
    if show == 'auto':
        return sorted({layers[round(i * (len(layers) - 1) / 4)] for i in range(5)})
    assert all(l in layers for l in show), f"show {show} not within layers {layers[0]}..{layers[-1]}"
    return list(show)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=os.path.join(HERE, 'config.yaml'))
    parser.add_argument('--output-dir', default='outputs/plateau_plane')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='config overrides')
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    cfg = config['layers']
    layer = config['layer']
    rng = np.random.default_rng(cfg['seed'])

    device = get_device()
    model = load_model(config['model'], device)
    tokens = sentence_tokens(model, config['prefix'], config['words'])
    anchors, contexts, anchor_logits = anchor_activations(model, tokens, layer)

    surface = build_surface(anchors, config['surface'])
    anchor_coords = surface.to_coords(anchors)
    axis_u, axis_v = make_plane_grid(anchor_coords.cpu(), cfg['resolution'], config['margin'])
    coords = grid_coords(axis_u, axis_v).to(device)
    surface.validate_grid(coords)
    points = surface.to_ambient(coords).float()
    print(f"{config['model']}, start layer {layer}, {config['surface']} surface, {points.shape[0]} points on {device}")

    resid, labels = [], []
    for start in tqdm(range(0, points.shape[0], BATCH), desc='trajectories'):
        r, logits = trajectories(model, points[start:start + BATCH], layer, contexts)
        resid.append(r.cpu())
        labels.append(logits.argmax(-1).cpu())
    resid, labels = torch.cat(resid, dim=1), torch.cat(labels)  # [n_steps, N, d], [N]
    anchor_resid, anchor_out = trajectories(model, anchors, layer, contexts)
    anchor_resid = anchor_resid.cpu()
    err = (anchor_out - anchor_logits).abs().max().item()
    assert err < 1e-3 * max(1.0, anchor_logits.abs().max().item()), f'anchor trajectory differs from the model: {err}'
    layers = list(range(layer, model.cfg.n_layers + 1))

    # Zones: argmax regions of the sentence anchors' tokens (the three largest regions if they share a token)
    anchor_tokens = anchor_logits.argmax(-1).cpu().tolist()
    zone_tokens = list(dict.fromkeys(anchor_tokens))
    ids, counts = np.unique(labels.numpy(), return_counts=True)
    for t in ids[np.argsort(-counts)]:
        if len(zone_tokens) >= 3:
            break
        if t not in zone_tokens:
            zone_tokens.append(int(t))
    zone = np.full(len(labels), -1)  # -1 = other token
    for z, t in enumerate(zone_tokens):
        zone[labels.numpy() == t] = z
    control_idx = np.array([rng.choice(np.flatnonzero(zone == z)) for z in range(3)])

    out = {k: [] for k in ('coords', 'ref_coords', 'in_plane', 'coords_ctrl', 'ref_coords_ctrl', 'in_plane_ctrl',
                           'zone_spread', 'total_spread', 'triangle')}
    for s in range(len(layers)):
        x = resid[s].double()
        c, rc, ip = project(x, anchor_resid[s])
        assert torch.allclose(rc, project(anchor_resid[s], anchor_resid[s])[0]), 'anchors off their plane'
        out['coords'].append(c.float()); out['ref_coords'].append(rc.float()); out['in_plane'].append(float(ip))
        c, rc, ip = project(x, resid[s, control_idx])
        out['coords_ctrl'].append(c.float()); out['ref_coords_ctrl'].append(rc.float())
        out['in_plane_ctrl'].append(float(ip))
        # Plane-free spreads: RMS distance to the zone's / the whole cloud's mean, in the ambient space
        out['zone_spread'].append([float((x[zone == z] - x[zone == z].mean(0)).norm(dim=1).pow(2).mean().sqrt())
                                   for z in range(3)])
        out['total_spread'].append(float((x - x.mean(0)).norm(dim=1).pow(2).mean().sqrt()))
        out['triangle'].append(float(triangle_size(anchor_resid[s].double())))

    token_ids = torch.unique(torch.cat([labels, torch.tensor(anchor_tokens)])).tolist()
    data = {
        'config': config, 'layers': layers, 'show': resolve_show(cfg['show'], layers),
        'axis_u': axis_u, 'axis_v': axis_v,  # start grid point (r, c) = (axis_u[c], axis_v[r]), row-major
        'start_coords': coords.cpu().float(), 'anchor_start_coords': anchor_coords.cpu().float(),
        'labels': labels, 'zone': torch.from_numpy(zone), 'zone_tokens': zone_tokens,
        'anchor_tokens': anchor_tokens, 'control_idx': torch.from_numpy(control_idx),
        'token_strings': {i: model.to_string([i]) for i in token_ids},
        'coords': torch.stack(out['coords']),  # [n_steps, N, 2] anchor planes, / triangle size
        'ref_coords': torch.stack(out['ref_coords']),  # [n_steps, 3, 2]
        'coords_ctrl': torch.stack(out['coords_ctrl']),  # [n_steps, N, 2] control planes
        'ref_coords_ctrl': torch.stack(out['ref_coords_ctrl']),
        'in_plane': torch.tensor(out['in_plane']), 'in_plane_ctrl': torch.tensor(out['in_plane_ctrl']),
        'zone_spread': torch.tensor(out['zone_spread']),  # [n_steps, 3] ambient RMS spread of each zone
        'total_spread': torch.tensor(out['total_spread']),  # [n_steps]
        'triangle': torch.tensor(out['triangle']),  # [n_steps] anchor triangle size (ambient)
    }
    path = output_path(config, args.output_dir).replace('.pt', f"_layers_res{cfg['resolution']}.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(data, path)
    print(f"saved {path}")


if __name__ == '__main__':
    main()
