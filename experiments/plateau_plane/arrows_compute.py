#!/usr/bin/env python3
"""
Residual-shift arrows on the plateau_plane surface, stored so that the arrow field for ANY anchor can be computed
afterwards without the model (arrows_plot.py).

The steering_basins arrow at a grid point h for an anchor a is
    arrow_a(h) = P_h[ Δ(h) - Δ(a) ],   Δ(z) = f(z) - z,   f = blocks layer..last at the last position,
with P_h the map from an ambient vector to the surface's 2D chart coordinates at h (least squares on the chart's
Jacobian J_h, P_h = (J_h^T J_h)^-1 J_h^T). Every tangent space of the surface lies in a small subspace S (span of the
plane basis for `flat`; span(d_0, e_1, e_2) for `spherical`), so P_h only needs the S-coordinates of a vector.

Saves, for the 2D grid of compute.py: argmax tokens, Δ(h) (ambient and in S), the points in S, J_h in S, and the
same quantities at the three sentence anchors. Run from the project root:
    python experiments/plateau_plane/arrows_compute.py [--set layer=6 surface=flat]
"""

import argparse
import os
import sys

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from common.config import get_device, load_config  # noqa: E402
from common.last_token import anchor_activations, forward_from_layer  # noqa: E402
from common.lm import load_model  # noqa: E402
from common.surfaces import FlatSurface, build_surface, grid_coords, make_plane_grid  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compute import output_path, sentence_tokens  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FD_EPS = 1e-5  # chart-coordinate step for the central-difference Jacobian (float64)


def tangent_subspace(surface) -> torch.Tensor:
    """Orthonormal rows Q [k, d] spanning every tangent space of the surface."""
    if isinstance(surface, FlatSurface):
        return surface.basis
    return torch.cat([surface.direction_origin[None], surface.basis])  # d_0 ⟂ e_1, e_2 by construction


def chart_jacobian(surface, coords: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """d x / d w at each chart point [n, 2] -> [n, k, 2] in S-coordinates (central differences, float64)."""
    cols = []
    for i in range(2):
        step = torch.zeros(2, dtype=torch.float64, device=coords.device)
        step[i] = FD_EPS
        diff = surface.to_ambient(coords + step) - surface.to_ambient(coords - step)
        assert (diff - (diff @ q.T) @ q).norm() <= 1e-6 * diff.norm(), 'tangent vector leaves S'
        cols.append((diff @ q.T) / (2 * FD_EPS))
    return torch.stack(cols, dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=os.path.join(HERE, 'config.yaml'))
    parser.add_argument('--output-dir', default='outputs/plateau_plane')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='config overrides')
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    layer = config['layer']
    torch.manual_seed(config['arrows']['seed'])

    device = get_device()
    model = load_model(config['model'], device)
    tokens = sentence_tokens(model, config['prefix'], config['words'])
    anchors, contexts, anchor_logits = anchor_activations(model, tokens, layer)

    surface = build_surface(anchors, config['surface'])
    q = tangent_subspace(surface).to(device)
    anchor_coords = surface.to_coords(anchors)
    assert torch.allclose(surface.to_ambient(anchor_coords), anchors.double(), atol=1e-4), 'anchors not on surface'
    axis_u, axis_v = make_plane_grid(anchor_coords.cpu(), config['resolution'], config['margin'])
    coords = grid_coords(axis_u, axis_v).to(device)
    surface.validate_grid(coords)
    points = surface.to_ambient(coords)
    print(f"{config['model']}, layer {layer}, {config['surface']} surface, {points.shape[0]} points on {device}")

    def update(x):  # Δ(z) = f(z) - z and the argmax token
        with torch.no_grad():
            resid = forward_from_layer(model, x.float(), layer, contexts, return_resid=True)
            logits = model.unembed(model.ln_final(resid[:, None]))[:, 0]
        return (resid.double() - x.double()), logits.argmax(-1)

    deltas, labels = [], []
    bs = config['arrows']['batch_size']
    for start in tqdm(range(0, points.shape[0], bs), desc='grid'):
        d, lab = update(points[start:start + bs])
        deltas.append(d)
        labels.append(lab.cpu())
    delta, labels = torch.cat(deltas), torch.cat(labels)
    delta_anchor, anchor_labels = update(anchors)
    assert torch.equal(anchor_labels.cpu(), anchor_logits.argmax(-1).cpu()), 'anchor forward mismatch'

    token_ids = torch.unique(torch.cat([labels, anchor_labels.cpu()])).tolist()
    data = {
        'config': config,
        'axis_u': axis_u, 'axis_v': axis_v,  # grid point (r, c) = (axis_u[c], axis_v[r]), flattened row-major
        'anchor_coords': anchor_coords.cpu().float(),  # [3, 2]
        'anchor_labels': anchor_labels.cpu(),  # [3]
        'labels': labels,  # [N]
        'token_strings': {i: model.to_string([i]) for i in token_ids},
        'q': q.cpu().float(),  # [k, d] orthonormal basis of S
        'delta': delta.cpu().float(),  # [N, d] Δ(h) = f(h) - h
        'delta_s': (delta @ q.T).cpu(),  # [N, k] float64
        'points_s': (points @ q.T).cpu(),  # [N, k] (h in S; only differences are used)
        'jac_s': chart_jacobian(surface, coords, q).cpu(),  # [N, k, 2]
        'anchor_delta': delta_anchor.cpu().float(),  # [3, d]
        'anchor_delta_s': (delta_anchor @ q.T).cpu(),  # [3, k]
        'anchor_points_s': (anchors.double() @ q.T).cpu(),  # [3, k]
    }
    path = output_path(config, args.output_dir).replace('.pt', '_arrows.pt')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(data, path)
    print(f"saved {path}")


if __name__ == '__main__':
    main()
