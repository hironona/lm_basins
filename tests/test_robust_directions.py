"""Cached last-token map, rays, the ascent on the sphere and the linear null of experiments/robust_directions."""

import math
import os
import sys

import pytest
import torch
from conftest import D_MODEL, VOCAB

from common.last_token import LastTokenMap
from common.lm import block_input, ones_mask, resid_pre

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments', 'robust_directions'))
from compute import trace  # noqa: E402
from rays import (crossing, gaussian_like, nearest_boundary, point, sphere_ascent, unembed_gradient,  # noqa: E402
                  unit)


def setup(model, seed=0):
    gen = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, VOCAB - 1, (7,), generator=gen)
    return LastTokenMap(model, tokens), tokens, gen


@pytest.mark.parametrize('layer', [0, 1, 2])
def test_cached_map_matches_full_model(tiny, layer):
    model, _ = tiny
    f, tokens, gen = setup(model)
    r = torch.randn(4, D_MODEL, generator=gen)

    def add(resid, hook):
        resid = resid.clone()
        resid[:, -1] += r
        return resid

    batch = tokens.expand(4, -1)
    with torch.no_grad(), model.hooks(fwd_hooks=[(resid_pre(layer), add)]):
        ref = model(batch, attention_mask=ones_mask(batch))[:, -1]
    got = f.logits(block_input(model, tokens[None], layer)[:, -1] + r, layer)
    assert torch.allclose(got, ref, atol=1e-4)


def test_point_geometries():
    gen = torch.Generator().manual_seed(0)
    x, u = torch.randn(5, 8, generator=gen) * 3, unit(torch.randn(5, 8, generator=gen))
    t = torch.linspace(0.1, 2, 5)
    assert torch.allclose((point(x, u, t, 'additive') - x).norm(dim=-1), t)
    p = point(x, u, t, 'sphere')
    assert torch.allclose(p.norm(dim=-1), x.norm(dim=-1))
    angle = torch.acos((unit(p) * unit(x)).sum(-1))
    assert torch.allclose(angle * x.norm(dim=-1), t, atol=1e-3)


def test_gaussian_like_covariance():
    gen = torch.Generator().manual_seed(0)
    bank = torch.randn(400, 4, generator=gen) @ torch.diag(torch.tensor([4., 2., 1., 0.])) + 7
    draws = gaussian_like(bank, 40000, gen)
    assert torch.allclose(torch.cov(draws.T), torch.cov(bank.T), atol=0.3) and draws.mean(0).abs().max() < 0.1


def test_sphere_ascent_finds_known_optimum():
    """score = -||p - c||^2 is maximal on ||r|| = radius at u = unit(c - x), even from a start that points away."""
    gen = torch.Generator().manual_seed(0)
    x, c = torch.randn(16, generator=gen), torch.randn(16, generator=gen) * 3
    u0 = torch.stack([-unit(c - x) + 0.01 * torch.randn(16, generator=gen), torch.randn(16, generator=gen)])
    radius = torch.tensor([0.5, 2.0])
    u, best, cos = sphere_ascent(lambda p: -(p - c).pow(2).sum(-1), x, u0, radius, 60, 0.5, 'additive')
    assert torch.allclose(u, unit(c - x).expand(2, -1), atol=0.02)
    assert torch.allclose(u.norm(dim=-1), torch.ones(2)) and (cos > 0.999).all()
    assert torch.allclose(best, -((c - x).norm() - radius) ** 2, atol=1e-2)


def test_nearest_boundary_of_a_half_space():
    """The closest point with n.p >= b is x + (b - n.x) n, from the gradient and from random directions."""
    gen = torch.Generator().manual_seed(0)
    x, n = torch.randn(16, generator=gen), unit(torch.randn(16, generator=gen))
    b = n @ x + 1.5
    for max_start in (0.2, 6.0):
        u, c = nearest_boundary(lambda p: p @ n - b, x, torch.randn(3, 16, generator=gen), max_start, 60, 0.5, 'additive')
        assert (u @ n > 0.99).all() and torch.allclose(c, torch.tensor(1.5), rtol=0.03)


def test_unembed_gradient_is_frozen_scale_gradient(tiny):
    model, _ = tiny
    h = torch.randn(D_MODEL, generator=torch.Generator().manual_seed(0)) * 5
    tokens = torch.tensor([3, 11])
    with model.hooks(fwd_hooks=[('ln_final.hook_scale', lambda s, hook: s.detach())]):
        def f(v):
            z = model.unembed(model.ln_final(v[None, None]))[0, 0]
            return (z - z.mean())[tokens]
        ref = torch.autograd.functional.jacobian(f, h)
    assert torch.allclose(unembed_gradient(model, h, tokens), ref, atol=1e-4)


def test_crossing():
    t = torch.tensor([1., 2., 4.])
    curves = torch.tensor([[1., 2., 4.], [0., 0., 1.], [0., 0., 0.4], [2., 0., 0.]])
    assert crossing(t, curves, 0.5).tolist() == [0.5, 3.0, math.inf, 0.25]


def test_trace_from_the_last_layer(tiny):
    """
    From the final residual the only nonlinearity left is ln_final, so at small t the network equals its linearisation
    (kl == kl_lin) and the skip connection carries the whole change of the logit up to the LayerNorm scale.
    """
    model, _ = tiny
    f, tokens, gen = setup(model)
    layer = model.cfg.n_layers
    x = f.final(block_input(model, tokens[None], 0)[:, -1], 0)[0]
    y = 5
    e_y = unembed_gradient(model, x, torch.tensor([y]))[0]
    u = torch.randn(6, D_MODEL, generator=gen)
    u = unit(u - (u @ x)[:, None] * x / (x @ x))  # no radial part: the scale is constant to first order
    t = x.norm() * torch.tensor([0.002, 0.005, 0.01])
    row, log_p = trace(f, x, u, layer, y, e_y, t, t, 'additive', batch_size=7)
    assert torch.allclose(row['direct'], row['dlogit'], rtol=0.05, atol=1e-3)
    assert torch.allclose(row['kl'], row['kl_lin'], rtol=0.1, atol=2e-5)
    assert torch.allclose(log_p.exp().sum(), torch.tensor(1.))
