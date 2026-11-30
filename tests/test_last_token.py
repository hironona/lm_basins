"""Probability-Jacobian norm of the last-token map: exact basis sum vs explicit Jacobian, Hutchinson vs exact."""

import torch

from common.last_token import anchor_activations, forward_from_layer, prob_jacobian_norm


def setup(model, layer=1):
    torch.manual_seed(0)
    prefix = torch.randint(0, 20, (3,))
    tokens = torch.stack([torch.cat([prefix, torch.tensor([t])]) for t in (4, 9, 15)])
    anchors, contexts, _ = anchor_activations(model, tokens, layer)
    x = anchors + 0.3 * torch.randn_like(anchors) * anchors.norm(dim=1, keepdim=True) / anchors.shape[1] ** 0.5
    return x, contexts, layer


def test_exact_matches_jacrev(tiny):
    model, _ = tiny
    x, contexts, layer = setup(model)
    f = lambda z: torch.softmax(forward_from_layer(model, z[None], layer, contexts), -1)[0]  # noqa: E731
    ref = torch.stack([torch.func.jacrev(f)(xi).double().norm() for xi in x])  # [V, d] per point
    got = prob_jacobian_norm(model, x, layer, contexts)
    assert torch.allclose(got, ref, rtol=1e-4), (got, ref)


def test_hutchinson_close_to_exact(tiny):
    model, _ = tiny
    x, contexts, layer = setup(model)
    exact = prob_jacobian_norm(model, x, layer, contexts)
    est = prob_jacobian_norm(model, x, layer, contexts, n_probes=4096, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(est, exact, rtol=0.05), (est, exact)
