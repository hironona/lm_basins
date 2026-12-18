"""Directions, rays and the search on the sphere (no model loading, no I/O). All directions are rows of unit norm."""

import math
from typing import Callable, Dict

import torch

# Direction kinds by group. Every natural kind has a Gaussian control with the same mean and covariance.
GROUPS = {
    'meaningless': ['random', 'act_cov', 'attn_cov'],
    'natural': ['act_diff', 'attn_diff', 'attn_own', 'attn_own_neg'],
    'replace x': ['cov_swap', 'act_swap'],  # both contain -x: moving along them also removes the original activation
    'targeted': ['unembed', 'grad_up', 'grad_down', 'opt_up', 'opt_down', 'flip_min'],  # opt_* have a radius: opt_up@1
}


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def point(x: torch.Tensor, u: torch.Tensor, t: torch.Tensor, geometry: str) -> torch.Tensor:
    """
    Point at distance t [B] from x [B, d] or [d] along unit directions u [B, d].
        additive: x + t u
        sphere:   ||x|| (cos(a) x_hat + sin(a) u_perp), a = t / ||x||, u_perp = unit(u - (u.x_hat) x_hat); t = arc length
    """
    t = t[:, None]
    if geometry == 'additive':
        return x + t * u
    assert geometry == 'sphere', geometry
    r = x.norm(dim=-1, keepdim=True)
    x_hat = x / r
    u_perp = unit(u - (u * x_hat).sum(-1, keepdim=True) * x_hat)
    return r * (torch.cos(t / r) * x_hat + torch.sin(t / r) * u_perp)


def gaussian_like(bank: torch.Tensor, n: int, gen: torch.Generator) -> torch.Tensor:
    """n draws from N(0, Cov(bank)) for a bank [M, d], without forming the covariance -> [n, d]."""
    g = torch.randn(n, bank.shape[0], generator=gen).to(bank)
    return g @ (bank - bank.mean(0)) / math.sqrt(bank.shape[0] - 1)


def sampled_directions(x: torch.Tensor, acts: torch.Tensor, attn: torch.Tensor, n: int,
                       gen: torch.Generator) -> Dict[str, torch.Tensor]:
    """
    n unit directions per sampled kind at x [d], from the banks acts / attn [M, d] (residuals at the start layer, and
    the outputs of the attention layer that last wrote to it, both at other contexts' last tokens):
        random     isotropic
        act_cov    N(0, Cov(acts))                 control of act_diff
        act_diff   a' - a''                        two other contexts' activations
        cov_swap   N(mean(acts), Cov(acts)) - x    control of act_swap
        act_swap   a' - x                          towards another real activation
        attn_cov   N(0, Cov(attn))                 control of attn_diff
        attn_diff  Att(x') - Att(x'')              two other contexts' attention outputs
    """
    def pairs():
        idx = torch.stack([torch.randperm(acts.shape[0], generator=gen)[:2] for _ in range(n)])
        return idx[:, 0], idx[:, 1]

    i, j = pairs()
    k, m = pairs()
    raw = {
        'random': torch.randn(n, x.shape[0], generator=gen).to(x),
        'act_cov': gaussian_like(acts, n, gen),
        'act_diff': acts[i] - acts[j],
        'cov_swap': acts.mean(0) + gaussian_like(acts, n, gen) - x,
        'act_swap': acts[i] - x,
        'attn_cov': gaussian_like(attn, n, gen),
        'attn_diff': attn[k] - attn[m],
    }
    return {kind: unit(v) for kind, v in raw.items()}


def unembed_gradient(model, h_final: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """
    e_y as seen from the residual stream: gradient of the centred logit z_y - mean_v z_v w.r.t. the final residual
    h_final [d], with the LayerNorm scale frozen at h_final, for tokens [K] -> [K, d]. <r, this> is the change of the
    centred logit that a perturbation r causes through the skip connection alone (the note's <r, e_y>).
    """
    w_u, ln = model.W_U, model.ln_final  # W_U [d, V]
    e = (w_u[:, tokens] - w_u.mean(1, keepdim=True)).T * ln.w
    h = h_final
    if hasattr(ln, 'b'):  # LayerNorm centres its input, RMSNorm does not
        e, h = e - e.mean(-1, keepdim=True), h - h.mean()
    return e / (h.pow(2).mean() + ln.eps).sqrt()


def sphere_ascent(score: Callable, x: torch.Tensor, u0: torch.Tensor, radius: torch.Tensor, steps: int,
                  step_size: float, geometry: str):
    """
    Maximise score(point(x, u, radius)) over unit directions u, one problem per row: u0 [B, d], radius [B], and
    score maps points [B, d] to values [B]. Steps follow great circles along the tangential gradient, with an angle that
    decays from step_size to 0 (cosine). Returns the best u [B, d], its score [B] and cos(u, gradient at the point) [B]:
    r* = c grad S(x + r*) / ||grad S(x + r*)|| is the first-order condition of the additive problem, so 1 = converged.
    """
    u = unit(u0)
    best_u, best, best_cos = u.clone(), torch.full_like(radius, -math.inf), torch.zeros_like(radius)
    for k in range(steps + 1):
        u = u.detach().requires_grad_(True)
        p = point(x, u, radius, geometry)
        value = score(p)
        g_point, g = torch.autograd.grad(value.sum(), (p, u))
        u, value = u.detach(), value.detach()
        better = value > best
        best = torch.where(better, value, best)
        best_u[better] = u[better]
        best_cos = torch.where(better, (unit(g_point) * u).sum(-1), best_cos)
        tangent = unit(g - (g * u).sum(-1, keepdim=True) * u)
        angle = step_size * 0.5 * (1 + math.cos(math.pi * k / steps))
        u = unit(math.cos(angle) * u + math.sin(angle) * tangent)
    return best_u, best, best_cos


def nearest_boundary(margin: Callable, x: torch.Tensor, starts: torch.Tensor, max_start: float, steps: int,
                     step_size: float, geometry: str, grow: float = 0.25):
    """
    Smallest perturbation with margin(x + r) >= 0 (margin(x) < 0), searched from the margin's gradient at x and from the
    directions starts [B, d], at the first-order distance |margin| / ||gradient||, at most max_start. Direction and norm
    are updated separately (as in the DDN attack, Rony et al. 2019): a great-circle step that raises the margin, and a
    norm that shrinks after a success and grows after a failure; both step sizes decay. Returns the directions
    [1 + B, d] and distances [1 + B] of the closest success (inf and the last direction if there was none).
    """
    leaf = x[None].clone().requires_grad_(True)
    m = margin(leaf)
    g = torch.autograd.grad(m.sum(), leaf)[0]
    u = torch.cat([unit(g), unit(starts)])
    c = (m.detach().abs() / g.norm()).clamp(max=float(max_start)).expand(len(u)).clone()
    best_u, best = u.clone(), torch.full_like(c, math.inf)
    for k in range(steps + 1):
        u = u.detach().requires_grad_(True)
        m = margin(point(x, u, c, geometry))
        g = torch.autograd.grad(m.sum(), u)[0]
        u, inside = u.detach(), m.detach() >= 0
        better = inside & (c < best)
        best = torch.where(better, c, best)
        best_u[better | best.isinf()] = u[better | best.isinf()]
        decay = 0.5 * (1 + math.cos(math.pi * k / steps))
        angle, rate = step_size * decay, max(grow * decay, 0.01)
        u = unit(math.cos(angle) * u + math.sin(angle) * unit(g - (g * u).sum(-1, keepdim=True) * u))
        c = torch.where(inside, c / (1 + rate), c * (1 + rate))
    return best_u, best


def kl_from(log_p: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """KL(p || softmax(logits)) in nats for log_p [V] and logits [..., V] (float32: noise about 1e-6)."""
    return (log_p.exp() * (log_p - torch.log_softmax(logits, dim=-1))).sum(-1)


def crossing(t: torch.Tensor, curve: torch.Tensor, level: float) -> torch.Tensor:
    """First t at which curve [..., S] (0 at t = 0, sampled at t [S] > 0) reaches level, by linear interpolation; inf if never."""
    t = torch.cat([t.new_zeros(1), t])
    curve = torch.cat([torch.zeros_like(curve[..., :1]), curve], dim=-1)
    above = curve >= level
    i = above.int().argmax(-1).clamp_min(1)
    lo, hi = (curve.gather(-1, j[..., None])[..., 0] for j in (i - 1, i))
    out = t[i - 1] + (level - lo) / (hi - lo) * (t[i] - t[i - 1])
    return torch.where(above.any(-1), out, torch.full_like(out, math.inf))
