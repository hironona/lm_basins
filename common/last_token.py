"""
Last-token forward passes from a source layer, for perturbing only the last position of a fixed context.

Layer convention (as everywhere in this project): layer L is the residual stream entering block L (0 = embeddings,
n_layers = output of the last block). By the causal mask the context positions do not depend on the last token, so
their activations are fixed and the last token can be pushed through block by block.
"""

from typing import Dict, List, Optional

import torch
from transformer_lens.past_key_value_caching import (HookedTransformerKeyValueCache,
                                                      HookedTransformerKeyValueCacheEntry)

from common.lm import ones_mask, resid_pre


@torch.no_grad()
def anchor_activations(model, tokens: torch.Tensor, layer: int):
    """
    Sentences tokens [A, T] that share all but the last token. Returns the last-token activations at `layer` [A, d],
    the shared context activations {k: [T-1, d]} entering every block k >= layer, and the last-position logits [A, V].
    The last-token forward pass is checked against the full model.
    """
    n_layers = model.cfg.n_layers
    names = {k: resid_pre(k) for k in range(layer, n_layers)}
    logits, cache = model.run_with_cache(tokens, names_filter=lambda n: n in names.values(),
                                         attention_mask=ones_mask(tokens))
    contexts = {}
    for k, name in names.items():
        ctx = cache[name][:, :-1]
        assert torch.allclose(ctx, ctx[:1].expand_as(ctx), atol=1e-4), f"contexts differ at layer {k}"
        contexts[k] = ctx[0].clone()
    if layer < n_layers:
        anchors = cache[names[layer]][:, -1].clone()
    else:
        anchors = model(tokens, stop_at_layer=n_layers, attention_mask=ones_mask(tokens))[:, -1].clone()
    logits = logits[:, -1]
    err = (forward_from_layer(model, anchors, layer, contexts) - logits).abs().max().item()
    assert err < 1e-3 * max(1.0, logits.abs().max().item()), f"last-token forward differs from the model: {err}"
    return anchors, contexts, logits


def residuals_from_layer(model, x: torch.Tensor, layer: int, contexts: Dict[int, torch.Tensor]) -> List[torch.Tensor]:
    """Last-token activations x [B, d] at `layer` -> residuals [h_layer = x, h_layer+1, ..., h_n_layers], each [B, d]."""
    out = [x]
    for k in range(layer, model.cfg.n_layers):
        seq = torch.cat([contexts[k][None].expand(x.shape[0], -1, -1), x[:, None]], dim=1)
        x = model.blocks[k](seq)[:, -1]
        out.append(x)
    return out


def logits_from_resid(model, resid: torch.Tensor) -> torch.Tensor:
    """Final residual [B, d] -> next-token logits [B, V]."""
    return model.unembed(model.ln_final(resid[:, None]))[:, 0]


def forward_from_layer(model, x: torch.Tensor, layer: int, contexts: Dict[int, torch.Tensor]) -> torch.Tensor:
    """Last-token activations x [B, d] at `layer` -> logits [B, V]."""
    return logits_from_resid(model, residuals_from_layer(model, x, layer, contexts)[-1])


def prob_jvp_sq_norms(model, x: torch.Tensor, layer: int, contexts: Dict[int, torch.Tensor],
                      tangents: torch.Tensor) -> torch.Tensor:
    """
    ||J_p(x_i) t_i||^2 for rows x [N, d] and tangents t [N, d], where p = softmax(logits) is the next-token
    distribution of the whole map `layer` -> probabilities and J_p = dp/dx [V, d] (one forward-mode pass) -> [N].
    """
    f = lambda z: torch.softmax(forward_from_layer(model, z, layer, contexts), dim=-1)  # noqa: E731
    _, dp = torch.func.jvp(f, (x,), (tangents,))
    return dp.double().pow(2).sum(-1)


def prob_jacobian_norm(model, x: torch.Tensor, layer: int, contexts: Dict[int, torch.Tensor],
                       n_probes: Optional[int] = None, generator: Optional[torch.Generator] = None,
                       rows: int = 256) -> torch.Tensor:
    """
    Frobenius norm of the Jacobian of the whole map (`layer` -> next-token probabilities) at each point x [B, d] -> [B]
    (float64). By the chain rule this is the norm of the product of all block Jacobians, not a product of their norms.
        n_probes None: exact, ||J||_F^2 = sum_i ||J e_i||^2 over the d standard-basis vectors (d forward-mode passes).
        n_probes k:    Hutchinson estimate, ||J||_F^2 ~ (1/k) sum_j ||J z_j||^2 with Rademacher z_j (unbiased; relative
                       std of the squared norm <= sqrt(2/k)).
    """
    b, d = x.shape
    if n_probes is None:
        tangents = torch.eye(d, device=x.device, dtype=x.dtype).expand(b, d, d)
    else:
        signs = torch.randint(0, 2, (b, n_probes, d), generator=generator, device='cpu')
        tangents = (signs * 2 - 1).to(x.device, x.dtype)
    k = tangents.shape[1]
    points = x[:, None].expand(b, k, d).reshape(-1, d)
    tangents = tangents.reshape(-1, d)
    sq = torch.cat([prob_jvp_sq_norms(model, points[s:s + rows], layer, contexts, tangents[s:s + rows])
                    for s in range(0, points.shape[0], rows)]).reshape(b, k)
    sq = sq.sum(1) if n_probes is None else sq.mean(1)
    return sq.sqrt()


class LastTokenMap:
    """
    The map x -> output of the last token of one fixed context, from any layer, with the context's keys and values
    cached: one token per row instead of the whole sequence (residuals_from_layer), so long contexts cost no more than
    short ones. Differentiable in x, in reverse and forward mode.
    """

    @torch.no_grad()
    def __init__(self, model, tokens: torch.Tensor):
        """tokens [T]: the context; the last one is the perturbed position."""
        assert tokens.dim() == 1 and tokens.shape[0] >= 2, tokens.shape
        self.model, self.tokens = model, tokens
        cache = HookedTransformerKeyValueCache.init_cache(model.cfg, model.cfg.device, 1)
        ctx = tokens[None, :-1]
        model(ctx, past_kv_cache=cache, attention_mask=ones_mask(ctx), return_type=None)
        self.kv = [(e.past_keys, e.past_values) for e in cache.entries]

    def final(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """Last-token activations x [B, d] at `layer` -> residual leaving the last block [B, d]."""
        h = x[:, None]
        for k in range(layer, self.model.cfg.n_layers):
            keys, values = (t.expand(x.shape[0], -1, -1, -1) for t in self.kv[k])
            entry = HookedTransformerKeyValueCacheEntry(keys, values, frozen=True)
            h = self.model.blocks[k](h, past_kv_cache_entry=entry)
        return h[:, 0]

    def normed(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """-> ln_final output [B, d]; the logits are this times W_U (plus b_U)."""
        return self.model.ln_final(self.final(x, layer)[:, None])[:, 0]

    def logits(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """-> next-token logits [B, V]."""
        return self.model.unembed(self.normed(x, layer)[:, None])[:, 0]
