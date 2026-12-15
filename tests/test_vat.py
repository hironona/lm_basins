"""Hooks of the steering-VAT pilot (experiments/steering_vat/vat.py) on a tiny random Qwen3 (HF vs TransformerLens)."""

import os
import sys

import pytest
import torch
from conftest import D_MODEL, VOCAB, tiny_qwen3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'experiments', 'steering_vat'))
from vat import Residual, kl_rows, steer_mask  # noqa: E402

from common.lm import ones_mask, resid_pre  # noqa: E402

LAYER, T = 1, 7


@pytest.fixture
def hooked():
    tl, hf = tiny_qwen3(seed=1)
    res = Residual(hf)
    yield tl, hf, res
    res.remove()


def ids(seed=0, b=2):
    return torch.randint(0, VOCAB - 1, (b, T), generator=torch.Generator().manual_seed(seed))


def test_capture_matches_transformerlens(hooked):
    tl, hf, res = hooked
    x = ids()
    with torch.no_grad(), res.set(capture=range(res.n_layers + 1)) as st:
        hf(x)
    _, cache = tl.run_with_cache(x, attention_mask=ones_mask(x))
    for k in range(res.n_layers):
        assert torch.allclose(st[k], cache[resid_pre(k)], atol=1e-5), k
    assert torch.allclose(st[res.n_layers], cache[f'blocks.{res.n_layers - 1}.hook_resid_post'], atol=1e-5)


def test_empty_settings_are_exact_noops(hooked):
    _, hf, res = hooked
    x = ids()
    with torch.no_grad():
        plain = hf(x).logits
        with res.set(inject={}, mask=steer_mask(torch.ones_like(x))):
            assert torch.equal(hf(x).logits, plain)
        with res.set(inject={LAYER: torch.zeros(D_MODEL)}, mask=steer_mask(torch.ones_like(x))):
            assert torch.equal(hf(x).logits, plain)


def test_inject_matches_transformerlens(hooked):
    tl, hf, res = hooked
    x = ids()
    off = torch.randn(2, D_MODEL)

    def hook(resid, hook):
        resid = resid.clone()
        resid[:, 1:] += off[:, None]          # every position but the first
        return resid

    with torch.no_grad(), res.set(inject={LAYER: off}, mask=steer_mask(torch.ones_like(x))):
        got = hf(x).logits
    with tl.hooks(fwd_hooks=[(resid_pre(LAYER), hook)]):
        want = tl(x, attention_mask=ones_mask(x))
    assert torch.allclose(got, want, atol=1e-4)


def test_steer_mask_left_padding():
    attn = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    assert steer_mask(attn).tolist() == [[0, 0, 0, 1, 1], [0, 1, 1, 1, 1]]


def test_ablation_removes_direction_from_layer_on(hooked):
    _, hf, res = hooked
    x = ids()
    u = torch.randn(D_MODEL)
    uh = u / u.norm()
    with torch.no_grad(), res.ablated(u, LAYER), res.set(capture=range(res.n_layers + 1)) as st:
        hf(x)
    for k in range(LAYER, res.n_layers + 1):
        assert (st[k] @ uh).abs().max() < 1e-4, k
    assert (st[0] @ uh).abs().max() > 1e-2
    # steering along u at LAYER is then removed entirely
    with torch.no_grad(), res.ablated(u, LAYER):
        base = hf(x).logits
        with res.set(inject={LAYER: 5 * uh}, mask=steer_mask(torch.ones_like(x))):
            assert torch.allclose(hf(x).logits, base, atol=1e-5)


def test_cached_generation_steers_new_tokens(hooked):
    """generate() with a KV cache == greedy decoding by full forwards with the offset on every position but the first."""
    _, hf, res = hooked
    x = ids(3, b=1)
    off = 2.0 * torch.randn(1, D_MODEL)
    with torch.no_grad(), res.set(inject={LAYER: off}, mask=steer_mask(torch.ones_like(x))):
        gen = hf.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=5, do_sample=False,
                          pad_token_id=VOCAB - 1, eos_token_id=None)[0, T:]
    seq = x.clone()
    for _ in range(5):
        with torch.no_grad(), res.set(inject={LAYER: off}, mask=steer_mask(torch.ones_like(seq))):
            nxt = hf(seq).logits[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], 1)
    assert gen.tolist() == seq[0, T:].tolist()


def test_peft_disable_adapter_gives_base():
    from peft import LoraConfig, get_peft_model
    _, hf = tiny_qwen3(seed=2)
    x = ids()
    with torch.no_grad():
        base = hf(x).logits.clone()
    model = get_peft_model(hf, LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj', 'down_proj'],
                                          lora_dropout=0.0))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if 'lora_B' in n:
                p.normal_()
        on = model(x).logits
        with model.disable_adapter():
            off = model(x).logits
    assert not torch.allclose(on, base, atol=1e-3)
    assert torch.allclose(off, base, atol=1e-6)


def test_kl_rows():
    lp = torch.log_softmax(torch.randn(3, 4, VOCAB), -1)
    assert torch.allclose(kl_rows(lp, lp), torch.zeros(3), atol=1e-6)
    lq = torch.log_softmax(torch.randn(3, 4, VOCAB), -1)
    assert (kl_rows(lp, lq) > 0).all()


def test_partial_ablation_from_layer_zero(hooked):
    """beta = 1 is a no-op; beta scales the component at the embeddings; beta = 0 removes it at every layer 0..n."""
    _, hf, res = hooked
    x = ids()
    d = torch.randn(D_MODEL, generator=torch.Generator().manual_seed(3))
    d = d / d.norm()
    with torch.no_grad():
        plain = hf(x).logits
        with res.ablated(d, 0, 1.0):
            assert torch.allclose(hf(x).logits, plain, atol=1e-6)
        emb = hf.get_input_embeddings()(x)
        with res.ablated(d, 0, 0.5), res.set(capture=[0]) as st:
            hf(x)
        assert torch.allclose(st[0] @ d, 0.5 * (emb @ d), atol=1e-5)
        with res.ablated(d, 0, 0.0), res.set(capture=range(res.n_layers + 1)) as st:
            hf(x)
        for k in range(res.n_layers + 1):
            assert (st[k] @ d).abs().max() < 1e-4, k


def test_per_row_multi_layer_inject_equals_single_layer(hooked):
    """train.py --all-layers: rows pushed at different layers in one pass == each row pushed alone at its layer."""
    _, hf, res = hooked
    x = ids(b=2)
    m = steer_mask(torch.ones_like(x))
    off = torch.randn(2, D_MODEL, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        mixed_inject = {0: off * torch.tensor([1.0, 0.0])[:, None], LAYER: off * torch.tensor([0.0, 1.0])[:, None]}
        with res.set(inject=mixed_inject, mask=m):
            mixed = hf(x).logits
        with res.set(inject={0: off}, mask=m):
            row0 = hf(x).logits[0]
        with res.set(inject={LAYER: off}, mask=m):
            row1 = hf(x).logits[1]
    assert torch.allclose(mixed[0], row0, atol=1e-5)
    assert torch.allclose(mixed[1], row1, atol=1e-5)
