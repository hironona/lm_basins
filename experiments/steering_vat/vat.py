"""
Shared code of the steering-VAT pilot (Hugging Face transformers + peft, not TransformerLens, for training speed).

Layer convention as in the rest of the repo: layer k is the residual stream entering decoder layer k (HF
hidden_states[k], TransformerLens blocks.k.hook_resid_pre); k = n_layers is the last layer's output before the final
norm. `Residual` puts one forward pre-hook on every decoder layer and on the final norm, and through it:
    inject  : add an offset at layer k (per row), at the positions of `mask` in full passes and at every new token
              during cached generation (the first real token, an attention sink, is never steered);
    ablate  : project a unit direction out of the residual at every layer >= from_layer (the rank-1 baseline M0abl),
              or with beta > 0 keep a fraction beta of that component (partial ablation M0abl(beta));
    capture : keep the residual at chosen layers.
"""

import json
import os
import sys
from contextlib import contextmanager, nullcontext
from typing import Dict, List, Optional

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'steering_basins'))
from labels import classify  # noqa: E402  (en / zh / other by script)

DTYPES = {'float32': torch.float32, 'bfloat16': torch.bfloat16}


# ---------------------------------------------------------------------------------------------------------- loading

def load_model(name: str, device: str, dtype: str = 'bfloat16'):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=DTYPES[dtype if device != 'cpu' else 'float32'])
    model.to(device).eval().requires_grad_(False)
    return model, tok


def base_lm(model):
    """The *ForCausalLM module (inside a peft wrapper if there is one)."""
    return model.get_base_model() if hasattr(model, 'get_base_model') else model


def core(model):
    """The decoder stack (Qwen3Model): .layers, .norm. Calling it skips the unembedding."""
    return base_lm(model).model


def read_jsonl(path: str, n: Optional[int] = None) -> List[Dict]:
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    rows = rows if n is None else rows[:n]
    assert n is None or len(rows) == n, f"{path} has {len(rows)} rows, need {n}"
    return rows


def chat(tok, text: str) -> str:
    """One user turn plus the assistant generation prompt, thinking disabled (Qwen3)."""
    return tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def encode(tok, texts: List[str], device, max_length: Optional[int] = None):
    """Left-padded batch without special tokens (the chat template already contains them)."""
    kw = dict(truncation=True, max_length=max_length) if max_length else {}
    return tok(texts, return_tensors='pt', padding=True, add_special_tokens=False, **kw).to(device)


def steer_mask(attn: torch.Tensor) -> torch.Tensor:
    """[B, T] attention mask -> float mask of the steered positions: real tokens except the first one of each row."""
    m = attn.float().clone()
    m[torch.arange(len(m)), attn.float().argmax(1)] = 0
    return m


def eos_ids(tok) -> List[int]:
    ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    for name in ('<|im_end|>', '<|endoftext|>'):
        tid = tok.convert_tokens_to_ids(name)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            ids.add(tid)
    return sorted(ids)


# ------------------------------------------------------------------------------------------------------------ hooks

class Residual:
    """Pre-hooks on decoder layers 0..n-1 and the final norm (index n). Settings are changed with `set`/`ablated`."""

    def __init__(self, model):
        c = core(model)
        self.modules = list(c.layers) + [c.norm]
        self.n_layers = len(c.layers)
        self.inject: Dict[int, torch.Tensor] = {}
        self.mask: Optional[torch.Tensor] = None
        self.ablate = None          # (unit direction [D], from_layer, beta)
        self.capture = None         # set of layers or None
        self.store: Dict[int, torch.Tensor] = {}
        self.handles = [m.register_forward_pre_hook(self._hook(k), with_kwargs=True)
                        for k, m in enumerate(self.modules)]

    def _hook(self, k):
        def hook(module, args, kwargs):
            h = args[0] if args else kwargs['hidden_states']
            new = self.apply(k, h)
            if new is h:
                return None
            if args:
                return (new,) + tuple(args[1:]), kwargs
            return args, {**kwargs, 'hidden_states': new}
        return hook

    def apply(self, k: int, h: torch.Tensor) -> torch.Tensor:
        if k in self.inject:
            off = self.inject[k].to(h.device, h.dtype)
            off = (off[None] if off.dim() == 1 else off)[:, None, :]          # [B or 1, 1, D]
            if self.mask is not None and h.shape[1] == self.mask.shape[1]:   # full pass: steered positions only
                off = off * self.mask[:, :, None].to(h.dtype)
            h = h + off                                                        # cached generation step: every row
        if self.ablate is not None and k >= self.ablate[1]:
            u = self.ablate[0].to(h.device, torch.float32)
            hf = h.float()
            h = (hf - (1.0 - self.ablate[2]) * (hf @ u)[..., None] * u).to(h.dtype)
        if self.capture is not None and k in self.capture:
            self.store[k] = h if h.requires_grad else h.detach()
        return h

    @contextmanager
    def set(self, inject: Optional[Dict[int, torch.Tensor]] = None, mask: Optional[torch.Tensor] = None,
            capture=None):
        old = (self.inject, self.mask, self.capture)
        self.inject, self.mask, self.capture = inject or {}, mask, (set(capture) if capture is not None else None)
        self.store = {}
        try:
            yield self.store
        finally:
            self.inject, self.mask, self.capture = old

    @contextmanager
    def ablated(self, direction: Optional[torch.Tensor], from_layer: int, beta: float = 0.0):
        """
        h <- h - (1 - beta) <h, d> d at every layer >= from_layer (d = direction normalized here): beta = 0 projects d
        out (M0abl), beta = 1 changes nothing; None = no-op.
        """
        old = self.ablate
        if direction is not None:   # on the model's device once, not at every hook call
            direction = direction.to(next(self.modules[-1].parameters()).device, torch.float32)
        self.ablate = None if direction is None else (direction / direction.norm(), from_layer, float(beta))
        try:
            yield
        finally:
            self.ablate = old

    def remove(self):
        for h in self.handles:
            h.remove()


# --------------------------------------------------------------------------------------------- vectors and norms

@torch.no_grad()
def layer_stats(model, tok, res: Residual, texts: List[str], mode: str, batch: int = 16, max_length: int = 128):
    """
    Per layer k = 0..n over `texts` (raw strings, already chat-formatted if needed), float32:
        mode 'tokens': mean over texts of the per-text mean activation over real tokens but the first   -> [n+1, D]
        mode 'last'  : mean over texts of the activation at the last token                              -> [n+1, D]
        mode 'norm'  : mean token norm over all real tokens but the first of all texts (rbar_k)         -> [n+1]
    """
    layers = range(res.n_layers + 1)
    acc, count = None, 0.0
    dev = next(model.parameters()).device
    for start in range(0, len(texts), batch):
        enc = encode(tok, texts[start:start + batch], dev, max_length)
        with res.set(capture=layers) as st:
            core(model)(**enc)
        hs = torch.stack([st[k] for k in layers]).float()                     # [n+1, B, T, D]
        m = steer_mask(enc['attention_mask'])                                  # [B, T]
        if mode == 'tokens':
            per_text = (hs * m[None, :, :, None]).sum(2) / m.sum(1)[None, :, None].clamp_min(1)
            val, cnt = per_text.sum(1), m.shape[0]
        elif mode == 'last':
            val, cnt = hs[:, :, -1].sum(1), m.shape[0]
        elif mode == 'norm':
            val, cnt = (hs.norm(dim=-1) * m[None]).sum((1, 2)), m.sum().item()
        else:
            raise ValueError(mode)
        acc = val if acc is None else acc + val
        count += cnt
    return acc / count


def model_vectors(model, tok, res, data: Dict, max_length: int = 128) -> Dict[str, torch.Tensor]:
    """v_k (wiki zh - en token means), c_k (paired chat prompts, last token zh - en), rbar_k (eval English prompts)."""
    return {
        'v': (layer_stats(model, tok, res, data['wiki_zh'], 'tokens', max_length=max_length)
              - layer_stats(model, tok, res, data['wiki_en'], 'tokens', max_length=max_length)),
        'c': (layer_stats(model, tok, res, [chat(tok, p['zh']) for p in data['pairs_c']], 'last')
              - layer_stats(model, tok, res, [chat(tok, p['en']) for p in data['pairs_c']], 'last')),
        'rbar': layer_stats(model, tok, res, [chat(tok, t) for t in data['eval_en']], 'norm'),
    }


# ---------------------------------------------------------------------------------------- generation, labels, KL

@torch.no_grad()
def greedy(model, tok, res: Residual, prompts: List[str], n_new: int, inject_layer: Optional[int] = None,
           offsets: Optional[torch.Tensor] = None, batch: int = 256) -> List[List[int]]:
    """Greedy continuations of chat-formatted `prompts`, optionally with per-row offsets [N, D] at `inject_layer`."""
    dev = next(model.parameters()).device
    out = []
    for start in range(0, len(prompts), batch):
        enc = encode(tok, prompts[start:start + batch], dev)
        inject = None if offsets is None else {inject_layer: offsets[start:start + batch].to(dev)}
        with res.set(inject=inject, mask=steer_mask(enc['attention_mask'])):
            gen = model.generate(**enc, max_new_tokens=n_new, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id, eos_token_id=eos_ids(tok))
        out += gen[:, enc['input_ids'].shape[1]:].tolist()
    return out


def strip_eos(ids: List[int], eos: List[int]) -> List[int]:
    for i, t in enumerate(ids):
        if t in eos:
            return ids[:i]
    return ids


def labels_of(tok, seqs: List[List[int]]) -> List[str]:
    eos = eos_ids(tok)
    return [classify(tok.decode(strip_eos(s, eos), skip_special_tokens=True), 'language') for s in seqs]


def teacher_forced_logprobs(model, tok, res: Residual, prompts: List[str], conts: List[List[int]], n_pos: int,
                            inject_layer: Optional[int] = None, offsets: Optional[torch.Tensor] = None,
                            batch: int = 128) -> torch.Tensor:
    """
    log p(. | prompt, cont_<j) for j = 1..n_pos [N, n_pos, V] (float32), continuations cut / padded to n_pos tokens,
    with optional per-row offsets at all steered positions (prompt and continuation).
    """
    dev = next(model.parameters()).device
    lm = base_lm(model)
    pad = tok.pad_token_id
    out = []
    for start in range(0, len(prompts), batch):
        enc = encode(tok, prompts[start:start + batch], dev)
        y = torch.tensor([(c[:n_pos] + [pad] * n_pos)[:n_pos] for c in conts[start:start + batch]], device=dev)
        ids = torch.cat([enc['input_ids'], y], 1)
        attn = torch.cat([enc['attention_mask'], torch.ones_like(y)], 1)
        inject = None if offsets is None else {inject_layer: offsets[start:start + batch].to(dev)}
        t0 = enc['input_ids'].shape[1] - 1
        with torch.no_grad(), res.set(inject=inject, mask=steer_mask(attn)):
            hid = core(model)(input_ids=ids, attention_mask=attn).last_hidden_state[:, t0:t0 + n_pos]
            out.append(torch.log_softmax(lm.lm_head(hid).float(), -1).cpu())
    return torch.cat(out)


def kl_rows(ref_logp: torch.Tensor, logp: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    """sum_j KL(p_ref || p) over positions j for [N, J, V] log-probs -> [N] (positions with valid = 0 skipped)."""
    kl = (ref_logp.exp() * (ref_logp - logp)).sum(-1)
    if valid is not None:
        kl = kl * valid
    return kl.sum(-1)


def valid_positions(tok, conts: List[List[int]], n_pos: int) -> torch.Tensor:
    """[N, n_pos] 1 up to and including the first EOS of each continuation."""
    eos = eos_ids(tok)
    v = torch.zeros(len(conts), n_pos)
    for i, c in enumerate(conts):
        n = len(strip_eos(c[:n_pos], eos))
        v[i, :min(n + 1, n_pos)] = 1
    return v


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm()


def no_ctx():
    return nullcontext()
