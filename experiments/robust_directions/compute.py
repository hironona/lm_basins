#!/usr/bin/env python3
"""
To which directions is an LM robust? For natural contexts x_1:n with their corpus next token y, perturb the last-token
activation x at layer L along rays x + t u and record how the next-token distribution f(.|x + t u) changes.

Directions u per context (rays.py): meaningless (isotropic or covariance-matched Gaussian), natural (differences of real
activations or attention outputs, the context's own last attention output), towards another activation, and targeted
(e_y; +-grad S(x); r*(c) = argmax / argmin of S(x + r) on the sphere ||r|| = c; flip_min = the smallest r that changes
whether y is the argmax).

Stored per ray and step t (arrays [N contexts, D directions, S steps]):
    kl          KL(f(.|x) || f(.|x + t u)), nats
    dlogp       log f(y|x + t u) - log f(y|x)
    dlogit      change of the centred logit of y, z_y - mean_v z_v
    direct      the part of dlogit carried by the skip connection alone (frozen final LayerNorm scale)
    speed       ||o(t_s) - o(t_{s-1})|| / (t_s - t_{s-1}), o = ln_final output
    flipped     argmax differs from the clean one
    kl_lin      [.., S_lin] KL if the logits were linear in t with their true slope at t = 0 (softmax-only null model)

Run from the project root (one .pt file per start layer; plot.py needs no model):
    python experiments/robust_directions/compute.py [--set model=Qwen/Qwen3-0.6B n_contexts=16]
"""

import argparse
import json
import os
import subprocess
import sys
import time

import torch
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from common.config import get_device, load_config  # noqa: E402
from common.last_token import LastTokenMap  # noqa: E402
from common.lm import encode, load_model, ones_mask, resid_pre  # noqa: E402
from rays import (kl_from, nearest_boundary, point, sampled_directions, sphere_ascent, unembed_gradient,  # noqa: E402
                  unit)

BANK_PER_WINDOW = 4  # bank positions per text window


def start_layers(setting, n_layers):
    layers = sorted({1, n_layers // 4, n_layers // 2, 3 * n_layers // 4}) if setting == 'auto' else list(setting)
    assert all(1 <= k < n_layers for k in layers), f'start layers must be in 1..{n_layers - 1}: {layers}'
    return layers


def text_windows(model, path, length, rng):
    """One random window of `length` tokens from every long enough document, in random order -> [W, length]."""
    with open(path, encoding='utf-8') as f:
        docs = [encode(model, json.loads(line)['text']).cpu() for line in f]
    docs = [d for d in docs if len(d) >= length]
    starts = [int(torch.randint(len(d) - length + 1, (1,), generator=rng)) for d in docs]
    windows = torch.stack([d[s:s + length] for d, s in zip(docs, starts)])
    return windows[torch.randperm(len(windows), generator=rng)]


@torch.no_grad()
def clean_pass(model, windows, pos, layers):
    """Windows [B, T], positions pos [B, P] -> residuals and last attention outputs {layer: [B, P, d]}, logits [B, P, V]."""
    attn = {k: f'blocks.{k - 1}.hook_attn_out' for k in layers}
    final = f'blocks.{model.cfg.n_layers - 1}.hook_resid_post'
    names = {*attn.values(), *(resid_pre(k) for k in layers), final}
    _, cache = model.run_with_cache(windows, names_filter=lambda n: n in names, attention_mask=ones_mask(windows),
                                    return_type=None)
    row = torch.arange(len(windows), device=windows.device)[:, None]
    acts = {k: cache[resid_pre(k)][row, pos] for k in layers}
    attn = {k: cache[name][row, pos] for k, name in attn.items()}
    logits = model.unembed(model.ln_final(cache[final][row, pos]))
    return acts, attn, logits


def sample(model, config, layers, rng):
    """
    Contexts: one position per window, n/2 where the corpus token y is the argmax and n/2 where it is not (the first
    that come up in the random window order). Bank: positions of the windows after the last one used for contexts.
    """
    t_max, lo = config['max_context'], config['min_context'] - 1
    windows = text_windows(model, config['data'], t_max + 1, rng)
    quota = {True: (config['n_contexts'] + 1) // 2, False: config['n_contexts'] // 2}
    contexts, used = [], 0
    while any(quota.values()):
        assert used < len(windows), 'not enough text for the contexts: run prepare_data.py with more --n-docs'
        batch = windows[used:used + 16].to(model.cfg.device)
        pos = torch.randint(lo, t_max, (len(batch), 1), generator=rng).to(batch.device)
        acts, attn, logits = clean_pass(model, batch, pos, layers)
        for b, p in enumerate(pos[:, 0].tolist()):
            y, z = int(batch[b, p + 1]), logits[b, 0]
            top1 = int(z.argmax()) == y
            if quota[top1]:
                quota[top1] -= 1
                contexts.append({'tokens': batch[b, :p + 1], 'y': y, 'top1': top1, 'rank': int((z > z[y]).sum()) + 1,
                                 'x': {k: acts[k][b, 0] for k in layers}, 'attn': {k: attn[k][b, 0] for k in layers}})
        used += len(batch)
    rest = windows[used:used + -(-config['bank_size'] // BANK_PER_WINDOW)]
    assert len(rest) * BANK_PER_WINDOW >= config['bank_size'], 'not enough text for the bank: use more --n-docs'
    bank = {'acts': {k: [] for k in layers}, 'attn': {k: [] for k in layers}}
    for batch in rest.split(16):
        pos = torch.stack([lo + torch.randperm(t_max - lo, generator=rng)[:BANK_PER_WINDOW] for _ in batch])
        acts, attn, _ = clean_pass(model, batch.to(model.cfg.device), pos.to(model.cfg.device), layers)
        for k in layers:
            bank['acts'][k].append(acts[k].flatten(0, 1))
            bank['attn'][k].append(attn[k].flatten(0, 1))
    return contexts, {name: {k: torch.cat(v) for k, v in per.items()} for name, per in bank.items()}


def targeted_directions(f, x, y, top1, layer, e_y, scale, config, rng):
    """e_y, +-grad S(x), r*(c) for every radius and sign, flip_min -> {kind: [1, d]}, diagnostics of the ascent."""
    cfg = config['ascent']

    def score(p):
        z = f.logits(p, layer)
        return z[:, y] if cfg['objective'] == 'logit' else torch.log_softmax(z, dim=-1)[:, y]

    leaf = x[None].clone().requires_grad_(True)
    s_x = score(leaf)
    grad = unit(torch.autograd.grad(s_x.sum(), leaf)[0])
    out = {'unembed': unit(e_y[None]), 'grad_up': grad, 'grad_down': -grad}
    # One row per (sign, radius, start); starts: the signed gradient and one random direction
    signs = torch.tensor([1., -1.]).repeat_interleave(2 * len(cfg['radii'])).to(x)
    radii = torch.tensor(cfg['radii'], dtype=x.dtype).repeat_interleave(2).repeat(2).to(x) * scale
    u0 = signs[:, None] * grad.expand(len(signs), -1).clone()
    u0[1::2] = unit(torch.randn(len(signs) // 2, x.shape[0], generator=rng).to(x))
    u, value, cos = sphere_ascent(lambda p: signs * score(p), x, u0, radii, cfg['steps'], cfg['step_size'],
                                  config['geometry'])
    info = {}
    for i in range(0, len(signs), 2):
        best = i + int(value[i + 1] > value[i])
        kind = f"opt_{'up' if signs[i] > 0 else 'down'}@{cfg['radii'][(i // 2) % len(cfg['radii'])]:g}"
        out[kind] = u[best][None]
        info[kind] = {'gain': (value[best] - signs[i] * s_x[0]).item(), 'stationarity': cos[best].item(),
                      'cos_starts': (u[i] @ u[i + 1]).item(), 'gain_starts': (value[i] - value[i + 1]).item()}

    def margin(p):  # >= 0 once y has become the argmax (y != argmax at x) or lost it (y = argmax at x)
        z = f.logits(p, layer)
        m = z[:, y] - torch.cat([z[:, :y], z[:, y + 1:]], dim=1).amax(1)
        return -m if top1 else m

    u, distance = nearest_boundary(margin, x, torch.randn(1, x.shape[0], generator=rng).to(x), 0.3 * scale, cfg['steps'],
                                   cfg['step_size'], config['geometry'])
    out['flip_min'] = u[distance.argmin()][None]
    return out, info


@torch.no_grad()
def trace(f, x, u, layer, y, e_y, t, t_lin, geometry, batch_size):
    """Rays from x [d] along u [D, d] at distances t [S] -> {name: [D, S]}, and kl_lin at t_lin [D, S_lin]."""
    n_dirs, n_steps = len(u), len(t)
    o_x = f.normed(x[None], layer)
    z_x = f.model.unembed(o_x[:, None])[0, 0]
    log_p, top = torch.log_softmax(z_x, dim=-1), int(z_x.argmax())
    out = {k: [] for k in ('kl', 'dlogp', 'dlogit', 'direct', 'speed', 'flipped')}
    per_batch = max(1, batch_size // n_steps)  # whole rays per batch
    for chunk in u.split(per_batch):
        b = len(chunk)
        p = point(x, chunk.repeat_interleave(n_steps, 0), t.repeat(b), geometry)
        o = f.normed(p, layer)
        z = f.model.unembed(o[:, None])[:, 0]
        steps = torch.cat([o_x.expand(b, 1, -1), o.reshape(b, n_steps, -1)], dim=1)
        out['kl'].append(kl_from(log_p, z).reshape(b, n_steps))
        out['dlogp'].append((torch.log_softmax(z, dim=-1)[:, y] - log_p[y]).reshape(b, n_steps))
        out['dlogit'].append((z[:, y] - z.mean(-1) - (z_x[y] - z_x.mean())).reshape(b, n_steps))
        out['direct'].append(((p - x) @ e_y).reshape(b, n_steps))
        out['speed'].append(steps.diff(dim=1).norm(dim=-1) / torch.diff(t, prepend=t.new_zeros(1)))
        out['flipped'].append((z.argmax(-1) != top).reshape(b, n_steps))
    out = {k: torch.cat(v) for k, v in out.items()}

    slope = []  # dz/dt at t = 0
    for chunk in u.split(batch_size):
        zero = torch.zeros(len(chunk)).to(x)
        slope.append(torch.func.jvp(lambda s: f.logits(point(x, chunk, s, geometry), layer),  # noqa: B023
                                    (zero,), (torch.ones_like(zero),))[1])
    slope = torch.cat(slope)
    out['kl_lin'] = torch.stack([kl_from(log_p, z_x + s * slope) for s in t_lin], dim=1)
    return out, log_p


def run_layer(model, maps, contexts, bank, layer, config, rng):
    acts, attn = bank['acts'][layer], bank['attn'][layer]
    scale = attn.norm(dim=-1).mean()  # E||Att||, the note's reference size for r
    distance = (acts - acts.roll(1, 0)).norm(dim=-1).median()  # between two real activations
    length = config['t_max'] * distance
    t = length * (torch.arange(1, config['n_steps'] + 1) / config['n_steps']).pow(2).to(acts)
    t_lin = length * torch.logspace(-3, 2, 61).to(acts)
    centred = {'acts': acts - acts.mean(0), 'attn': attn - attn.mean(0)}
    print(f"layer {layer}: E||Att|| = {scale:.1f}, median ||x|| = {acts.norm(dim=-1).median():.1f}, "
          f"median ||x' - x''|| = {distance:.1f}, rays up to {length / scale:.1f} E||Att||")

    rows, kinds = [], None
    for f, ctx in zip(tqdm(maps, desc=f'layer {layer}'), contexts):
        x, y = ctx['x'][layer], ctx['y']
        with torch.no_grad():
            e_y = unembed_gradient(model, f.final(x[None], layer)[0], torch.tensor([y]).to(x.device))[0]
        dirs = sampled_directions(x, acts, attn, config['n_draws'], rng)
        own = unit(ctx['attn'][layer])[None]
        dirs.update({'attn_own': own, 'attn_own_neg': -own})
        targeted, info = targeted_directions(f, x, y, ctx['top1'], layer, e_y, scale, config, rng)
        dirs.update(targeted)
        u = torch.cat(list(dirs.values()))
        kinds = [kind for kind, v in dirs.items() for _ in range(len(v))]
        row, log_p = trace(f, x, u, layer, y, e_y, t, t_lin, config['geometry'], config['batch_size'])
        row.update(u=u, x=x, e_y=e_y, p_y=log_p[y].exp(), entropy=-(log_p.exp() * log_p).sum())
        # Variance of the bank along u relative to an average direction (1 = isotropic; << 1 = off the data's subspace)
        row.update({f'natural_{name}': (c @ u.T).pow(2).mean(0) / c.pow(2).mean() for name, c in centred.items()})
        row.update({f'ascent_{key}': torch.tensor([info[k][key] for k in info]) for key in next(iter(info.values()))})
        rows.append({k: v.cpu() for k, v in row.items()})
    return {'layer': layer, 'kinds': kinds, 'opt_kinds': list(info), 't': t.cpu(), 't_lin': t_lin.cpu(),
            'attn_norm': scale.item(), 'distance': distance.item(), 'x_norm': acts.norm(dim=-1).median().item(),
            **{k: torch.stack([r[k] for r in rows]) for k in rows[0]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=os.path.join(HERE, 'config.yaml'))
    parser.add_argument('--output-dir', default='outputs/robust_directions')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='config overrides')
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    assert config['ascent']['objective'] in ('logp', 'logit')

    torch.manual_seed(config['seed'])
    rng = torch.Generator().manual_seed(config['seed'])
    model = load_model(config['model'], get_device())
    layers = start_layers(config['layers'], model.cfg.n_layers)
    contexts, bank = sample(model, config, layers, rng)
    maps = [LastTokenMap(model, c['tokens']) for c in contexts]
    for f, c in zip(maps[:4], contexts):  # the cached last-token map reproduces the model
        full = model(c['tokens'][None], attention_mask=ones_mask(c['tokens'][None]))[0, -1]
        for k in layers:
            err = (f.logits(c['x'][k][None], k)[0] - full).abs().max().item()
            assert err < 1e-3 * max(1.0, full.abs().max().item()), f'layer {k}: cached map differs by {err}'

    def text(ids):
        return model.to_string(ids)

    info = [{'context': text(c['tokens']), 'y': text([c['y']]), 'y_id': c['y'], 'top1': c['top1'], 'rank': c['rank']}
            for c in contexts]
    print(f"{config['model']}: {len(contexts)} contexts, layers {layers}. Five of them (context tail → y, rank of y):")
    for i in torch.randperm(len(info), generator=rng)[:5].tolist():
        print(f"  …{info[i]['context'][-60:]!r} → {info[i]['y']!r} ({info[i]['rank']})")
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, cwd=HERE)

    out_dir = os.path.join(args.output_dir, config['model'], config['geometry'] + '_' + config['ascent']['objective'])
    os.makedirs(out_dir, exist_ok=True)
    for layer in layers:
        start = time.time()
        data = run_layer(model, maps, contexts, bank, layer, config, rng)
        data.update(config=config, contexts=info, commit=commit.stdout.strip(), command=' '.join(sys.argv))
        path = os.path.join(out_dir, f'layer{layer:02d}.pt')
        torch.save(data, path)
        print(f'saved {path} ({time.time() - start:.0f}s)')


if __name__ == '__main__':
    main()
