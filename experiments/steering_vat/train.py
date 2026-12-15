#!/usr/bin/env python3
"""
E1 + E2 of the steering-VAT pilot: LoRA training with the steering offset as the perturbation, then evaluation.

Loss per step, on the response tokens of M0's own greedy responses to English instructions (teacher-forced):
    L = KL(p0(.|x) || p_theta(.|h_l + s rbar_l vhat)) + lam KL(p0(.|x) || p_theta(.|x))
p0 = the same model with the adapter disabled (frozen teacher); rbar_l = mean token norm at layer l of the current
batch (detached, tokens but the first); s ~ U[0, s_hi(t)] per sequence, s_hi rising linearly to
s_hi_factor * s50_M0(v) over warmup_s steps; vhat = unit wiki zh - en mean difference at l, recomputed from the
current model every recompute_v_every steps (logged as cos(vhat_t, vhat_0)).
After training, eval.full_table runs for M1 (directions fixed from M0; v_own = M1's own v at l).
train.push_layers / train.fix_v (concept_probe M1_all, 2026-12-15): see config.yaml; --vectors loads M0's vectors
(E0's vectors_m0.pt) instead of recomputing them; --no-eval skips E2.

    python experiments/steering_vat/train.py --layer 14 --s50 0.4 --seed 0 \
        --data-dir data/steering_vat --output-dir outputs/steering_vat/m1_seed0
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from common.config import get_device, load_config  # noqa: E402
from eval import directions, full_table, load_data, save_run_info, summarize, to_json  # noqa: E402
from vat import (Residual, base_lm, chat, core, eos_ids, greedy, labels_of, layer_stats, load_model,  # noqa: E402
                 model_vectors, no_ctx, read_jsonl, steer_mask, strip_eos, unit)


def build_sequences(tok, prompts, responses):
    """Token ids of prompt + response (up to and including the first EOS) and the prompt length."""
    eos = eos_ids(tok)
    seqs = []
    for p, r in zip(prompts, responses):
        p_ids = tok(p, add_special_tokens=False)['input_ids']
        body = strip_eos(r, eos)
        r_ids = body + r[len(body):len(body) + 1]          # keep the EOS if the response ended
        if len(r_ids) > 0:
            seqs.append((p_ids + r_ids, len(p_ids)))
    return seqs


def collate(batch, pad, device):
    """Right-padded ids/mask and the (row, position) pairs whose logits predict response tokens."""
    T = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), T), pad, dtype=torch.long)
    attn = torch.zeros((len(batch), T), dtype=torch.long)
    rows, cols = [], []
    for i, (seq, p_len) in enumerate(batch):
        ids[i, :len(seq)] = torch.tensor(seq)
        attn[i, :len(seq)] = 1
        for t in range(p_len - 1, len(seq) - 1):
            rows.append(i)
            cols.append(t)
    return ids.to(device), attn.to(device), torch.tensor(rows, device=device), torch.tensor(cols, device=device)


def response_logprobs(model, ids, attn, rows, cols):
    hid = core(model)(input_ids=ids, attention_mask=attn).last_hidden_state[rows, cols]
    return torch.log_softmax(base_lm(model).lm_head(hid).float(), -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=os.path.join(HERE, 'config.yaml'))
    parser.add_argument('--data-dir', default='data/steering_vat')
    parser.add_argument('--output-dir', default='outputs/steering_vat/m1')
    parser.add_argument('--layer', type=int, required=True)
    parser.add_argument('--s50', type=float, required=True, help='s50_M0(v) at --layer, from the E0 summary')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-eval', action='store_true', help='skip the l-specific E2 table (concept_probe evaluates)')
    parser.add_argument('--vectors', default=None, help="M0 vectors file (E0's vectors_m0.pt) instead of recomputing")
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--set', nargs='*', default=[], action='extend', metavar='KEY=VALUE',
                        help='config overrides; repeated --set options add up')
    args = parser.parse_args()
    base = load_config(args.config)
    cfg = load_config(args.config, args.set, extra=base['quick'] if args.quick else None)
    cfg['layer'] = args.layer
    tc = cfg['train']
    save_run_info(args.output_dir, cfg, sys.argv)
    num = os.path.join(args.output_dir, 'numeric')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = get_device()
    model, tok = load_model(cfg['model'], device, cfg['dtype'])
    res = Residual(model)
    data = load_data(args.data_dir, cfg)
    layer, layer_p = args.layer, args.layer - cfg['layer_offset']

    # M0 vectors and on-policy targets (before the adapter exists)
    vec0 = (torch.load(args.vectors, weights_only=False) if args.vectors else
            {k: v.cpu() for k, v in model_vectors(model, tok, res, data).items()})
    v0 = unit(vec0['v'][layer]).to(device)
    prompts = [chat(tok, r['text']) for r in read_jsonl(os.path.join(args.data_dir, 'train_en.jsonl'), tc['n_train'])]
    t0 = time.time()
    responses = greedy(model, tok, res, prompts, tc['resp_tokens'], batch=128)
    seqs = build_sequences(tok, prompts, responses)
    print(f"[train] {len(seqs)} on-policy sequences ({time.time() - t0:.0f} s), "
          f"mean response {np.mean([len(s) - p for s, p in seqs]):.1f} tokens")

    from peft import LoraConfig, get_peft_model
    lc = tc['lora']
    model = get_peft_model(model, LoraConfig(r=lc['r'], lora_alpha=lc['alpha'], target_modules=lc['targets'],
                                             lora_dropout=0.0, bias='none', task_type='CAUSAL_LM'))
    model.eval()                                           # no dropout anywhere; gradients still flow to LoRA
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"[train] LoRA parameters: {sum(p.numel() for p in params) / 1e6:.2f} M")
    opt = torch.optim.AdamW(params, lr=tc['lr'], weight_decay=0.0)
    steps = tc['steps']
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / tc['warmup_lr']) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, max(0, t - tc['warmup_lr']) / max(1, steps - tc['warmup_lr'])))))

    order, pos = np.random.permutation(len(seqs)), 0
    vhat, log, s_max = v0, [], tc['s_hi_factor'] * args.s50
    pl = tc['push_layers']
    push_layers = [layer] if pl is None else list(range(res.n_layers)) if pl == 'all' else list(pl)
    print(f"[train] push layers {push_layers}, s_hi {s_max:.4f}, fix_v {tc['fix_v']}")
    for step in range(steps):
        s_hi = s_max * min(1.0, (step + 1) / tc['warmup_s'])
        rec = {'step': step, 's_hi': s_hi, 'kl_steer': 0.0, 'kl_anchor': 0.0, 'rbar': 0.0}
        for _ in range(tc['grad_accum']):
            if pos + tc['micro_batch'] > len(order):
                order, pos = np.random.permutation(len(seqs)), 0
            batch = [seqs[i] for i in order[pos:pos + tc['micro_batch']]]
            pos += tc['micro_batch']
            ids, attn, rows, cols = collate(batch, tok.pad_token_id, device)
            smask = steer_mask(attn)
            with torch.no_grad(), model.disable_adapter():
                lp0 = response_logprobs(model, ids, attn, rows, cols)
            p0 = lp0.exp()
            # anchor pass (also gives rbar_k of this batch at the push layers)
            with res.set(capture=set(push_layers) | {layer}) as st:
                lp = response_logprobs(model, ids, attn, rows, cols)
                rbars = {k: ((h.detach().float().norm(dim=-1) * smask).sum() / smask.sum()).item()
                         for k, h in st.items()}
            rbar = rbars[layer]
            kl_anchor = (p0 * (lp0 - lp)).sum(-1).mean()
            (tc['lam'] * kl_anchor / tc['grad_accum']).backward()
            del lp, st
            # steered pass: one push layer per sequence (always `layer` unless --all-layers)
            s = torch.rand(len(batch), device=device) * s_hi
            ks = torch.tensor(push_layers)[torch.randint(len(push_layers), (len(batch),))]
            inject = {int(k): ((ks == k).to(device, torch.float32) * s)[:, None] * rbars[int(k)] * vhat[None]
                      for k in ks.unique()}
            with res.set(inject=inject, mask=smask):
                lp = response_logprobs(model, ids, attn, rows, cols)
            kl_steer = (p0 * (lp0 - lp)).sum(-1).mean()
            (kl_steer / tc['grad_accum']).backward()
            del lp, lp0, p0
            rec['kl_steer'] += kl_steer.item() / tc['grad_accum']
            rec['kl_anchor'] += kl_anchor.item() / tc['grad_accum']
            rec['rbar'] += rbar / tc['grad_accum']
        rec['grad_norm'] = torch.nn.utils.clip_grad_norm_(params, tc['grad_clip']).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        rec['lr'] = sched.get_last_lr()[0]

        if (step + 1) % tc['recompute_v_every'] == 0:
            vt = (layer_stats(model, tok, res, data['wiki_zh'], 'tokens')
                  - layer_stats(model, tok, res, data['wiki_en'], 'tokens'))[layer]
            vt = unit(vt).to(device)
            rec['cos_v'] = float(vt @ v0)
            if not tc['fix_v']:
                vhat = vt
        if step + 1 == tc['check_step']:
            pr = [chat(tok, t) for t in data['eval_en'][:16]]
            seq = greedy(model, tok, res, pr, cfg['n_gen'], layer, (args.s50 * rec['rbar'] * v0)[None].expand(len(pr), -1))
            rec['check_zh_rate'] = float(np.mean([l == 'zh' for l in labels_of(tok, seq)]))
        log.append(rec)
        if step % tc['log_every'] == 0 or step == steps - 1 or 'cos_v' in rec or 'check_zh_rate' in rec:
            print('[train] ' + ' '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}'
                                        for k, v in rec.items()), flush=True)
        recent = [r['kl_anchor'] for r in log[-10:]]
        if step >= 50 and np.mean(recent) > tc['abort_anchor_kl']:
            json.dump(log, open(os.path.join(num, 'train_log.json'), 'w'))
            raise SystemExit(f"[train] ABORT: anchor KL {np.mean(recent):.3f} > {tc['abort_anchor_kl']} nats/token")

    json.dump(log, open(os.path.join(num, 'train_log.json'), 'w'))
    model.save_pretrained(os.path.join(num, 'adapter'))
    summ = {'layer': layer, 'seed': args.seed, 's0': args.s50, 's_hi': s_max,
            'final_kl_steer': float(np.mean([r['kl_steer'] for r in log[-20:]])),
            'final_kl_anchor': float(np.mean([r['kl_anchor'] for r in log[-20:]]))}

    if not args.no_eval:  # E2: evaluation of M1
        print('[eval] M1')
        vec1 = {k: v.cpu() for k, v in model_vectors(model, tok, res, data).items()}
        torch.save(vec1, os.path.join(num, 'vectors_m1.pt'))
        torch.save(vec0, os.path.join(num, 'vectors_m0.pt'))
        dirs = directions(vec0, layer, layer_p, cfg['seed'])
        dirs['v_own'] = (layer, unit(vec1['v'][layer]))
        r_m1 = full_table(model, tok, res, cfg, data, dirs, vec1['rbar'], args.s50, variant_ctx=no_ctx,
                          ref_ctx=model.disable_adapter, vec_own=vec1, vec0=vec0)
        r_m1['seed'] = args.seed
        torch.save(r_m1, os.path.join(num, f'eval_m1_seed{args.seed}.pt'))
        summ.update({'m1': summarize(r_m1), 'cos_v_m1_m0': float(unit(vec1['v'][layer]) @ unit(vec0['v'][layer])),
                     'rbar_ratio': float(vec1['rbar'][layer] / vec0['rbar'][layer])})
    with open(os.path.join(num, 'summary.json'), 'w') as f:
        json.dump(to_json(summ), f, indent=1)
    print(json.dumps(to_json(summ), indent=1))


if __name__ == '__main__':
    main()
