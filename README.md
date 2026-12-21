# lm_basins

Geometry of activation plateaus and steering basins in language models, with TransformerLens.
Split out of `activation_plateaus_toy_models` (the LM pipelines `vis_plateaus_lm/` and `steering_basins/`).

## Layout

```
common/                  reusable across experiments (import as `common.<module>`)
  config.py              YAML config + `--set key=value` overrides, device choice
  lm.py                  TransformerLens model loading, tokenization, chat prompt, EOS ids, hook names
  steering.py            steered passes with a reusable KV cache, continuations, greedy decoding
  joint_kl.py            m-token joint KL estimator (prefix tree + Monte-Carlo tail)
  metrics.py             next-token KL, norm ratio, in-plane projection
  last_token.py          last-token forward from a layer, Jacobian norm to the logits
  surfaces.py            flat / slerp-like surfaces through three points, grids on them
  plotting.py            minimal matplotlib style, heat maps, boundaries, arrow fields
  data.py                JSON-lines read / write, Wikipedia articles (data-preparation scripts)
experiments/
  plateau_plane/         argmax tokens, Jacobian norm and KL on a surface through three sentences (GPT-2)
  steering_basins/       steering vectors, basin check, joint-KL and norm-ratio heatmaps (Qwen3-8B)
  steering_vat/          steering-vector adversarial training pilot, en->zh direction (Qwen3-1.7B, LoRA)
  concept_probe/         concept vs suppression: all-layer steering-VAT vs all-layer ablation (Qwen3-1.7B)
tests/                   pytest on a tiny random Qwen3 (CPU, ~1 min)
```

A new experiment is a new folder in `experiments/` with a `config.yaml`, a compute script and a plot script. Scripts
put the project root on `sys.path` and import from `common`. Compute scripts write `.pt` files to `outputs/<experiment>/`
and plot scripts read only those files, so you can plot on a CPU.

**Layer convention.** Layer L is the residual stream *entering* block L (`blocks.L.hook_resid_pre`; 0 = the embeddings,
n_layers = the output of the last block). Models are loaded with `from_pretrained_no_processing`, so this is exactly
HF's `hidden_states[L]`.

## Setup

```bash
uv sync
uv run pytest            # tiny random Qwen3: TransformerLens == HF, joint KL vs exact enumeration, steering scope, ...
```

Models come from the Hugging Face cache. Set `HF_HUB_CACHE=<dir>` to use another cache, and set `HF_HUB_OFFLINE=1` on machines
without internet. All commands run from the project root. `--set key=value` overrides any config entry.

## steering_vat

Pilot of steering-vector adversarial training (research_log.md, 2026-12-09): LoRA on Qwen3-1.7B with the loss
KL(p0(x) ‖ p_θ(h_l + s r̄_l v̂)) + λ KL(p0(x) ‖ p_θ(x)) on M0's own responses (p0 = adapter disabled), then the
steering threshold s50 along v̂, the chat direction ĉ⊥ (⟂ v̂) and v̂ of layer l−4, compared with M0 and the rank-1
baseline M0abl (v̂ projected out of every layer ≥ l); KL8 along a random direction; layer profile ρ_k.
Uses Hugging Face + peft (not TransformerLens); hooks in `experiments/steering_vat/vat.py`, tests in `tests/test_vat.py`.

```bash
python experiments/steering_vat/prepare_data.py --data-dir data/steering_vat                  # once, needs internet
python experiments/steering_vat/eval.py --output-dir outputs/steering_vat/e0                  # E0: layer sweep, M0, M0abl
python experiments/steering_vat/train.py --layer L --s50 S --seed 0 --output-dir outputs/steering_vat/m1_seed0
python experiments/steering_vat/plot.py outputs/steering_vat/e0 outputs/steering_vat/m1_seed* --output-dir outputs/steering_vat/plots
```

## concept_probe

Concept vs suppression (research_log.md, 2026-12-15): is the en->zh direction v̂_14 of Qwen3-1.7B a concept or a
behavior switch? Variants M0, all-layer ablation M_abl^all (and a partial M_abl^all(β) matched to M1_all), a random-
direction ablation, and M1_all (steering-VAT with the push at a random layer per sequence) go through a layer sweep of
the steering threshold and a battery: Chinese grammar Q&A (blind-judged), zh->en and en->zh translation, language naming.
`decide.py` holds the pre-registered decision rules; the full pipeline is in the docstring of `concept.py`.

```bash
python experiments/concept_probe/prepare.py --steering-data data/steering_vat --out-dir data/concept   # once
python experiments/concept_probe/concept.py --vectors <E0>/numeric/vectors_m0.pt --data-dir data/steering_vat \
    --concept-dir data/concept --variants m0 rand --tasks sweep battery --output-dir outputs/concept/e0
python experiments/concept_probe/judge.py prepare --models m0=<dir> abl=<dir> ... --out <dir>/judge
python experiments/concept_probe/report.py --sweeps m0=<dir> ... --batteries m0=<dir> ... --output-dir <dir>
```

## plateau_plane

Three sentences `prefix + " " + word` give three last-token activations at layer L. On a grid over the surface through
them (`flat` plane, or a `spherical` slerp-like surface whose edges from the first anchor are slerp paths with linearly
interpolated norm), every point gets its argmax next token, ‖∂p/∂x‖_F (Jacobian of the whole map from layer L to the
next-token probabilities; Hutchinson estimate, exact with `jacobian_probes=null`), and KL(P_a ‖ P_x) to each anchor a.

```bash
python experiments/plateau_plane/compute.py --set layer=6 surface=flat
python experiments/plateau_plane/plot.py outputs/plateau_plane/gpt2/<file>.pt
```

Follow-ups on the same surface (each has a compute and a plot script):
`layers_*` (trajectories of the grid through the layers, planes through the anchors or random points), `spectrum_*`
(singular value spectra of the start -> layer-l Jacobian at chosen start points, random-init control), `offsurface_*`
(the same spectra at the spectrum start points, at real-token activations, and at points rotated off the anchor span).
`run_models.sh` computes the sensitivity maps for GPT-2, Pythia-160m, Qwen3-0.6B and Llama-3.2-1B on two prompts, and
`run_spectra.sh` the spectra on top of them.

## steering_basins

For the en→zh and refusal steering vectors v (Finlayson et al. 2026), on contexts drawn at random from held-out data:

1. **Steering vectors** at the input of block L: mean zh minus mean en Wikipedia token activation; harmful minus
   harmless activation at the last chat-prompt token.
2. **Basin check.** The circle probe γ(θ) = ‖x‖(x̂ cos θ + u sin θ), with u the tangent of v at x, goes through blocks
   L..L+3, and its speed ‖dη/dθ‖ shows basins separated by barriers. Two steered points on the ray x + αv:
   α* (the paper's adaptive steering, which reaches the target basin θ*) and α_cls (the first α whose greedy
   continuation has the target label). A greedy sweep along the ray gives the behavior labels.
3. **Grid.** On `n_planes` planes of offsets a v + b u_k (u_k random, ⟂ v, ‖u_k‖ = ‖v‖), added at the context positions
   (`scope`), everything is measured right after the context and after each of the first `n_decoded` unsteered greedy
   tokens y_j (teacher-forced, never steered):
   - **joint KL** D_m = KL(P(X_1..X_m | ctx, y_≤j) ‖ P_steered(…)) via the chain rule with exact per-step KL. A
     probability-pruned prefix tree of P gives an exact lower bound (head), and Monte-Carlo samples give an unbiased
     tail with its standard error. Every m' ≤ m comes out of the same pass. `tree_nodes` and `mc_samples` set the accuracy.
   - **norm ratio** log10 R = log10((‖f(h) − f(x)‖ / s_out) / (‖h − x‖ / s_src)), from block L's input to the last block's
     output, with the plane's RMS spreads s removing the overall gain (< 0 contraction, > 0 expansion);
   - **residual shift** arrows: [(f(h) − f(x)) − (h − x)] projected onto (u_k, v) in units of ‖v‖, i.e. how blocks
     L..last move the steered point within the plane relative to the unsteered one;
   - the **greedy label** (en / zh / other by script; refusal / non-refusal by refusal phrases).
4. **Trajectory-difference criterion** (`diff_points`, default both α_cls and α*). From the context steered by α v, the
   greedy tokens z_1..z_J; from the unsteered context, y_1..y_J. At each j, d_j = h_j − x_j is the input of block L at
   the last position of the steered ctx + z_≤j minus that of the unsteered ctx + y_≤j, and cos(d_j, v) is reported
   (d_0 = α v, so cos = 1 at j = 0). On `n_planes` planes x_j + a d_j + b u_k (u_k random ⟂ d_j, ‖u_k‖ = ‖d_j‖),
   placed at that last position only (the prefix ctx + y_≤j is otherwise unsteered; (a, b) = (1, 0) is h_j), the same
   KL / label / norm ratio / residual shift are measured → `*_diff_<point>.png` (rows j, cos(d_j, v) in the row labels)
   and `*_diff_cos.png` (cos(d_j, v) and ‖d_j‖/‖v‖ against j). For j ≥ 1 the steering offset never reaches position
   n−1+j at block L's input, so d_j there comes only from the different tokens z_≤j vs y_≤j.

```bash
python experiments/steering_basins/prepare_data.py                      # once, needs internet
python experiments/steering_basins/run.py --quick                        # short end-to-end test
python experiments/steering_basins/run.py                                # full run (one GPU)
python experiments/steering_basins/plot.py outputs/steering_basins
```

With several GPUs: `--stage vectors` once, then one process per GPU with `--stage basin` and then `--stage grid`
(`--shard i --num-shards n`), then `--stage merge`. The outputs are `vectors.pt`, `contexts.json`,
`<experiment>/<context>/{basin.pt, plane_XX.pt, result.pt, summary.json}`, `summary.json` and `plots/`.
