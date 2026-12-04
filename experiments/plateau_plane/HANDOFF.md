# plateau_plane follow-ups: methods, findings, open questions (handoff, 2026-12-04)

Summary of the 2026-11-27 .. 11-30 exploration on the plateau_plane pipeline, written so that a new session (e.g. on
the Saion cluster) can continue without the original conversation. The dated, detailed record is `research_log.md`
(root); the one-paragraph claims are in `highlights.md`. Code state: commit `efad6d5` on `main`.

## 0. How this work is run

- Research process: the nanda-interp-research skill. The user owns hypotheses and predictions (Claude acts as mentor:
  proposes plans, asks for predictions before running, flags boring explanations, marks post-hoc interpretations).
  Every batch gets a written plan approved by the user before running; plots are minimal.
- All code, comments, logs and figures in English. Chat with the user is in Japanese.
- Every result goes to `research_log.md` (plan entry, then result entry: question, prediction, command + commit,
  result, prediction vs outcome, concerns, next) and the strongest claims to `highlights.md`.
- Plots (`*.png`) and data (`*.pt`) under `outputs/` are gitignored. The PNGs were copied to the root checkout's
  `outputs/`; the `.pt` files (~47 MB) exist only in the local worktree
  `.claude/worktrees/plateau-plane-anchor-robustness-d94ff4/outputs/`. On a new machine, re-run (section 6) or copy them.

## 1. Setup shared by all experiments

- **Anchors.** Three sentences `prefix + " " + word` (each word one token). The anchor is the last-token residual at the
  start layer L (`blocks.L.hook_resid_pre`; 0 = embeddings, n_layers = last block output). All runs used **L = 0**.
- **Surface.** `spherical`: a slerp-like 2D surface through the three anchors (edges from the first anchor are slerp
  paths with linearly interpolated norm); `flat`: the affine plane. All runs used `spherical`. Grid of R x R points,
  margin 0.5 of the anchors' bounding box.
- **Last-token forward** (`common/last_token.py`): a grid point replaces the last-token activation at layer L; the
  context positions' layer-k activations are cached from the anchor sentence, so the map x -> logits is a function of
  the last position only. `anchor_activations` asserts this reproduces the full model.
- **Prompts.** "The house is" + [big, large, in]; "I hate" + [politics, political, myself]. No BOS token (pipeline
  default; an open concern).
- **Models.** gpt2 (d 768), pythia-160m (768), Qwen/Qwen3-0.6B (1024), meta-llama/Llama-3.2-1B (2048, gated on HF,
  license accepted with the user's account). TransformerLens `from_pretrained_no_processing`.
- **Argmax zones.** The start grid's argmax next token; zones = the anchors' tokens (three largest regions if they share
  one). Used as the proxy for a "plateau".

Zone tokens observed: gpt2 house ' enough' (big) / ' and' (large) / ' the' (in); gpt2 hate '.' / ' correctness' / ' for';
qwen house ',' / ' and' / ' the'; qwen hate ',' / ' parties' / '.'.

## 2. Experiments, methods and findings

### 2.1 Anchor robustness of residual-shift arrows (`arrows_compute.py`, `arrows_plot.py`)

Question: does an anchor look like a center of attraction because of the model or because of the arrow definition?

Method. arrow_a(h) = P_h[ Δ(h) − Δ(a) ], Δ = f − id, f = blocks L..last at the last position, P_h = projection onto the
surface's 2D tangent at h (steering_basins definition). gpt2, house prompt, 100x100 grid, one forward pass stores Δ(h)
for every point; 16 fields: 3 sentence anchors, 3 random anchors per zone, 3 uniform anchors, 1 anchor-free (grid-mean Δ).
Scores: global (all grid) and local (within 0.15 rad) mean cos(arrow_a(h), a − h); pairwise field agreement.

User prediction: O1 (sentence activations are the attractors) 0.3, O2 (random points also look attracting) 0.7.

Findings.
- Fields depend strongly on the anchor (mean pairwise cos 0.35; the constant offset P(Δ(a) − Δ(a')) is ~1.1x the median
  arrow). Global attraction score is not diagnostic (inside the random-target null in every field).
- Local score: sentence big/large +0.29, in −0.01; random anchors in ' enough'/' and' zones +0.10..+0.42 (as sink-like as
  the sentence anchors); in ' the' ≈ 0; uniform anchors near boundaries −0.44..−0.55 (sources).
- Random-anchor fields do not point to the sentence activations. O1 not supported; O2 partly.
- Post-hoc: near a, arrow_a(h) ≈ P J_Δ(a)(h − a), so every anchor is a fixed point by construction and sink/source is set
  by the local in-plane Jacobian. Only ~15% of |Δ(h) − Δ(a)| lies in the surface's 3D span.
- Caveats: 3 anchors/zone, one prompt/layer, local radius chosen after seeing the figure.

### 2.2 Layer-stack trajectories (`layers_compute.py`, `layers_plot.py`)

Question (anchor-free): do the points of a zone converge through the layers (attractor basin)?

Method. 50x50 start grid pushed through all layers; at each layer every point is projected onto the flat plane through
three reference points of that layer: **anchor planes** (the anchors' own trajectories) and **control planes** (three
random grid points, one per zone, seed 0). Plane coordinates are divided by the reference triangle's size (RMS of its
side lengths). Also: plane-free ambient RMS spread of each zone, zone/total spread, fraction of the cloud's variance in
the plane. Figures: 3D stack of semi-transparent layer planes with trajectories colored by start zone (`*_stack3d.png`),
2D small multiples (`*_planes.png`), per-layer spreads (`*_spread.png`). Shown layers: `show: auto` = 5 evenly spaced.

User hypotheses: H1 every plateau is an attractor basin (0.50); H2a two regions across a sensitive boundary converge to
one point (0.10); H2b some region keeps a uniform spread (0.40).

Findings (gpt2 house; in-plane principal spreads / triangle, layer 0 -> 11).
- ' the' contracts to near a point by layer 3 (major 0.49 -> 0.07). ' enough' and ' and' collapse onto a **line**
  (minor axis 6-13x smaller, major only 2-2.6x), and at late layers both lie on one shared curve through big and large.
- Control planes give the same picture, so it is not an artifact of choosing anchors as references.
- Ambient zone/total spread halves (0.52-0.69 -> 0.26-0.38 at layer 11); every metric re-expands at layer 12
  (pre-ln_final). The cloud keeps 76-98% of its variance in the anchor plane.
- Outcome: E3 (all to one point) did not happen (against H2a); E1 only for ' the'; collapse onto a 1D set was not among
  the prepared outcomes. The user then counted convergence onto a line as an attractor basin, and noted that ' enough'
  and ' and' share one stable region (only a decision boundary between them, no sensitive boundary).
- Other models (GPT-2 + Qwen3, both prompts): GPT-2 "I hate" zones flow into their anchors' corners by layer 3; Qwen3
  anchor zones gather near their anchors but the sheet is torn and scattered at mid layers.

**H3** (user): points inside a stable region are compressed into a lower-dimensional set. First operationalized as
ambient PCA k90 (#PCs for 90% variance) of each zone per layer: k90 mostly *grew* (Qwen3 2-3 -> 4-16). This metric was
judged invalid post-hoc: the start set is a smooth 2D sheet, whose intrinsic dimension cannot exceed 2; PCA dimension
measures bending/extent. It was removed from the code in the 2026-11-30 cleanup. Plane-free compression moved to 2.4.

### 2.3 Sensitivity maps (`compute.py`, `plot.py`, `run_models.sh`)

Method. Sensitivity = ‖∂p/∂x‖_F, the Frobenius norm of the Jacobian of the **whole map** from the layer-L last-token
activation to the next-token **probabilities** (the logit version was deleted). `prob_jacobian_norm` in
`common/last_token.py`: Hutchinson estimator with Rademacher probes z, ‖J‖_F² = E‖Jz‖², via `torch.func.jvp`
(forward mode); `jacobian_probes: null` gives the exact value (sum over the d basis tangents). Tests in
`tests/test_last_token.py` (exact == jacrev; 4096 probes within 5%).
Validation, 32 probes vs exact: median |log10 error| 0.032 (GPT-2), 0.042 (Pythia), 0.034 (Qwen3); Spearman 0.97 / 0.91 /
1.00. Runs used 16 probes (expected error ~0.045 in log10, visible as pixel speckle) and resolutions 64 (GPT-2, Pythia),
44 (Qwen3), 36 (Llama), to stay < 10 min per run on a laptop CPU.

Findings (visual, post-hoc).
- "The house is": in GPT-2, Qwen3 and Llama, big and large sit in one low-sensitivity basin that contains a
  low-sensitivity argmax boundary; a dark (high) band separates it from the ' the' region. Pythia is almost entirely
  high-sensitivity.
- "I hate": the politics basin is low-sensitivity in all four models; political sits behind a sensitive boundary in
  GPT-2, Qwen3 and Llama.
- Qwen3 / Llama / Pythia grids reach ~2 rad from the first anchor; their far edges show fragmented, high-sensitivity
  checkerboard argmax boundaries.

### 2.4 Plane-free compression: Jacobian spectra (`spectrum_compute.py`, `spectrum_plot.py`, `run_spectra.sh`)

Idea (user): by continuity a small d-dim sphere of radius r around a start point maps to a small set at the last layer;
count how many directions survive. Its r -> 0 limit is the SVD of J_l = ∂h_l/∂x₀: the sphere maps to an ellipsoid with
semi-axes r·s_i.

Method.
- Points per run: the 3 anchors + 6 low-sensitivity + 6 high-sensitivity grid points (random within the bottom / top
  20% of the map; 5 + 5 for Llama). Random-init control (GPT-2, Pythia): weights N(0, 0.02), LN gains 1, biases 0;
  anchors + 12 random grid points.
- Exact J_l for every layer l and for J_LN = ∂ ln_final(h_L)/∂x₀, by forward mode over d basis tangents (chunk 256).
- Metrics on singular values s_i: PR = (Σs²)²/Σs⁴ (scale-free), k90; normalized gain γ_i = s_i ‖x₀‖ / ‖f(x₀)‖ (f = LN
  output); n_keep = #{γ ≥ 1}, n_tenth = #{γ ≥ 0.1}, n_band = #{0.1 ≤ γ < 1}.
- Finite-r check (the user's sphere): gain ‖h_L(x₀ + r u) − h_L(x₀)‖ / r along right singular vectors (10 log-spaced i)
  and 8 random directions, r ∈ {0.01, 0.03, 0.1, 0.3, 1} × start anchor-triangle size, both signs.
- Uniform-gain control for the low/high comparison: c = median over i ∈ [10, d/4] of
  median_high(γ_i) / median_low(γ_i); "high predicted from low × c" = band counts of each low spectrum scaled by c.
- Sanity: forward-mode Jacobians == jacrev on tiny Qwen3; finite-r gain at r = 0.01 equals s_i within 1-12% for i ≤ d/10.

Findings (ln_final output, medians).

| run | d | n_tenth low / high / anchors | n_band low / high | c | high pred. n_band | rand-init n_tenth |
|---|---|---|---|---|---|---|
| gpt2 house | 768 | 4 / 8 / 7 | 4 / 7 | 2.25 | 6 | 316 |
| gpt2 hate | 768 | 10 / 18 / 10 | 10 / 16 | 1.25 | 11 | 323 |
| pythia house | 768 | 11 / 48 / 10 | 11 / 46 | 2.12 | 44 | 477 |
| pythia hate | 768 | 30 / 109 / 27 | 30 / 108 | 1.99 | 111 | 476 |
| qwen house | 1024 | 108 / 198 / 116 | 99 / 108 | 6.31 | 124 | – |
| qwen hate | 1024 | 126 / 179 / 124 | 114 / 120 | 3.31 | 111 | – |
| llama house | 2048 | 116 / 232 / 116 | 112 / 203 | 2.93 | 202 | – |
| llama hate | 2048 | 171 / 373 / 167 | 160 / 239 | 5.53 | 277 | – |

- **Trained models compress; random init does not.** Trained GPT-2/Pythia keep 4-109 of 768 directions above γ = 0.1,
  random init 316-477 (PR of J_LN: trained 1.4-27, random 88-131). Compression is learned, not architectural.
- **Low vs high sensitivity differ mainly by overall gain.** n_tenth is lower at low points in 8/8 runs (one-sided
  Mann-Whitney p = 0.001-0.046, n = 5-6/group), but high/low γ ratios are 1.2-8.7x across i = 30..300 and 2.3-63x at
  i = 1. The user predicted n_band larger at low points; it was smaller (or equal, Qwen3) in 8/8 runs, and one gain
  factor c per run reproduces the high counts within about −14%..+45% (c is fitted in-sample: consistency, not a test).
  Post-hoc reason: spectra get denser toward small values, so any band count rises with overall gain.
- **Scale-free shape points the other way from H3:** PR is lower at high-sensitivity points (1.1-15) than at low ones
  (2.3-17.5) in 8/8 runs; boundary Jacobians are dominated by one or a few expanded directions.
- **The tail of the linear spectrum is not real compression:** along the weakest direction the finite-r gain is
  4e3-3e4 × s_d already at r = 0.01. At r = 0.1 the top direction saturates (0.3-0.9 × s_1); at r = 1, 0.04-0.5 × s_1.
- Sentence anchors behave like low-sensitivity points in every run. Minimum PR layer: last layers for most points;
  Llama high-sensitivity points often at layer 1 (not examined).
- Status of H3: supported only by threshold counts confounded by gain; not supported in scale-free form.

## 3. Hypotheses and their status

| id | statement (user) | status |
|---|---|---|
| O1 / O2 | sentence activations are the attractors / any point can look attracting | O1 not supported; O2 partly (2.1) |
| H1 | every plateau is an attractor basin (convergence by the last layer) | partly: zones contract, to a point (' the') or a line (' enough'/' and') (2.2) |
| H2a | two regions across a sensitive boundary converge to one point | not observed (2.2) |
| H2b | some region keeps a uniform spread | not observed in GPT-2 house (2.2) |
| H3 | stable-region points are compressed into fewer effective dimensions | not supported scale-free; low/high differences ≈ uniform gain (2.4) |
| H4 | last-layer decision regions are convex cones of the unembedding; interchangeable tokens (' enough', ' and') have adjacent cones in one plateau; the compressed subspace's variance may be explained by unembedding directions | not yet operationalized |

## 4. Open questions and candidate next experiments

1. **H4 / unembedding cones (waiting on the user).** Points raised by Claude, still to be answered by the user:
   - argmax_v w_vᵀh regions are convex polyhedral cones; they are Voronoi cells only if all ‖w_v‖ are equal. The four
     models have no unembedding bias, so in LN-output space they are exactly cones.
   - "inside a cone" constrains position, not the direction of the spread; LN nearly fixes the output norm, so radial
     spread along w_v hardly survives after LN. Which space (h_L or LN output) and which variance is meant?
   - ∂p/∂x = (diag p − ppᵀ) W_Uᵀ ∂LN/∂x, so top singular directions align with w_v − w̄ of the top tokens almost by
     construction, especially at boundaries; W_U is also anisotropic. Controls needed: random-token unembeddings of the
     same count, and the k/d expectation for k random directions.
   - User to choose: metric (e.g. energy fraction ‖P_U J‖²_F / ‖J‖²_F on the span of the top-k tokens' w_v or
     differences w_v − w_u), k, and predictions for low / high / control points.
2. **Spectrum along a path across a boundary.** One straight line from a plateau point across a sensitive boundary, with
   the spectrum at equally spaced points. H3 predicts the shape (spectrum / c) changes toward the boundary; the gain-only
   account predicts a pure vertical shift. Removes zone / distance / point-to-point confounds of the current low/high design.
3. **Local intrinsic collapse of zones** (replacement for the dropped PCA metric): singular values of ∂h_l/∂(u, v), the
   layer-l residual w.r.t. the two start-surface coordinates, from grid finite differences; tests "collapse to a line /
   point" directly.
4. **Robustness**, all cheap on a GPU: more points per group (currently 5-6), more prompts, other start layers, BOS token,
   exact Jacobians instead of Hutchinson (16 probes), higher map resolution (currently 36-64), alternative reference
   scales for γ, layer-1 PR minimum of Llama high points, Qwen3 dimension jumps at layers 9-10 / 15-16 (possible
   massive-activation dims).

## 5. Code map (experiments/plateau_plane/)

| file | does | writes |
|---|---|---|
| `config.yaml` | all settings; blocks `arrows:`, `layers:`, `spectrum:`; `--set key=value` overrides | – |
| `compute.py` / `plot.py` | argmax map, ‖∂p/∂x‖_F, KL to anchors on the surface grid | `<model>/<prompt>__layer<L>_<surface>_res<R>.pt`, `_jacobian.png` etc. |
| `arrows_compute.py` / `arrows_plot.py` | Δ(h) on the grid; arrow fields for any anchor, scores | `_arrows.pt`, `_arrows_{fields,scores}.png`, `_metrics.json` |
| `layers_compute.py` / `layers_plot.py` | trajectories, anchor/control plane projections, spreads | `_layers_res50.pt`, `_{stack3d,planes,spread}.png` |
| `spectrum_compute.py` / `spectrum_plot.py` | exact Jacobian spectra per layer, finite-r gains; `--random-init`; plot `--summary`, `--bands` | `<map>_spectrum{,_randinit}.pt`, `_spectrum{,_finite_r}.png`, `spectrum_{summary,bands}.png` |
| `run_models.sh` | sensitivity maps, 4 models × 2 prompts (bash) | maps + `_jacobian.png` |
| `run_spectra.sh` | spectra on top of those maps + random init + summary (bash) | as above |

Shared code: `common/last_token.py` (`forward_from_layer`, `anchor_activations`, `prob_jvp_sq_norms`,
`prob_jacobian_norm`), `common/surfaces.py` (surfaces, grids, plane basis). Tests: `uv run pytest` (10 tests, tiny
random Qwen3, CPU).

## 6. Reproducing, and notes for running on Saion

Commands (from the project root, `uv sync` first):

```bash
bash experiments/plateau_plane/run_models.sh     # 8 sensitivity maps (needs the 4 models in the HF cache)
bash experiments/plateau_plane/run_spectra.sh    # spectra, random-init controls, summary figures
uv run python experiments/plateau_plane/arrows_compute.py && uv run python experiments/plateau_plane/arrows_plot.py <file>_arrows.pt
uv run python experiments/plateau_plane/layers_compute.py --set model=<m> [prefix="I hate" "words=[politics, political, myself]"]
uv run python experiments/plateau_plane/layers_plot.py <file>_layers_res50.pt
```

Laptop CPU costs that limited the design (the main reasons to move to GPUs):
- ‖∂p/∂x‖_F at 32 probes: 0.09 s/point (GPT-2), 0.45 s (Qwen3), 0.74 s (Llama). Maps took 170-566 s per run at the
  reduced resolutions above. Exact Jacobians cost d forward-mode passes per point.
- Spectra: 37-576 s per run for 15 points; Llama limited to 5 + 5 points.

Saion notes:
- The repo has no `slurm/` folder yet; the saion-project / saion-cluster skills describe how to add one (config, submit
  script, job scripts, `/bucket` and `/work` paths).
- Models: set `HF_HUB_CACHE` to a cluster cache directory; compute nodes may need `HF_HUB_OFFLINE=1` after downloading on
  a login node. Llama-3.2-1B is gated (the user's HF account has accepted the license; needs `hf auth login` there).
- `run_models.sh` / `run_spectra.sh` are bash loops (written for bash 3.2; `set -u`); on a cluster they are natural to
  split into one job per (model, prompt).
- Scripts pick the device with `common.config.get_device()` (cuda if available, else cpu); all results above were
  computed on CPU (float32 forward passes and SVDs, float64 for the probability-norm sums and plane projections).
  The float32 SVD bounds how far down the spectrum tail is meaningful, which matters less given the finite-r result. Check that GPU results match the CPU numbers above (e.g. the gpt2 house spectrum
  medians) before scaling up.
- The `.pt` outputs are not in git; either re-run on the cluster or copy them from the local worktree.
