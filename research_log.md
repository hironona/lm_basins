# Research log

### 2026-11-27 Plan: plateau-plane anchor robustness   (stage: exploration, sanity check)
Direction from user: on the plateau_plane surface for "The house is ___" (big, large, in), draw the residual-shift
arrows of steering_basins, and check whether the arrows depend on which point is used as the anchor x, by replacing
the three sentence anchors with random grid points from each argmax zone.
Goal of this batch: know whether "the anchor looks like the center of attraction" is a property of the model or of
how the arrow is defined.

Arrow definition (same as steering_basins): for grid point h and anchor a,
  arrow_a(h) = P_h[ (f(h) - h) - (f(a) - a) ],  f = blocks L..last at the last position,
  P_h = projection of an ambient vector onto the surface's 2D coordinates at h.

Hypotheses (user, 2026-11-27):
  O1: the natural token activations (big, large, in) are the attractors; whatever anchor is used, arrows point to
      them. p≈0.3 (user: subtracting f(a) - a removes the random anchor's own "attraction toward activations" part).
  O2: randomly sampled points can also look like attracting points, so an anchor-independent arrow is needed. p≈0.7.
  Boring explanation: user could not name one.
Approved with defaults: spherical surface, layer 0, whole block update (attn + MLP), 3 random anchors per zone,
the 3 largest zones if the anchors share a token.

Experiments:
  E1. One forward pass over the 100x100 grid (no Jacobian), store f(h) - h and the argmax token per point.
      All arrow fields for any anchor are then computed in the plot step without the model. | ~1-2 min CPU
  E2. Anchors: the 3 sentence anchors + K=3 random grid points per argmax zone (seed 0) -> 12 arrow fields,
      small multiples on the argmax map, anchor marked.
  E3. Numbers per anchor: attraction score = mean over grid of cos(arrow_a(h), a - h); between-anchor agreement =
      mean cos(arrow_a(h), arrow_a'(h)); size of the constant offset |P(Δ(a) - Δ(a'))| vs median |arrow|.
  Prediction: see the user hypotheses above.
Baselines / controls: anchor-free field P_h[Δ(h) - mean_h Δ(h)]; anchors drawn uniformly over the whole grid.
Sanity checks: last-token forward == full model (already asserted in anchor_activations); arrow_a(a) == 0;
  the field for a sentence anchor matches the field for the nearest grid point.
Simpler alternative considered: none simpler; E1 already reuses one grid pass for every anchor.
Time box / stop rule: stop and report after E1-E3.
Outputs: experiments/plateau_plane/arrows_{compute,plot}.py, outputs/plateau_plane/gpt2/*_arrows.pt and *_arrows_*.png

### 2026-11-27 20:30 plateau-arrows-anchors — anchor robustness of residual-shift arrows
Question: is "the anchor looks like the center of attraction" a property of the model (O1) or of the arrow definition (O2)?
Prediction (user, before running): O1 p≈0.3, O2 p≈0.7.
Ran: `uv run python experiments/plateau_plane/arrows_compute.py` then `arrows_plot.py <file>_arrows.pt` (commit cdfe430 + uncommitted
  scripts; gpt2, layer 0 -> last, spherical, 100x100, seed 0). Files: outputs/plateau_plane/gpt2/The_house_is_big_large_in__layer0_spherical_res100_arrows_{fields,scores}.png, _metrics.json
Zones: argmax ' enough' (big), ' and' (large), ' the' (in), all distinct. 16 fields: 3 sentence anchors, 3 random per zone,
  3 uniform, 1 anchor-free (grid-mean Δ).
Sanity: sentence-anchor field == nearest-grid-point field (mean cos 1.000); arrow is 0 at grid anchors (asserted).
Result:
  - Fields depend strongly on the anchor: mean pairwise cos between fields 0.35; the constant offset P(Δ(a)-Δ(a')) has
    mean size 1.1x the median arrow.
  - Global attraction score (all grid points) toward the own anchor 0.15-0.54 for all 15 anchored fields, inside the
    5-95% range of random targets in every field. Not diagnostic.
  - Local score (within 0.15 rad) toward the own anchor: sentence big +0.29, large +0.29, in -0.01;
    random in zone ' enough' +0.38/+0.11/+0.40; zone ' and' +0.10/+0.42/+0.23; zone ' the' -0.04/+0.02/+0.07;
    uniform -0.55/-0.44/-0.54 (locally repelling; all 3 near zone boundaries or the grid edge). Null 95th pct ≈ +0.32..+0.50.
  - Fields with a random anchor converge locally on the sentence activations ≈ 0 (|local score| ≤ 0.18 except when the
    random anchor lies within 0.15 rad of 'big').
  - |h - a| / |P(f(h) - f(a))| median 0.17: arrows are dominated by the final-residual difference, not the -(h - a) term;
    only 15% of |Δ(h) - Δ(a)| lies in the 3D subspace of the surface.
Prediction vs outcome: O1 not supported (random-anchor fields do not point to the sentence activations). O2 partly:
  in the ' enough' and ' and' zones any anchor looks as much like a weak sink as the sentence anchor does; in the ' the'
  zone no anchor, incl. 'in', is a sink; near boundaries anchors look like sources.
Interpretation [post-hoc]: arrow_a(h) ≈ P J_Δ(a) (h - a) near a, so every anchor is a fixed point by construction and
  sink/source depends only on the local in-plane Jacobian at the chosen point, not on whether it is a natural activation.
  Log-scaled arrow lengths (10^-2.8..10^1.2) make the tiny arrows next to the anchor look as long as the far ones.
Concerns: 3 random anchors per zone, one layer, one prompt; the local radius 0.15 was picked after seeing the figure;
  85% of the arrow's ambient vector is off the surface, so the in-plane field is a small slice of the update.
Next: user to decide (candidates: anchor-free field / in-plane Jacobian eigenvalues per point; other layers; flat surface).

### 2026-11-28 Plan: layer-stack trajectories   (stage: exploration)
Direction from user: an anchor-free view of attraction. Start from the 2D surface at the start layer (embeddings), push
every grid point and the three anchors through the model, and at each shown layer l project the points onto the surface
through the three anchors' own layer-l activations. Stack the layer planes vertically (semi-transparent, with gaps) in 3D
and draw each point's trajectory as a thin line colored by its start-layer argmax zone.
Goal of this batch: see whether points of a zone gather around their anchor's trajectory across layers, without
subtracting any anchor's update.

Hypotheses (user, 2026-11-28; "plateau" = region enclosed by a sensitive boundary, here proxied by the start-layer
argmax zone; "attractor basin" = a region whose points' trajectories converge by the last layer):
  H1  (p=0.50): every plateau is an attractor basin.
  H2a (p=0.10): the points of two regions separated by a sensitive boundary all converge to one single point.
  H2b (p=0.40): the points of at least one region neither converge nor diverge and keep a uniform spread.
Predictions (user):
  E1: the points of each region converge to one point per region at the last layer.   P(E1|H1)=0.6
  E2: the points of at least one region converge weakly to several points.            P(E2|H1)=0.4, P(E2|H2b)=0.3
  E3: all points converge to one point at the last layer.                              P(E3|H2a)=1
  E4: the points of some region do not converge at the end.                            P(E4|H2b)=0.7
Approved choices: control = planes through the trajectories of 3 random grid points (one per zone); every layer's
coordinates are divided by the size of its reference triangle; defaults otherwise (50x50 start grid, shown layers
0/3/6/9/12, flat planes at every layer, 3D stack + 2D small multiples).

Experiments:
  E1. One forward pass over a subsampled start grid (e.g. 50x50) caching the last-token residual at every layer
      0..12; per shown layer, fit the plane through the anchors' layer-l activations and store projected coords and
      the in-plane fraction of each point's offset from the plane origin. | < 1 min CPU
  E2. 3D layer-stack figure (user's design) + 2D small-multiples companion (same data, one panel per layer).
  E3. Per layer: within-zone spread / between-zone spread (scale-free), and distance of each zone's points to its anchor
      relative to the anchor triangle size.
Baselines / controls (to discuss): plane through the trajectories of 3 random grid points (one per zone) instead of the
  anchors; PCA plane of the layer-l point cloud (fully anchor-free); in-plane fraction per layer.
Sanity checks: anchors land exactly on their layer's plane; layer = start layer reproduces the start grid coords.
Simpler alternative considered: 2D small multiples alone carry the same information without 3D occlusion.
Time box / stop rule: stop and report after E1-E3.

### 2026-11-28 plateau-layers-stack — trajectories of the surface's points through the layers
Question: do the points of each start-layer argmax zone (proxy for a plateau) converge by the last layer (attractor basin)?
Prediction (user, before running): H1 0.50 (E1 0.6 / E2 0.4), H2a 0.10 (E3), H2b 0.40 (E4 0.7 / E2 0.3).
Ran: `uv run python experiments/plateau_plane/layers_compute.py` then `layers_plot.py <file>_layers_res50.pt` (commit cdfe430 +
  uncommitted scripts; gpt2, start layer 0, spherical start grid 50x50 = 2500 points, flat planes at layers 0..12, seed 0).
  Figures: outputs/plateau_plane/gpt2/The_house_is_big_large_in__layer0_spherical_res100_layers_res50_{stack3d,planes,spread}.png
Zones: ' enough' 518 pts, ' and' 455, ' the' 489, other 1038. Control reference points: one random grid point per zone.
Sanity: anchor trajectories reproduce the model's logits (asserted); anchors lie on their own planes (asserted).
Result (coords / reference-triangle size; "spread" = RMS distance to the zone mean):
  - In-plane principal spreads (major, minor), anchor planes, layer 0 -> 11 -> 12:
      ' enough' (0.37, 0.19) -> (0.19, 0.015) -> (0.22, 0.011)   line: minor axis shrinks 13x, major only 2x
      ' and'    (0.41, 0.24) -> (0.16, 0.040) -> (0.21, 0.028)   line: minor 6x, major 2.6x
      ' the'    (0.49, 0.24) -> (0.07, 0.014) -> (0.10, 0.038)   near-point: major 7x by layer 3, then flat
    Control planes give the same pattern (e.g. ' enough' (0.30, 0.15) -> (0.17, 0.014); ' the' (0.40, 0.19) -> (0.07, 0.012)).
  - Ambient spreads (no projection): zone / anchor triangle 0.43-0.56 -> 0.16-0.23 at layer 11 -> 0.22-0.30 at layer 12;
    zone / total cloud spread 0.52-0.69 -> 0.26-0.38 at layer 11 -> 0.35-0.48 at layer 12.
  - ' the' contracts 3.5x in ambient spread but 7x in the plane: most of its remaining spread is off the plane.
  - At late layers the ' enough' and ' and' zones lie on one shared curve through big and large (they meet and partly
    overlap at layer 12 in the control planes) instead of on two separate points.
  - The whole cloud keeps 76-98% of its variance in the anchor plane (control 73-98%).
  - Every metric re-expands at layer 12 (output of the last block, before ln_final).
Prediction vs outcome: E3 (all to one point) did not happen -> against H2a. E1 only for ' the' (in the plane).
  ' enough' and ' and' do not converge to a point and do not keep a uniform spread: they collapse onto a line (1D).
  The prepared outcomes (E1-E4) do not cover this case well.
Interpretation [post-hoc]: the dynamics contract one direction strongly (toward the big-large line) and the other weakly;
  ' the' is contracted in both directions early (layers 1-3). The anchor-plane picture is not produced by choosing the
  anchors as references: the control planes look the same.
Concerns: "converged" has no threshold yet; one prompt, one start layer; layer 12 is pre-ln_final, while plateaus are
  defined on the logits; the zone is the start argmax, so "other" points (41%) are not analysed; GPT-2 residuals are
  known to be anisotropic, and a generic low-rank collapse of all points (not plateau-specific) is not ruled out.
Next: user to decide.

### 2026-11-28 Plan (user-directed): layer-stack across models and prompts   (stage: exploration)
User notes: ' enough' and ' and' share one stable region (no sensitive boundary between them, only a decision boundary)
  and end in a small connected set; the ' the' spread lies off the plane, so it likely converges to a low-dimensional
  set rather than a point. Convergence onto a line counts as an attractor basin.
User's convergence criterion: a region's effective dimension (#PCs explaining >= 90% of the variance) at the last layer
  is clearly lower than at layer s.
New hypothesis H3 (user): points inside a stable region are compressed into a manifold of lower effective dimension.
  User's control for "GPT-2-specific uniform collapse of all points": repeat on other models.
Later hypothesis H4 (user): last-layer decision regions are convex cones (argmax of unembedding inner products); a
  low-dimensional set inside a cone is enough, and two interchangeable/successive tokens (' enough', ' and') may have
  adjacent cones inside one plateau.
Requested: same visualization on Pythia, Qwen3-0.6B, Llama-3.2-1B (+ GPT-2), for "The house is [big, large, in]" and
  "I hate [politics, political, myself]".
Implementation choices: added per-layer ambient k90 (user's criterion) and participation ratio PR (continuous) for each
  zone, for "other" points and for all points (in-model reference); shown layers = 5 evenly spaced (show: auto).
Availability: Qwen3-0.6B in the HF cache; Llama-3.2-1B cache entry is empty (gated, needs download + license);
  Pythia not cached. Ran GPT-2 and Qwen3-0.6B only; Pythia / Llama wait for the user's go-ahead to download.

### 2026-11-28 plateau-layers-models — GPT-2 and Qwen3-0.6B, two prompts
Ran: `layers_compute.py --set model=<m> [prefix="I hate" words=[politics, political, myself]]` + `layers_plot.py`
  (commit cdfe430 + uncommitted scripts; start layer 0, spherical 50x50, seed 0). All words are single tokens in both tokenizers.
  Figures: outputs/plateau_plane/{gpt2,Qwen/Qwen3-0.6B}/<prompt>__layer0_spherical_res100_layers_res50_{stack3d,planes,spread}.png
Zones (start argmax of the three anchors, all distinct in every run):
  gpt2 house ' enough' / ' and' / ' the'; gpt2 hate '.' / ' correctness' / ' for';
  qwen house ',' / ' and' / ' the'; qwen hate ',' / ' parties' / '.'
Metric definitions (both computed in the ambient d-dim residual space at each layer, no plane projection):
  For one group of points (a zone, the "other" points, or all points), let λ_1 >= λ_2 >= ... >= λ_d be the eigenvalues
  of its covariance matrix (variance along each principal axis).
  - k90 = the smallest k such that (λ_1 + ... + λ_k) / (λ_1 + ... + λ_d) >= 0.9, i.e. the number of principal
    components needed to explain 90% of the variance (the user's criterion). Integer.
  - Participation ratio PR = (Σ_i λ_i)^2 / Σ_i λ_i^2. Continuous effective number of directions the variance spreads
    over: PR = 1 if all variance is along one axis (a line), PR = k if it is spread equally over k axes (2 for an
    isotropic plane), in between otherwise (e.g. variances 1 : 0.25 give PR = 1.25^2 / 1.0625 ≈ 1.47).
Results. Zone order per run as listed under "Zones" above; "start" = layer 0, "last" = last layer (12 for GPT-2,
  28 for Qwen3), [peak] = maximum over layers when it differs much from both ends.
  Participation ratio PR, start -> last:
    gpt2 house:  zones 1.60->1.39, 1.67->1.52, 1.58->2.04 [3.63]; other 1.67->2.40; all 2.09->1.82 [min 1.46 at L11]
    gpt2 hate:   zones 2.23->2.54 [3.54], 2.02->2.02 [2.65], 1.69->2.84 [3.82]; other 1.09->2.21; all 2.16->1.72
    qwen house:  zones 2.05->5.34, 1.74->2.14, 2.02->3.10 [5.53]; other 1.62->9.34; all 2.53->3.57 [6.59]
    qwen hate:   zones 2.29->3.67, 1.76->2.79, 2.45->4.76 [6.08]; other 1.93->2.40; all 2.46->3.74
  k90, start -> last (per zone, then other, all):
    gpt2 house:  zones 2->2, 2->2, 2->3; other 2->3; all 2->3
    gpt2 hate:   zones 2->4, 2->4, 2->5; other 1->4; all 2->3
    qwen house:  zones 3->14, 2->6, 2->11; other 2->29 [31]; all 3->16
    qwen hate:   zones 3->11, 2->4, 3->12; other 2->7; all 3->11
  (Correction: an earlier summary in chat wrote "k90 2-5 (GPT-2), 4-16 (Qwen3)" as a pooled last-layer range; the
  per-run values above replace it.)
  -> By the user's criterion (k90 at the last layer clearly lower than at the start), no zone converges in any run;
     effective dimension mostly grows. Only gpt2 house ' enough'/' and' and the gpt2 house whole cloud go down, and only
     in PR (-0.15 to -0.27 start -> last, -0.63 for the whole cloud at its layer-11 minimum); their k90 stays 2 or rises
     2 -> 3.
Visual (2D planes): GPT-2 "I hate": each zone flows toward its anchor's corner by layer 3 ('correctness' and 'for' as
  tight clusters, '.' along the bottom edge), same in control planes. Qwen3: anchor zones ' and' / ' parties' / '.' gather
  near their anchors, but the sheet is torn and scattered at mid layers; control planes look different from anchor planes
  at layers 7-21 in "The house is" (a dense ' the' cluster away from the reference point).
Prediction vs outcome: H3 as operationalized (lower k90) not supported. But see the concern below: the metric does not
  measure what H3 is about.
Concerns: (1) the start set is a smooth 2D sheet, and a smooth map cannot raise its intrinsic dimension above 2; PCA
  dimension (k90, PR) grows when the sheet bends, so it measures curvature/extent, not intrinsic collapse. The 2D views
  (points piling into corners) and the growing PCA dimension are therefore not contradictory. A local measure (singular
  values of the layer-l residual w.r.t. the two start coordinates, from grid finite differences) would test "collapse to
  1D / to a point" directly. (2) zone size confound: bigger zones span more of the bent sheet. (3) Qwen3 shows sudden jumps
  in the "other" dimension at layers 9-10 and 15-16 (possibly massive-activation dims), not examined. (4) no BOS token in
  any prompt (pipeline default). (5) one start layer, 3 anchors per prompt.
Next: user to decide; Pythia / Llama-3.2-1B need downloads.

### 2026-11-29 Plan (user-directed): probability sensitivity maps + plane-free compression   (stage: exploration)
User's metric idea: by continuity, nearby start points stay nearby; take a d-dim sphere of radius r around a start point,
  map it to the last layer, and see which input directions shrink from r to ~epsilon and how many dimensions survive.
  Its r -> 0 limit is the singular value spectrum of the full Jacobian J = dh_L/dx0 (d x d): the sphere maps to an
  ellipsoid with semi-axes r*sigma_i along the left singular vectors.
User requests:
  1. sensitivity = Frobenius norm of the Jacobian of the whole map to the next-token probabilities (not logits);
     drop the logit version. Note: the old code already took the norm of the whole-map Jacobian (autograd = chain rule,
     i.e. the norm of the product of block Jacobians, not a product of norms); what changes is the output (p vs logits).
  2. sensitivity maps for GPT-2, Pythia-160m, Qwen3-0.6B, Llama-3.2-1B on both prompts.
  3. plane-free compression experiment on the same models.
Implementation (1-2): ||dp/dx||_F by Hutchinson with Rademacher probes (forward mode). Exact = sum over the d basis
  tangents (same code). Unit test on tiny Qwen3: exact == explicit jacrev; 4096-probe estimate within 5%.
  Proxy check on real models (24/8/8 random grid points, 32 probes): median |log10(est/exact)| 0.032 (GPT-2),
  0.042 (Pythia), 0.034 (Qwen3); Spearman 0.97 / 0.91 / 1.00. Runs use 16 probes (expected ~0.045) at res 64 (GPT-2,
  Pythia), 44 (Qwen3), 36 (Llama) to keep each run < 10 min on the laptop CPU. Script: experiments/plateau_plane/run_models.sh
Experiment 3 design (user idea + Claude's additions):
  E3a. At start points x0 (layer 0): exact J_l = dh_l/dx0 for every layer l (forward mode over d basis tangents) and
       J_LN = d ln_final(h_L)/dx0. Per layer: participation ratio PR = (sum s^2)^2 / sum s^4 and k90 (# singular values
       for 90% of sum s^2) of the singular values s. Final layer: full normalized spectrum s_i / s_1.
  E3b. Finite r (user's sphere): along right singular vectors v_i (log-spaced i) and random unit directions, gain
       ||h_L(x0 + r u) - h_L(x0)|| / r for r in {0.01, 0.03, 0.1, 0.3, 1} x start anchor-triangle size, vs s_i.
  Points: the 3 anchors; grid points from the bottom 20% (plateau interior) and top 20% (sensitive boundary) of the
       sensitivity map, random within each.
Hypotheses:
  H3 (user): points inside stable regions are compressed into a manifold of fewer effective dimensions.
     -> lower PR / k90 at low-sensitivity points than at high-sensitivity points.
  H0 (boring, Claude): low effective rank of the start->last Jacobian is model-wide (same at low- and high-sensitivity
     points, and also present in a randomly initialized GPT-2), e.g. from anisotropy / massive activation dims.
Control: randomly initialized GPT-2 (same architecture and tokens), 3 anchors + random grid points.
Predictions: none written by the user before running; every interpretation below is post-hoc.

### 2026-11-29 sensitivity-maps-models — ||dp/dx||_F maps, 4 models x 2 prompts
Ran: `bash experiments/plateau_plane/run_models.sh` (commit cdfe430 + uncommitted; 16 Rademacher probes; res 64 GPT-2 / Pythia-160m,
  44 Qwen3-0.6B, 36 Llama-3.2-1B; 170-566 s per run on the laptop CPU). Figures: outputs/plateau_plane/<model>/<prompt>__layer0_spherical_res<R>_jacobian.png
Result (visual, post-hoc):
  - "The house is": in GPT-2, Qwen3 and Llama, big and large lie in one low-sensitivity basin that contains a
    low-sensitivity argmax boundary (' enough'/' and'; ','/' and' in Qwen3), and a dark band separates it from the ' the'
    region. Pythia is the exception: almost the whole map is high (log10 ~0.5-1), with one low spot at the bottom edge.
  - "I hate": the politics basin is low-sensitivity in all four; political sits in its own region behind a sensitive
    boundary in GPT-2, Qwen3 and Llama.
  - Qwen3 / Llama / Pythia grids reach ~2 rad from the first anchor (their anchor directions are farther apart), and the
    far edges show fragmented checkerboard argmax boundaries with high sensitivity.
Concerns: Hutchinson noise (~0.045 in log10) shows as pixel speckle; no BOS token; one start layer.

### 2026-11-29 spectrum-models — plane-free compression from start-layer Jacobian spectra
Ran: `bash experiments/plateau_plane/run_spectra.sh` (commit cdfe430 + uncommitted; 3 anchors + 6 low + 6 high points per run,
  5 + 5 for Llama; random-init GPT-2 / Pythia: 3 anchors + 12 random points; seed 0; 37-576 s per run).
  Figures: <map stem>_spectrum{,_finite_r}.png per run; outputs/plateau_plane/spectrum_summary.png
Sanity: forward-mode Jacobians == jacrev on tiny Qwen3 (max err 2e-5 at scale 44); finite-r gain at r = 0.01 x triangle
  equals the linear gain s_i within 1-12% for i <= d/10 in all 8 runs.
Result (ln_final output; gamma_i = s_i ||x0|| / ||LN(h_L(x0))||; n_keep = #{gamma >= 1}, n_tenth = #{gamma >= 0.1};
  medians, low / high / anchors):
  gpt2 house   d=768   n_keep 0 / 2 / 0      n_tenth 4 / 8 / 7          random init: n_keep 36, n_tenth 316
  gpt2 hate    d=768   n_keep 1 / 2 / 1      n_tenth 10 / 18 / 10       random init: n_keep 46, n_tenth 323
  pythia house d=768   n_keep 0 / 2 / 0      n_tenth 11 / 48 / 10       random init: n_keep 138, n_tenth 477
  pythia hate  d=768   n_keep 0 / 1 / 0      n_tenth 30 / 109 / 27      random init: n_keep 128, n_tenth 476
  qwen house   d=1024  n_keep 9 / 89 / 9     n_tenth 108 / 198 / 116
  qwen hate    d=1024  n_keep 11 / 78 / 11   n_tenth 126 / 179 / 124
  llama house  d=2048  n_keep 6 / 29 / 6     n_tenth 116 / 232 / 116
  llama hate   d=2048  n_keep 8 / 132 / 10   n_tenth 171 / 373 / 167
  - Trained vs random init (GPT-2, Pythia): trained models keep 4-109 of 768 directions above gamma = 0.1, random init
    316-477. PR of dLN/dx0: trained 1.4-27, random init 88-131.
  - Low vs high sensitivity: n_tenth lower at low-sensitivity points in 8/8 runs (one-sided Mann-Whitney p = 0.001-0.046,
    n = 5-6 per group). But high/low ratio of median gamma_i is 1.2-8.7 at i = 30..300 and 2.3-63 at i = 1: the
    boundary points have a larger gain over the whole spectrum, plus extra gain in the top directions.
  - Scale-free shape: PR is LOWER at high-sensitivity points (1.1-15) than at low ones (2.3-17.5) in 8/8 runs: boundary
    Jacobians are dominated by one or a few expanded directions.
  - Finite r: at r = 0.1 x triangle the top direction's gain drops to 0.3-0.9 of s_1 (saturation), i ~ d/10 rises to
    1.1-2.2 x s_i; at r = 1 the top drops to 0.04-0.5 x s_1. The smallest direction (i = d) has a finite-r gain 4e3-3e4 x
    s_d already at r = 0.01: the tail of the linear spectrum (s_i / s_1 < ~1e-3) is not a real compression at any r tested.
  - Sentence anchors behave like low-sensitivity points in every run.
  - Layer of minimum PR: last layers for most points; Llama high-sensitivity points often at layer 1 (not examined).
Prediction vs outcome: no prediction was written before running (all post-hoc). H3 (fewer effective dimensions inside
  stable regions): supported only by the threshold counts, which are confounded by a near-uniform gain difference; the
  scale-free PR points the other way. H0 as stated (compression is a property of the architecture) is rejected by the
  random-init controls; "compression is model-wide within a trained model" is not rejected: low and high points both keep
  far fewer directions than random init.
Concerns: 5-6 points per group, two prompts; gamma uses the point's own norm ratio as the reference scale (other choices
  move the thresholds); random init uses N(0, 0.02) weights, so its embeddings are small; Pythia's map is almost all high,
  so its low/high split is relative; no BOS.
Next: user to decide.

### 2026-11-29 spectrum-bands — moderately compressed directions, low vs high sensitivity
Question (user): count n_band = #{0.1 <= gamma_i < 1} (directions compressed but not crushed) next to n_tenth, to separate
  "plateau interiors are compressed to fewer dimensions" from "boundaries only have a larger gain".
Prediction (user, before running): low-sensitivity points have a larger n_band than high-sensitivity points.
Added control (Claude): uniform gain c per run = median over i in [10, d/4] of median_high(gamma_i) / median_low(gamma_i);
  "high predicted from low x c" = band counts of each low point's spectrum multiplied by c (what a pure gain difference
  would give).
Ran: `spectrum_plot.py <all spectrum files> --summary ... --bands outputs/plateau_plane/spectrum_bands.png` (commit cdfe430 +
  uncommitted; no new model runs). Figure: outputs/plateau_plane/spectrum_bands.png
Result (ln_final output, medians n_tenth / n_band; c; high predicted from low x c):
  gpt2 house    low 4/4      high 8/7      anchors 7/7      c 2.25  pred 8/6
  gpt2 hate     low 10/10    high 18/16    anchors 10/9     c 1.25  pred 12/11
  pythia house  low 11/11    high 48/46    anchors 10/10    c 2.12  pred 44/44
  pythia hate   low 30/30    high 109/108  anchors 27/27    c 1.99  pred 112/111
  qwen house    low 108/99   high 198/108  anchors 116/107  c 6.31  pred 205/124
  qwen hate     low 126/114  high 179/120  anchors 124/114  c 3.31  pred 188/111
  llama house   low 116/112  high 232/203  anchors 116/109  c 2.93  pred 233/202
  llama hate    low 171/160  high 373/239  anchors 167/153  c 5.53  pred 395/277
  random init (GPT-2, Pythia): n_band 278-351.
Prediction vs outcome: did not match. n_band is smaller (or about equal, Qwen3) at low-sensitivity points in 8/8 runs.
  A single gain factor c per run reproduces the high-point counts within about -14%..+45% (median n_band), e.g.
  Llama house 203 vs 202, Pythia hate 108 vs 111; largest misses GPT-2 hate (16 vs 11) and Llama hate (239 vs 277).
Interpretation [post-hoc]: in these runs the low/high difference in counted directions is mostly what a uniform gain
  difference produces; no sign of extra dimensional compression inside plateaus beyond the lower gain.
Concerns: c is fitted on the same spectra (in-sample), so the agreement shows consistency, not an independent test;
  5-6 points per group; the threshold 0.1 and the reference scale of gamma are choices.

### 2026-11-30 cleanup
Dropped the ambient PCA dimension (k90 / participation ratio of the point cloud) from layers_compute.py / layers_plot.py:
it measures how much the 2D sheet bends, not its intrinsic dimension (see plateau-layers-models). The plane-free
question is answered by spectrum_*. The numbers logged above came from the removed code.
