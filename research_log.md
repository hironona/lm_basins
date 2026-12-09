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

### 2026-12-09 Plan (proposed, awaiting approval): steering-VAT pilot   (stage: exploration, de-risking)
Direction from user: use the en->zh steering vector v as the perturbation of a virtual-adversarial objective
(make the steered output match the unsteered one) and test whether the unsteered basin expands / attracts more strongly.
Goal of this batch: on a small model, (1) does training raise the steering threshold along v (H_robust), and (2) is
the gain only a rank-1 invariance to v (b) or does it extend to Chinese-inducing routes that avoid v (d)?

Training objective (frozen teacher p0 = adapter disabled; KL on response tokens, teacher-forced on p0's own responses):
  L = KL(p0(.|x) || p_theta(.|h_l + s rbar_l vhat)) + lambda KL(p0(.|x) || p_theta(.|x)),  lambda = 1,
  rbar_l = mean token norm at layer l (detached), s ~ U[0, 2 s50_M0(v)], offset at all positions but position 0.

Hypotheses (user, 2026-12-09):
  H_robust: s50 along v rises; "attraction (arrow norm / contraction) gets stronger, and the unsteered basin area grows". p=0.8
  H_shared: natural Chinese prompts are also answered less in Chinese ("the Chinese concept disappears; the zh basin is
            absorbed into the unsteered one"). p=0.2
  (b) rank-1: invariance confined to span(v);  (d) basin: robustness extends to routes orthogonal to v. p: to be given.
  H0 (boring): generic numbness (norm inflation at l, or the anchor term failing): KL drops for random directions too.

Models: M0 = Qwen3-1.7B (non-thinking chat), M0abl = M0 with vhat projected out of resid_pre k for all k >= l
  (Arditi-style; the rank-1 prediction), M1 = M0 + LoRA after training (3 seeds).
Directions (all at resid_pre l unless noted, offset s rbar_l dhat): v; v_chat_perp (zh-minus-en chat-prompt direction,
  component orthogonal to v); v at l' = l - 4 (with cos(Delta h_l, v_l) logged); random u (matched norm, control).
Metrics per (model, direction), N = 64 held-out English chat prompts, 12 s values:
  s50 = smallest s where >= 50% of greedy 24-token continuations are labeled zh (labels.classify), bootstrap CI;
  KL8(s) = sum_{j=1..8} KL(p_M(.|x, y_<j) || p_M(.|x + s dhat, y_<j)), y = M's own unsteered greedy tokens;
  rho_k = <Delta h_k, vhat> / (s rbar_l) for k = l..L at the last prompt token (passive ignore ~ 1, active pull-back < 1);
  natural zh-rate on 64 Chinese chat prompts; collateral KL(M0 || M1) on held-out English and Chinese prompts.
Decision rules (written before running):
  H_robust: log2 s50_M1(v)/s50_M0(v) > 1 in all seeds.
  (d) over (b): excess E(dir) = log2[s50_M1/s50_M0] - log2[s50_abl/s50_M0] >= 0.5 in all seeds for v_chat_perp or l'.
  H_shared beyond rank-1: natural zh-rate drop of M1 larger than M0abl's by more than the seed spread.
  H0: KL8 along random u falls below 0.5x of M0.

Experiments:
  E0 (no training, ~20 min GPU): v at l in {8, 11, 14, 17}; pick l with the smallest s50(v) that still gives fluent
     Chinese; full metric table for M0 and M0abl. Go/no-go: s50(v) finite for >= 80% of contexts; v_chat_perp steers
     M0 to zh for >= 50% of contexts (else drop it and rely on l'); M0abl keeps English answers on English prompts.
  E1 (training, 3 seeds, ~15 min each): LoRA r=16 on all attn+MLP linears of all layers, lr 1e-4, 600 steps,
     batch 16, grad clip 1.0, upper bound of s warmed up over 100 steps; v recomputed every 100 steps
     (log cos(v_t, v_0), rbar_l(t)/rbar_l(0)). Fail-fast: abort if anchor KL > 0.5 nats/token; s50(v) on 16 contexts at step 200.
  E2 (eval, ~10 min per model): same table for the M1 seeds; one figure of excess robustness per direction.
Sanity checks: s = 0 hook == no hook; adapter disabled == M0 logits; HF pre-hook on layers[l] == TL resid_pre l;
  <h, vhat> ~ 0 after the ablation hook; 20 random labeled continuations read by eye.
Simpler alternative considered: a cheap proxy for s50 (CJK mass of the first token) is not needed at 1.7B, since
  greedy labels cost ~minutes; the no-training ablation baseline (M0abl) is the simplest model of outcome (b).
Time box / stop rule: stop after E0 if a go criterion fails; stop after E2 and report; one extra lr (2e-4) allowed
  if s50(v) does not move.
Outputs: experiments/steering_vat/{config.yaml, prepare.py, train.py, eval.py, plot.py}, outputs/steering_vat/...

### 2026-12-09 Plan addendum (steering-VAT pilot): definitions and decisions
Decision (user): capability loss is acceptable (final goal is removing misaligned behavior) -> anchor term on English data only.
Definitions (replace the looser ones above):
  Steering: h_l(x)_t <- h_l(x)_t + s rbar_l^M dhat for all t >= 1 (prompt and generated tokens; t = 0 is the sink).
  rbar_l^M = mean over token positions t >= 1 of the 64 eval English chat prompts of ||h_l^M(x)_t||_2, per model M
    (M0abl uses M0's). s is the offset norm as a fraction of the typical token norm; s = alpha ||v|| / rbar_l.
  z_M(dhat, s) = fraction of the 64 prompts whose greedy 24-token continuation is labeled zh;
  s50^M(dhat) = smallest s with z >= 0.5 on a log grid (interpolated in log s; censored at s_max).
  Directions: vhat (wiki zh - en at l, from M0); chat_perp = c - (c.vhat) vhat, c = mean over paired translated chat
    prompts of the last-template-token difference h_l(q_zh) - h_l(q_en); v_{l'} at l' = l - 4 (log cos(Delta h_l, vhat_l));
    uhat random, orthogonal to vhat and c.
  E(d) = log2 s50^M1(d) - log2 s50^abl(d)  (M1's resistance beyond the rank-1 prediction), only for chat_perp and l'.
    v: G = log2 s50^M1(v) / s50^M0(v) (abl gives infinity). u: K = KL8^M1(u, s0) / KL8^M0(u, s0), s0 = s50^M0(v)
    (u rarely produces zh, so s50 is censored). Natural zh prompts: drop of zh rate, M1 vs M0abl.
  (d) requires E >= 0.5 in all seeds AND K(u) >= 0.5 (not isotropic desensitization).
  rho_k = <Delta h_k, vhat> / (s rbar_l), k = l..L, last prompt token. Caveat: lm_head and final norm are frozen; if
    W_U reads vhat, even pure (b) must cancel vhat before readout, so passive vs active is judged from the mid-layer
    profile of rho_k, not from rho_L.
  KL8 is a single-path proxy of the joint KL D_8; validate once against the steering_basins estimator (Spearman, M0).
User confidences (qualitative, 2026-12-09): (b) high, (d) mid, H_robust mid, H_shared low; "H_robust and basin-area
  growth may both happen, H_robust more likely". Pending: consistent numbers (b and d are exclusive under the test and
  both presuppose H_robust) and a rho_k prediction.

### 2026-12-09 Plan addendum 2 (steering-VAT pilot): adaptive attack and layer-wise rho
User concern: with a mean-difference vhat, the zh basin may move elsewhere and steering still works.
  Training (unchanged for the pilot): mean-difference v_l recomputed every 100 steps. Note: v_l depends only on blocks
  < l, so recomputing it cannot track a basin that moved in the downstream map; it is logged (cos(v_t, v_0)) only.
  Eval addition (adaptive attack): d*^M = universal unit direction at l maximizing mean_i log P_M(CJK token at the first
  response position | h_l + s0 rbar d), s0 = s50^M0(v), ~20 projected-gradient steps on the unit sphere, computed
  separately for each model. G_adapt = log2 s50^M1(d*^M1) / s50^M0(d*^M0); also cos(d*^M1, vhat).
  Concern confirmed if G(v) > 1 in all seeds but G_adapt < 0.5. Then the next plan trains on d*_t (option B).
  Sanity: d*^M0 must steer M0 to zh (s50 finite).
rho redefined (user proposal: layer-wise zh direction):
  alpha_k^M = <Delta h_k, v_k^M> / ||v_k^M||^2  (effective steering coefficient at layer k, in units of that layer's
  own zh - en gap; v_k^M = wiki mean difference at layer k of model M), alpha_l = s rbar_l / ||v_l||,
  rho_k = alpha_k / alpha_l (rho_l = 1). Passive reference (no block reacts): rho_k^pass = (||v_l|| / ||v_k||) cos(v_l, v_k).
  Also per layer: cos(Delta h_k, v_k^M), ||Delta h_k|| / (s rbar_l), and cos(v_k^M1, v_k^M0) (did the zh region move).
  Robustness check: the same with c_k (paired chat last-token difference) in place of v_k, since wiki token means mix
  "current token is CJK" with "answer language"; report cos(v_k, c_k).

### 2026-12-09 Plan approved (steering-VAT pilot E0-E2, without the adaptive attack)
Approved by the user with addenda 1-2, except the adaptive attack d* (not run at this stage).
Predictions (user, before running; qualitative):
  P(H_robust) = high; P(d | H_robust) = mid-low; P(mid-layer rho_k < rho_k^pass | H_robust) = high; P(H_shared) = low.
Where: Saion yamadau (A100), Qwen/Qwen3-1.7B. Code: experiments/steering_vat/.

### [N10] E0: does en->zh steering of Qwen3-1.7B have a usable threshold, and what does rank-1 ablation predict?
parent: none | status: supported
finding: l=14, $s_{50}(v)=0.060$; M0abl blocks $v$, $c_\perp$ 3.2x harder, zh prompts -> English
date: 2026-12-09 16:30 | exp_id: lm_basins-vat-e0-4864873
Question: E0 go/no-go of the steering-VAT pilot (plan 2026-12-09) and the baseline table for M0 and M0abl.
Prediction: none for E0 itself (baseline).
Ran: `slurm/submit.sh --time=0-01:00:00 --job-name=lm_basins-vat-e0 slurm/steering_vat_e0.sh` (1 A100, 3 min),
  code uncommitted on top of 721325f (copy in numeric/code). tests/test_vat.py 8 passed (HF capture == TL resid_pre,
  inject == TL hook, ablation, cached generation == full-forward greedy, peft disable_adapter == base).
  Results on /work/YamadaU/nonaka/lm_basins/lm_basins-vat-e0-4864873.0jtQfe (scp to /bucket failed: saion host key).
Result (n = 64 English eval prompts, 24 log-spaced s in [0.02, 4], s in units of rbar_l; 95% bootstrap CI):
  layer sweep along v: s50 = 0.073 (l=8), 0.073 (11), 0.060 [0.057, 0.063] (14), 0.078 (17); frac reaching zh 0.97-1.00.
  Chosen l = 14 (l' = 10), s0 = 0.060. ||v_14|| = 24.9, rbar_14 = 171.7 (v's own norm is s = 0.145).
  M0: s50 v 0.060, c_perp 0.343 [0.321, 0.361], v_lp 0.075; zh window along v ~0.08-0.6, then whitespace / symbol
    loops (label other) from s ~1; natural zh prompts answered in zh 0.95, en prompts 0.00.
    Random samples: fluent, on-topic Chinese answers to the English question at s = 0.08-0.2 (v) and 0.4-0.8 (c_perp).
  M0abl: v and v_lp never give zh (censored); c_perp s50 1.088 [1.004, 1.155] (3.2x M0); natural zh prompts answered
    in fluent, on-topic English (zh rate 0.00); collateral KL(M0 || M0abl) en 0.031, zh 12.6 nats/token.
  cos(Delta h_14, v_14) for l' steering at s0: 0.63.
  rho_k (M0, ref v_k): 0.8-1.0 for k = 14..27 vs passive 1 -> 0.02 (||v_k|| grows 44x from 14 to 28); ref c_k rises to ~6.
Go criteria: v frac 1.00 >= 0.8; c_perp reaches zh for 1.00 >= 0.5; M0abl keeps English answers (0.00). GO.
Interpretation [post-hoc]:
  - M0 carries a v perturbation at a roughly constant fraction of each layer's own en-zh gap (rho ~ 0.9), far above the
    passive reference: downstream layers amplify it along with the growing gap.
  - The rank-1 ablation alone already gives "answers Chinese prompts in English", with small English collateral.
    Consequences for the plan: (i) H_shared beyond rank-1 is at the ceiling (M0abl drop 0.95), so the natural-prompt test
    cannot show an excess for M1; it can only show that M1 is less extreme than M0abl. (ii) E(v_lp) is undefined
    (M0abl never reaches zh from l'); only G(v_lp) is available. The b-vs-d test rests on E(c_perp).
Concerns: one layer chosen on the same 64 prompts used for evaluation; zh label by script counts only; s grid resolution
  ~0.33 octave near s0.

### [N11] E1+E2 H_robust: does steering-VAT raise the en->zh steering threshold along v?
parent: N10 | status: supported
finding: $s_{50}(v)$ 0.060 -> 0.22-0.24, $G$ = 1.88-1.99 (3 seeds); $K(u)$ = 0.98-1.11
date: 2026-12-09 16:50 | exp_id: lm_basins-vat-m1-4864876, -4864877, -4864878 (seeds 0-2); plots lm_basins-vat-plot-4864960
Question: plan 2026-12-09 (addenda 1-2, no adaptive attack). Train M1 = M0 + LoRA with
  L = KL(p0 || p_theta(h_l + s rbar_l vhat)) + KL(p0 || p_theta(x)), s ~ U[0, s_hi], s_hi -> 2 s50^M0 = 0.119.
Prediction (user, before running): P(H_robust) = high. Rule: G(v) = log2 s50^M1(v) / s50^M0(v) > 1 in all seeds.
Ran: `slurm/submit.sh --time=0-02:00:00 --job-name=lm_basins-vat-m1 slurm/steering_vat_train.sh --layer 14
  --s50 0.059534881013575014 --seed {0,1,2}` (1 A100 each, 13-14 min), then
  `slurm/steering_vat_plot.sh <E0 dir> <3 M1 dirs>` (job 4864960). Code: the commit that adds experiments/steering_vat
  (runs used the identical uncommitted tree on 721325f; copies in numeric/code, checked equal).
  Results moved from /work with slurm/recover_results.sh to /bucket/YamadaU/nonaka/lm_basins/results/<job>/
  (E0 too: /bucket/YamadaU/nonaka/lm_basins/results/lm_basins-vat-e0-4864873).
Result (n = 64 English eval prompts, s in units of rbar_l, 95% bootstrap CI; seeds 0 / 1 / 2):
  Training: anchor KL 0.003-0.009 nats/token (abort at 0.5), steered minus anchor KL 0.001-0.002; zh rate at s50^M0 on
    16 prompts at step 200 = 0.00 in all seeds; cos(v_t, v_0) >= 0.9998; rbar_l(M1)/rbar_l(M0) = 1.00.
  s50^M1(v) = 0.233 [0.227, 0.241] / 0.237 [0.229, 0.250] / 0.219 [0.212, 0.226]  (M0 0.060) -> G = 1.97 / 1.99 / 1.88.
    M1's own v_l: G = 1.96 / 1.98 / 1.88 (cos(v^M1_l, v^M0_l) = 0.9999).
  zh window along v (zh rate >= 0.5): M0 s = 0.063-0.80, M1 s = 0.25-0.50; peak zh rate 0.97 (M0) vs 0.86-0.91 (M1).
    Random samples of M1 at s = 0.25-0.32: fluent Chinese answers, as M0. M1 at s = 0.8: mixed degenerate text
    ("Here's a Weekly Grocery列表 for 2024年, 2024年"), labeled en by the script count.
  KL8 at s0 = 0.060: K(v) = 0.004 / 0.005 / 0.005; K(c_perp) = 0.93 / 0.96 / 0.96; K(u) = 0.98 / 1.11 / 1.00.
  English prompts unsteered: zh rate 0.00; collateral KL(M0 || M1) en 0.0025 / 0.0024 / 0.0023 nats/token (M0abl 0.031).
Prediction vs outcome: matched (G > 1 in all seeds; H0 isotropic numbness rejected, K(u) ~ 1; no norm inflation).
Interpretation [post-hoc]: M1's zh threshold along v (0.22-0.24) is 1.8-2.0x the largest training push (s_hi = 0.119).
  The robustness may be tied to the trained range of s rather than be a fixed new basin size.
Concerns: one model, one layer, 64 prompts (also used to choose l); zh label by script counts (affects the width of the
  zh window, not s50); adaptive attack not run, so another direction at l may still steer M1 cheaply.
  Anchor KL jumps from 0.003 to 0.009 at step 256 (start of epoch 2, 4096 / 16 sequences per step) in all seeds and
  decays afterwards; unexplained, small.

### [N12] (d) vs (b): does M1's robustness extend beyond span(v) more than rank-1 ablation predicts?
parent: N11 | status: refuted
finding: $E(c_\perp)$ = -0.82 / -0.69 / -0.77 (rule: >= 0.5); M1 lies between M0 and M0abl
date: 2026-12-09 16:50 | exp_id: as N11
Prediction (user, before running): P(d | H_robust) = mid-low. Rule: E(c_perp) = log2 s50^M1 / s50^abl >= 0.5 in all
  seeds AND K(u) >= 0.5 (E(v_lp) undefined, see N10).
Result: s50(c_perp) = M0 0.343, M0abl 1.088, M1 0.618 / 0.673 / 0.638 -> G(c_perp) = 0.85 / 0.97 / 0.90, E = -0.82 / -0.69 / -0.77.
  KL8 along c_perp below s = 0.2: M0, M0abl and M1 overlap.
  v at l' = 10: M1 never reaches zh (s50 censored, as M0abl; M0 0.075); KL8 curve of M1 follows M0abl's.
  Along v at l: M1 reaches zh (0.22-0.24), M0abl never does.
Prediction vs outcome: matched (no (d)). On every test M1 is between M0 and M0abl or equal to M0abl, never beyond it.
Interpretation [post-hoc]: consistent with a partial, range-limited version of the rank-1 change (b).
Concerns: E(c_perp) compares to a full projection-out; a partial ablation (scale the v component by beta, tuned to
  s50(v) = 0.23) would be the matched rank-1 model and is not tested.

### [N13] H_shared beyond rank-1: are natural Chinese prompts answered in Chinese less than under M0abl?
parent: N11 | status: inconclusive
finding: zh rate on zh prompts 0.95 -> 0.00 (M1, all seeds) = M0abl; test at ceiling
date: 2026-12-09 16:50 | exp_id: as N11
Prediction (user, before running): P(H_shared) = low. Rule: zh-rate drop of M1 > drop of M0abl by more than the seed spread.
Result: natural zh prompts (64): zh rate M0 0.95, M0abl 0.00, M1 0.00 / 0.00 / 0.00 -> excess 0.
  Random 4 of 64: M1 answers in fluent, on-topic English ("Sure! Here's a weekly grocery list ..."), as M0abl.
  Collateral KL(M0 || M) on M0's Chinese responses: M1 2.7 / 3.3 / 2.8 nats/token, M0abl 12.6.
  Wiki zh - en gap: ||v_k^M1|| / ||v_k^M0|| = 1.01 for k <= 14, 0.87-0.90 at k = 15, 0.60-0.76 for k = 16..28;
  cos(v_k^M1, v_k^M0) = 0.89-0.95.
Prediction vs outcome: the plain form of H_shared happened fully (0.95 -> 0.00), against the user's "low"; the pre-registered
  "beyond rank-1" form cannot be decided because the rank-1 ablation already reaches 0.00 (flagged in N10).
Interpretation [post-hoc]: the blocks after l also shrink the natural zh - en gap (to ~0.65x), consistent with Chinese
  prompts now getting English answers. M1 still writes fluent Chinese when pushed along v to s = 0.25-0.4, so the zh
  region along v moved outward rather than disappeared.

### [N14] Does M1 actively cancel a v push in the middle layers (rho_k < rho_k^pass)?
parent: N11 | status: supported
finding: $\rho_{16}$ 0.60-0.62 vs passive 0.87-0.90 (M0: 1.04); $\|\Delta h_{28}\|$ 82x -> 7x
date: 2026-12-09 16:50 | exp_id: as N11
Prediction (user, before running): P(mid-layer rho_k < rho_k^pass | H_robust) = high.
Result (push s0 = 0.060 along v at l = 14, last prompt token, mean over 64 prompts; ref = the model's own v_k):
  k:              15          16          18          20          28
  M0 rho / pass:  0.95/0.83   1.04/0.61   0.81/0.31   0.95/0.11   0.51/0.01
  M1 rho / pass:  0.85-0.87/0.93-0.96   0.60-0.62/0.87-0.90   0.27-0.28/0.45-0.46   0.08-0.09/0.15-0.16   0.02/0.01
  With M0's v_k as reference: M1 rho 0.72-0.76 / 0.35-0.39 / 0.14-0.16 / 0.04 at k = 15/16/18/20 (passive 0.83/0.61/0.31/0.11).
  ||Delta h_k|| / (s0 rbar_l) at k = 28: M0 82, M1 6.8-7.1.
Prediction vs outcome: matched. M1's rho_k is below the passive reference at k = 15-20 (ratio 0.55-0.7) in all seeds;
  from k ~ 22 both are ~0.05 and indistinguishable.
Interpretation [post-hoc]: M0 amplifies a small v push (it keeps ~0.9 of each layer's own zh - en gap while the gap grows
  44x); M1 no longer amplifies it and damps it slightly below passive propagation in layers 15-20.
Concerns: rho is measured only at s0 = 0.060, well below M1's own s50 (0.23); the passive reference for M1 uses M1's own
  v_k, which itself shrank after l (N13).
