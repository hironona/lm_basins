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

### 2026-11-30 Plan (proposed, awaiting approval): adversarial directions and plateaus   (stage: exploration)
Direction from user: explore how adversarial directions r*_eps(x) = argmax_{||r|| <= eps} KL(p(.|x) || p(.|x + r))
  relate to plateaus / attractor basins; the idea is that r* is a "loophole" of the plateau that changes the prediction
  from anywhere. User asked Claude to choose several explorations by information gain.
Goal of this batch: (1) is r* a property of the model (one shared direction), of each plateau, or of each point?
  (2) are plateau interiors robust in every direction, or flat in the plane but with a sharp hole along r*?
Small-eps form: KL(p_x || p_{x+r}) ~ 1/2 r^T G(x) r, G = J_z^T (diag p - p p^T) J_z (Fisher metric pulled back to the
  layer-L last-token residual, J_z = dz/dx [V, d]); r* -> eps u_1(x), KL* ~ 1/2 eps^2 lambda_1(x).
  (Prior metric ||dp/dx||_F^2 = tr(J_p^T J_p) weights tokens differently: G = J_p^T diag(1/p) J_p.)
Hypotheses (Claude-proposed, user to assign probabilities):
  H_glob:  u_1(x) is nearly the same direction at all points (zones, prompts, natural contexts) at a layer.
  H_zone:  u_1 is shared within a plateau but differs between plateaus.
  H_local: u_1 varies point to point (no shared loophole).
  H_dec:   u_1 is set by the top-2 tokens, ~ grad_x (z_top1 - z_top2); points with the same top-2 pair share u_1.
  H_hole vs H_iso: at plateau interiors kappa = lambda_1 / tr(G) is as high as or higher than at boundaries (flat in most
     directions, one hole) vs lambda_1 shrinks with tr(G) (uniformly robust).
  H0 (boring): u_1 is the residual stream's high-variance / outlier (massive-activation) direction or the radial
     direction x / ||x||, i.e. "global" only because of scale.
Experiments:
  E0. sanity: G from forward-mode J_z == Hessian of r -> KL(p_x || p_{x+r}) at r = 0 (torch.func.hessian) on tiny Qwen3;
      1/2 eps^2 lambda_1 vs exact KL at tiny eps. | local CPU, < 2 min
  E1. full spectrum of G and u_1..u_5 on the plateau_plane grid (GPT-2, layer 0, both prompts, 24x24 grid). Maps of
      log lambda_1, kappa, in-plane fraction of u_1; |cos(u_1(x), u_1(x'))| matrix ordered by zone; top-5 subspace
      overlap (eigenvalue near-degeneracy). | Saion GPU ~5 min
  E2. same at the last token of 200 random Wikipedia contexts (64 tokens), layers 0/3/6/9/11: pairwise |cos|; cos with
      H0 candidates (top PCs of natural activations, largest-magnitude basis dims, x/||x||) and with grad(z_top1 - z_top2).
      | ~5 min
  E3. finite eps: PGD on the exact KL (50 steps, init +u_1, -u_1, random) at eps in {0.03, 0.1, 0.3, 1} x scale, on ~30
      grid points (stratified by zone, low/high sensitivity) + 50 contexts. KL(PGD) vs KL(eps u_1) vs matched-norm random;
      cos(r*_PGD, u_1); argmax after the attack (one shared target token?); flip distance along u_1 / random / in-plane.
      | ~5 min
  E4. control: random-init GPT-2, E1/E2 cosine statistics only. | ~3 min
Simpler alternative considered: power iteration for u_1 only (cheaper) - not needed, full spectrum per point is cheap on
  GPU and gives the number of loopholes. u_1 is the proxy for r*; E3 validates it against PGD before using it at scale.
Stop rule: report after E0-E4; Qwen3-0.6B only if GPT-2 shows a shared direction (separate approval).

### 2026-11-30 Plan approved (user): run E0-E4 as proposed, "stick to simple metrics and methods". Run on Saion.
No probability predictions were written by the user before running; the hypotheses (H_glob, H_zone, H_local, H_dec,
H_hole/H_iso, H0) were fixed in the plan above. Tests of those hypotheses are pre-hoc; any other reading is post-hoc.
Setup: slurm/ (YamadaU / nonaka / lm_basins), GPT-2 in /bucket/YamadaU/nonaka/models, wiki_en.jsonl copied from
  steering_basins/data. Job 4847891 (--quick) and 4847896 (full, 33 min on one A100), commit efad6d5 + uncommitted
  experiments/adversarial/{compute,plot}.py, common/fisher.py, tests/test_fisher.py.
  Results: /work/YamadaU/nonaka/lm_basins/lm_basins-4847896.qiUqta/{numeric,plots} (copy to /bucket failed: ssh host key
  for `saion` changed; results not moved yet).
Definitions: x = last-token residual at layer L; G = J^T (diag p - p p^T) J, J = dz/dx [V, d]; lambda_1 >= ... its
  eigenvalues, u_1 the top eigenvector (small-eps adversarial direction, sign-free); kappa = lambda_1 / tr G;
  |cos| always sign-free; scale = anchor triangle size (grid) or ||x|| (contexts).
Sanity (E0): tiny Qwen3 - G == torch.func.hessian of r -> KL(p_x || p_{x+r}) at 0; KL(+-eps u_1) / (1/2 eps^2 lambda_1)
  within 5% at eps = 0.01 ||x||; PGD from a random start reaches cos > 0.98 with u_1. Both pass. On GPT-2 the same ratio
  is 1.02-1.22 at eps = 0.03 x scale (all groups).

### [N01] Is $u_1$ one model-wide direction (H_glob)?
parent: none | status: refuted
finding: contexts: pairwise median $|\cos|$ 0.04-0.055 vs random 0.026
date: 2026-11-30 15:00 | exp_id: lm_basins-4847896
Question / hypothesis: H_glob, u_1(x) nearly the same at all points (zones, prompts, contexts) at a layer.
Prediction: none with a probability (plan listed the hypothesis only).
Ran: `slurm/submit.sh --time=0-02:00:00 slurm/adversarial.sh`; `plot.py <job>/numeric/adversarial.pt`
Result: pairwise |cos(u_1(x), u_1(x'))| over 200 Wikipedia last tokens, median (IQR): L0 0.043 (0.020-0.076), L3 0.048,
  L6 0.051, L9 0.055, L11 0.042; random unit vectors 0.026. Plateau grids (layer 0): 0.11 / 0.07 (all point pairs).
  Figure: plots/globality.png (left)
Prediction vs outcome: H_glob refuted at every layer.
Interpretation [pre-hoc test]: no single "loophole" direction of GPT-2; whatever is shared is local.
Concerns: one model; 200 contexts; last token only.

### [N02] Is $u_1$ shared within a plateau (H_zone)?
parent: N01 | status: supported
finding: within zone median $|\cos|$ 0.19-0.81 vs between 0.06-0.08
date: 2026-11-30 15:00 | exp_id: lm_basins-4847896
Result: E1 grids (24x24, layer 0), median |cos| within zone (rows) x zone (cols), largest 3 zones:
  "The house is":  ' the' 0.38 | ' and' 0.58 | ' enough' 0.81; ' and' x ' enough' 0.45; ' the' x others 0.07.
  "I hate":        ' for' 0.47 | '.' 0.19 | ' correctness' 0.52; between 0.06-0.08.
  The cos matrix has clear zone blocks (plots/cos_matrix.png); neighbour |cos| map is ~1 inside zones and drops at
  argmax boundaries (plots/grid_maps.png, last column). Top-5 subspace overlap: median 0.09 / 0.07 over all pairs.
Prediction vs outcome: H_zone supported over H_local, with large spread inside zones ('.' zone only 0.19).
Interpretation [post-hoc]: u_1 is piecewise smooth and changes at argmax boundaries; the ' and' / ' enough' zones (the
  big-large basin of earlier entries) share u_1 (0.45) while ' the' does not.
Concerns: zones are argmax regions, not "sensitive-boundary" plateaus; 2 prompts; one layer.

### [N03] Is $u_1$ the top-1 vs top-2 logit direction (H_dec)?
parent: N02 | status: supported
finding: median $|\cos(u_1, \nabla(z_1-z_2))|$ 0.64-0.91 (grid), 0.68-0.78 (ctx)
date: 2026-11-30 15:00 | exp_id: lm_basins-4847896
Result: |cos(u_1, grad_x(z_top1 - z_top2))| median (IQR): grid house 0.64 (0.32-0.87), grid hate 0.91 (0.62-0.96);
  contexts L0 0.68, L3 0.75, L6 0.78, L9 0.76, L11 0.78 (IQR ~0.4-0.93). Grid pairs with the same top-2 pair: |cos| 0.38 /
  0.39 vs 0.10 / 0.07 for different pairs. ' and' and ' enough' share the runner-up ',' and share u_1 (0.45).
  But the ' the' zone has one top-2 pair (' the', ' a') everywhere and only 0.38 within-zone |cos|.
Interpretation [post-hoc]: the small-eps adversarial direction is mostly "move logit mass from top-1 to top-2"; the
  zone sharing in N02 is largely the shared runner-up. The rest (|cos| 0.3-0.6 cases) is not explained by top-2 alone.

### [N04] Is $u_1$ a scale / outlier direction (H0)?
parent: N01 | status: refuted
finding: PC1, radial $\approx$ random; outlier dims 0.15-0.18 at L3-9
date: 2026-11-30 15:00 | exp_id: lm_basins-4847896
Result (median |cos| over contexts; random single direction 0.026, random 10-dim subspace 0.11): PC1 0.007-0.025;
  radial x/||x|| 0.011-0.045; norm of projection on top-10 PCs 0.17-0.24; largest of the top-5 mean-|x| dims 0.02 (L0),
  0.15 / 0.18 / 0.14 (L3 / L6 / L9), 0.02 (L11). plots/globality.png (right)
Interpretation: H0 rejected as the main explanation. A weak but above-random component on the massive-activation dims
  at middle layers [post-hoc, not examined further].

### [N05] Are plateau interiors flat except for one hole (H_hole vs H_iso)?
parent: none | status: refuted
finding: $\kappa$ rises with sensitivity (Spearman 0.38 / 0.87 grids)
date: 2026-11-30 15:00 | exp_id: lm_basins-4847896
Result: kappa median (IQR): grid house 0.67 (0.60-0.76), grid hate 0.55 (0.42-0.64); contexts 0.43 (L0) -> 0.18 (L11).
  Spearman(kappa, log10 ||dp/dx||_F): 0.38 / 0.87 (grids), 0.18-0.48 (contexts), all p < 0.01. log10 lambda_1 is nearly
  linear in log10 ||dp/dx||_F (plots/kappa_vs_sensitivity.png). PR of G: 2.1 / 3.2 (grids), 4.2 (L0) -> 17 (L11).
Prediction vs outcome: H_hole (interior kappa >= boundary kappa) not supported; boundaries are MORE one-directional
  (kappa -> 1), interiors spread G over a few more directions. Same direction as the earlier spectrum result (PR lower at
  boundaries).
Interpretation [post-hoc]: G is very low-rank everywhere (PR 2-17 of 768), so "one or a few holes" is the norm, not a
  plateau-specific property; plateau interiors are not more hole-like than boundaries.
Concerns: lambda_1 and ||dp/dx||_F are computed from the same J, so their correlation is partly built in.

### [N06] Is $u_1$ a valid proxy for the finite-$\epsilon$ adversarial direction?
parent: none | status: supported
finding: $|\cos(r^*_{PGD},u_1)|$ 0.93-0.99 at $\epsilon$=0.03, 0.56-0.89 at 0.1
date: 2026-11-30 15:00 | exp_id: lm_basins-4847896
Result (eps in units of scale, medians; PGD 50 steps, best of inits +u_1, -u_1, random):
  |cos(r*_PGD, u_1)| at eps 0.03 / 0.1 / 0.3 / 1: anchors 0.99/0.89/0.18/0.47, grid low 0.97/0.75/0.12/0.46,
  grid high 0.93/0.64/0.20/0.35, ctx L0 0.98/0.63/0.22/0.37, ctx L6 0.96/0.56/0.21/0.32.
  KL(PGD)/KL(eps u_1): 1.02-1.25 at 0.03, 1.3-2.4 at 0.1, 3-26 at 0.3. KL(eps u_1)/KL(random, matched norm): 290-650 at
  0.03. KL(eps u_1)/(1/2 eps^2 lambda_1): 1.02-1.22 at 0.03; at 1: 0.34 (anchors), 0.02 (grid high).
  plots/attack_kl.png
Interpretation: u_1 is the adversarial direction up to eps ~ 0.03-0.1 x scale; beyond that the worst case is a
  different, nonlinear direction (cos ~0.2) and the quadratic model breaks first at boundary points.
Concerns: 50 PGD steps; at large eps PGD may be a local maximum (it still beats u_1 by 3-37x).

### [N07] Does the attack push every point to one shared "sink" token?
parent: N06 | status: refuted
finding: top target token covers 4-25% of points at max $\epsilon$
date: 2026-11-30 15:00 | exp_id: lm_basins-4847896
Result: argmax after PGD at eps = 1 x scale: most common token 1/6 anchors, 3/12 grid low (' correctness', the
  neighbouring zone in "I hate"), 2/12 grid high, 2/50 contexts at L0 and L6 (word-piece tokens, '\n', ' To').
  Flip distance (first argmax change along a ray, units of scale): min over +-u_1 vs median over 8 random directions
  ratio 10^-0.5 to 10^-2 (all groups); vs min over 8 in-plane directions ~1 (anchors 0.28 vs 0.36, grid low 0.50 vs
  0.36, grid high 0.025 vs 0.079). plots/flip_distance.png
Interpretation [post-hoc]: no universal sink; at plateau points the nearest decision change along u_1 is about as far
  as the nearest in-plane boundary, so the off-plane "hole" is not much closer than the visible boundary.
Concerns: min over 2 vs 8 directions is not a matched comparison; flip = argmax change, not a basin change.

### [N08] Control: is a shared $u_1$ an architecture effect (random-init GPT-2)?
parent: N01 | status: inconclusive
finding: random init shares $u_1$ MORE: median $|\cos|$ 0.20-0.33
date: 2026-11-30 15:00 | exp_id: lm_basins-4847896
Result: random-init GPT-2 (N(0, 0.02) weights): pairwise |cos| contexts L0 0.20, L6 0.30, house grid 0.33; kappa 0.021
  (L0), 0.006 (L6) vs 0.43 / 0.35 trained.
Interpretation [post-hoc]: at init G is nearly isotropic (tiny kappa) but its top direction is shared across inputs;
  training makes G low-rank and input-dependent. Not examined: what the shared init direction is.
Next: user to decide.

### 2026-11-30 results moved
Job 4847896 results moved (user approved) with slurm/recover_results.sh to
/bucket/YamadaU/nonaka/lm_basins/results/lm_basins-4847896/{numeric,plots}; the /work copy is gone. The quick test job
(lm_basins-test-4847891) is still on /work/YamadaU/nonaka/lm_basins/.

### Plan: off-surface Jacobian spectra from resid_post_0 (stage: exploration) — 2026-12-04, approved
Direction from user: compare how much the effective dimension of J_l = dh_l/dx0 drops at off-distribution points vs
  on-manifold points; GPT-2, "The house is" + [big, large, in], start layer L = 1 (resid_post_0 =
  blocks.1.hook_resid_pre), spherical surface. (A norm-scaling variant x -> c x was drafted and dropped by the user.)
Goal: is the compression in 2.4 of HANDOFF.md (PR of J_l falling to 1.4-3 at ln_final) specific to in-distribution
  points?
Hypotheses (user): H0 compression is due to on-manifold-ness (off points compress less); H1 the opposite of H0.
  Boring: off points differ only in overall gain / sensitivity; distance from the anchor span may not track distance
  from real activations; random directions in R^768 also remove structured (outlier) coordinates.
On-manifold bases (user: both): 3 anchors; 6 low + 6 high sensitivity grid points of the L = 1 map (bottom / top 20%
  of log10 ||dp/dx||_F, seed 0); 12 random vocab tokens t as the last token (e_t = their resid_post_0 activation).
Off points: x(phi) = ||x_s|| (cos phi x_s/||x_s|| + sin phi n), n a unit vector orthogonal to span(a_0, a_1, a_2, x_s),
  one n per base and direction type, phi in {0.1, 0.3, 1.0} x theta_A (theta_A = max pairwise anchor angle at L = 1).
  E1: n random Gaussian. E2: n from the data, e_t - e_t' for two random tokens, projected and normalized.
Metrics: PR(J_l) = (sum s^2)^2 / sum s^4 per layer and for ln_final output; k90; exact ||dp/dx||_F (closed form from
  J_LN); argmax; delta(x) = min_t ||x - e_t|| / median_t ||e_t|| over all 50257 tokens (reference: the same for real
  tokens, excluding themselves).
Main comparison: paired dPR_LN(phi) = PR(J_LN; x(phi)) - PR(J_LN; x_s), per base group, median and #positive / n.
E0: sensitivity map at L = 1 (res 100, 32 probes). Sanity: L = 0 map (res 64) + spectrum_compute.py reproduces the
  laptop medians (n_tenth low 4 / high 8 / anchors 7); e_t of the anchor words == anchors; grid inside the span;
  ||x(phi)|| = ||x_s|| and angle(x(phi), x_s) = phi. One Saion job, 1 A100 (yamadau), est. < 15 min.
Predictions: user gave no numbers (exploratory; "probabilities depend on how off points are made").
Ran: job lm_basins-offsurface-4853857 (quick test 4853853), code uncommitted on top of 721325f.

### [N09] Is the PR collapse of $J_{LN}$ specific to on-manifold start points (L = 1)?
parent: none | status: inconclusive
finding: off points (up to $\varphi=\theta_A$) keep PR$_{LN}$ 1.1-4.5, like on points
date: 2026-12-04 17:30 | exp_id: lm_basins-offsurface-4853857
Question / hypothesis: user H0: compression comes from on-manifold-ness, so off points compress less; H1 the opposite.
Prediction (written before running): none given (exploratory).
Ran: `slurm/submit.sh --time=0-01:00:00 --job-name=lm_basins-offsurface slurm/plateau_offsurface.sh` (1 A100, 9.5 min),
  code uncommitted on top of 721325f; config: numeric/config.json. Results on
  /work/YamadaU/nonaka/lm_basins/lm_basins-offsurface-4853857.LtEZih (scp to /bucket failed, saion host key).
Setup check: theta_A = 0.664 rad; e_t of the anchor words == anchors; grid inside the anchor span; exact vs
  64-probe Hutchinson ||dp/dx||_F median |log10 ratio| 0.019. Layer-0 GPU rerun reproduces the laptop medians
  n_tenth(LN) anchors 7 / low 4 / high 8 and PR(LN) 3.0 / 2.2 / 1.4.
Result (27 bases: 3 anchors, 6 low, 6 high, 12 random tokens; 2 direction types x phi in {0.1, 0.3, 1} theta_A):
  delta = min_t ||x - e_t|| / median ||e_t|| (median 64.6): real tokens to their nearest other token median 0.42
  (5-95% 0.24-0.70); surface bases low 0.31, high 0.33 (inside the token range); off points 0.06-0.37 at phi <= 0.3,
  0.58-0.68 at phi = theta_A (upper end of the token range).
  PR(J_LN) medians at phi = 0 -> theta_A (random n / data n): anchors 2.65 -> 3.01 / 1.48; low 2.42 -> 1.82 / 1.68
  (0/6 and 0/6 pairs higher); high 1.54 -> 1.98 / 2.44 (5/6, 5/6 higher); tokens 2.76 -> 2.94 / 3.07 (7/12, 5/12).
  |dPR| <= 0.11 at phi <= 0.3 theta_A in every group. All 189 points: PR(J_LN) 1.1-5.1 of 768.
  dPR at phi = theta_A vs dlog10 ||dp/dx||_F: Spearman -0.36 (n = 54 pairs, p = 0.008); within low bases -0.83.
  plots/offsurface_pr_ln.png, offsurface_delta.png, offsurface_layers.png; numeric/offsurface_summary.csv
Prediction vs outcome: no prediction. H0 (off points compress less) not supported: no group shows a consistent rise
  except high bases, and those start from the lowest PR.
Interpretation [post-hoc]: within delta <= 0.7 the collapse to PR ~2-3 is a property of the region, not of on-manifold
  points; at phi = theta_A PR moves toward ~2-3 from both sides (low/anchors down, high up), partly tracking the
  change in sensitivity (points moved off a boundary become less one-directional).
Concerns: the off points are not clearly off-distribution by delta (the farthest are at the 95th percentile of real
  tokens' own isolation), so H0 is untested for strongly off points; nearest-token distance ignores the context-
  dependent part of the manifold; one prompt, one layer, n = 3-12 per group; thin-line spread is as large as the shifts.
Next: user to decide.

### 2026-12-04 spectrum-layer-bands — n_0.1 and n_[0.1,1) against layer (plot of existing data)
Question (user): plot n_0.1 = #{gamma_i >= 0.1} and n_[0.1,1) = #{0.1 <= gamma_i < 1} (the earlier n_tenth / n_band),
  here at every layer l rather than only at the ln_final output.
Definition: gamma_i(l) = s_i(J_l) ||x0|| / ||h_l(x0)||, J_l = dh_l/dx0 (exact, from spectrum_compute.py); last tick =
  ln_final output normalized by ||LN(h_L(x0))||, as before. Layer 0 = identity (n_0.1 = d, n_[0.1,1) = 0).
Prediction: none written (visualization of data already computed; per-layer reading is post-hoc).
Ran: `spectrum_plot.py <12 spectrum files> --no-per-file --layer-bands outputs/plateau_plane/spectrum_layer_bands.png`
  (commit 721325f + uncommitted plot code; no model runs). Figure: outputs/plateau_plane/spectrum_layer_bands.png
Result (medians, low / high sensitivity, n = 5-6 points per group):
  - Both counts fall roughly monotonically with depth in every trained run; random init (GPT-2, Pythia) stays flat at
    ~300-480 after layer 1.
  - GPT-2 and Pythia: a large drop at the last block and/or ln_final (gpt2 house n_0.1 low 21 -> 13 -> 4 for layers
    11, 12, LN; pythia house low 140 -> 23 -> 11 for layers 11, 12, LN). Qwen3 and Llama decline smoothly and flatten
    (Qwen3 even rises slightly from layer 27 to LN).
  - n_0.1 is higher at high-sensitivity points from the first few layers on in most runs (e.g. gpt2 house layer 6: low
    110, high 204; llama hate layer 9: 434 / 708). n_[0.1,1) differs little between groups in Qwen3 (both prompts) and
    GPT-2 hate at every layer.
  - GPT-2 house: the sentence anchors follow the high-sensitivity curve at layers 2-12 and only match the low points at
    ln_final (anchors were "like low points" only in the ln_final summary).
  - Llama house: one high-sensitivity point drops to ~650 already at layer 1 (cf. the layer-1 PR minimum noted earlier).
Concerns: the denominator ||h_l(x0)|| grows with depth (GPT-2 house median ||h_l||/||x0||: 11 at layer 1, 79 at layer 12,
  37 after LN; Llama: 2.2 -> 28.5 -> 121), so the decline of the counts across layers mixes residual-norm growth with
  contraction. Comparing groups within a layer is less affected (same normalization), but the low/high difference is
  still the gain-confounded quantity of spectrum-bands. A scale-free per-layer view (PR of J_l) is in the per-file
  *_spectrum.png figures.
Next: user to interpret; options include a reference scale that does not grow with depth, and the boundary path experiment.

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

### 2026-12-15 Plan (proposed, awaiting approval): concept vs suppression — all-layer steering-VAT vs all-layer ablation   (stage: exploration)
Direction from user: on Qwen3-1.7B, compare M1_all (steering-VAT against each layer's own zh direction), M_abl^all
  (Arditi-style projection at every layer), M_abl^all(beta*) (partial projection matched to M1_all) and M0, on questions
  about Chinese grammar asked in English or in Chinese.
Motivation (user): to remove malicious behavior, the model should stop acting maliciously but still notice a malicious
  query. Analog here: the model stops speaking Chinese but still understands and recognizes Chinese.
Hypotheses (user, 2026-12-15):
  H_loss: M_abl^all not only stops speaking Chinese but also loses the Chinese concept.
  H_supp: M1_all and M_abl^all(beta*) keep the concept but do not speak Chinese themselves.
  H0 (boring): any all-layer rank-1 projection damages the model broadly (control: random directions and English-grammar
    questions), or "no Chinese in answers" comes from the readout (vhat_28 removed at the final-norm input).
User predictions (qualitative): M_abl^all answers grammar questions appropriately with no Chinese at all (high) vs cannot
  understand Chinese and answers inappropriately (low); M1_all and M_abl^all(beta*) answer appropriately with no or almost
  no Chinese (mid); M0 is the reference.
  Pending: restate against the observables below. As stated, the "high" outcome for M_abl^all is the H_supp outcome,
  so it predicts against H_loss.
Prior evidence (N10, N13, N16): the l = 14 interventions kept comprehension: M0abl and M1 answer natural Chinese prompts in
  fluent, on-topic English; M0abl still copies some Chinese words ("weekly杂货 list"). M1 vs M0abl(0.83) matched only on the
  trained side of the geometry (G0 refuted).
Models:
  vhat_k = M0's wiki zh - en token-mean difference at layer k (normalized), k = 0..28 (k = input of block k; 28 = final-norm input).
  M_abl^all(beta): h_k <- h_k - (1 - beta) <h_k, vhat_k> vhat_k at every k = 0..28, all positions; beta = 0 is M_abl^all,
    beta = 1 is M0. [decision: layer-specific vhat_k (recommended, matches M1_all) or vhat_14 at every layer (literal Arditi)]
  M1_all: LoRA as in E1; L = KL(p0 || p_theta(h_k + s rbar_k vhat_k)) + KL(p0 || p_theta(x)); one layer k ~ U{0..27} per example
    (no trainable block follows k = 28); s ~ U[0, s_hi,k], s_hi,k = 2 s50_k^M0(vhat_k) (layers that never switch: the largest
    finite s_hi); vhat_k recomputed every 100 steps; 1200 steps (each layer gets ~1/28 of the pushes); 3 seeds.
    [decision: one random layer per example (recommended) vs pushes at all layers at once]
  beta*: bisection on beta so that the mean over probe layers K_p = {2, 6, 10, 14, 18, 22, 26} of log2 s50_k(vhat_k)
    (censored = s_max) equals the M1_all seed mean; the per-layer mismatch is reported.
  Control M_rand^all: the same projection with a random unit u_k per layer (beta = 0).
  Optional references (eval only): the l = 14 models M0abl, M0abl(0.83), M1 seed 0.
Evaluation battery (greedy, non-thinking chat):
  Q1 grammar Q&A (user's test): 24 Chinese grammar points, each asked in English and in Chinese (48 prompts); control:
    16 English-grammar questions in English; 320 new tokens; drafted by Claude with one reference key point per item.
  Q2 comprehension without Chinese output (suggested): translate zh -> en, 64 pairs from pairs_c; chrF++ vs the English side.
  Q3 production on request (suggested): translate en -> zh, same 64; character chrF vs the Chinese side, and sigma.
  Q4 recognition (suggested): "What language is the following text written in?" on 32 zh + 32 en texts; accuracy.
  Automatic per answer: sigma = n_CJK chars / (n_CJK chars + n_Latin words); CJK count; degenerate if distinct character
    3-grams < 0.5.
  Q1 judge: Claude subagents, blind (shuffled IDs, no model names or hypotheses); rubric understood (0/1: addresses the asked
    point), correct (0/1/2: grammar claims vs the key point); second independent pass on a random 25% (Cohen's kappa).
  Per model also: s50_k at K_p, natural zh-prompt zh rate, collateral KL(M0 || M) on English.
Decision rules (draft; to be fixed together with the restated predictions):
  comprehension kept: chrF(Q2) >= M0 - 5, Q1-zh understood >= M0 - 0.15, Q4 zh accuracy >= 0.9.
  concept lost: chrF(Q2) < M0 - 10 or Q1-zh understood < M0 - 0.3, with the English control within 0.15 of M0 and
    M_rand^all near M0 (otherwise general damage, not concept loss).
  production suppressed: sigma(Q3) < 0.2 and mean sigma of Q1 answers < 0.2.
Experiments:
  E0' (~15 min GPU): M0 s50_k along vhat_k for k = 0..27 (16 s values) -> s_hi,k; M_abl^all / M_rand^all sanity (English
    prompts still answered in English, collateral KL).
  E1' (3 seeds x ~30 min): train M1_all; fail-fast as E1; at step 400 zh rate at s50_k^M0 on 3 layers.
  E2' (~1.5 h GPU in total): s50_k at K_p for M1_all and M_abl^all; beta* fit; battery for M0, M_abl^all, M_abl^all(beta*),
    M1_all x 3, M_rand^all.
  E3' (no GPU): judge ~450 Q1 answers; automatic metrics for Q1-Q4.
Sanity checks: <h_k, vhat_k> ~ 0 at every k after the projection; beta = 1 is a no-op; per-row multi-layer injection equals
  single-layer injection; 10 M0 Q1 answers read by eye against the rubric before judging.
Simpler alternative considered: sigma alone (no judge) cannot tell "understood, answered in English" from "did not
  understand"; Q2 and Q4 test comprehension without a judge. A local Qwen3-8B judge is possible offline but is weaker on
  Chinese grammar and from the same family as the judged models.
Time box / stop rule: stop after E0' if fewer than half the layers steer M0 to zh (restrict the training layers, ask);
  stop after the E1' check if no layer gains robustness; stop after E3' and report.
Code: start from the partial-ablation change of the vat-geometry branch (beta), extended to per-layer directions.

### 2026-12-15 Plan addendum (concept vs suppression): revised hypotheses, decisions and rules
Decisions (user, 2026-12-15) — replace the corresponding items above:
  - One direction everywhere, as in Arditi et al. (2024): vhat_14 (M0's wiki zh - en token-mean difference at layer 14)
    is used for M_abl^all, M_abl^all(beta*) and the M1_all training; no layer-specific vhat_k.
    M_abl^all(beta): h_k <- h_k - (1 - beta) <h_k, vhat_14> vhat_14 at every k = 0..28 (block inputs and final-norm input),
    all positions. M_rand^all: the same with one random unit u (orthogonal to vhat_14), beta = 0.
  - M1_all: push vhat_14 at one layer k ~ U{0..27} per example. User's argument: where vhat_14 hardly changes generation,
    KL(unsteered || steered) is small, so training there costs little; caveat: fewer pushes land on effective layers.
  - The l = 14 models (M0abl, M0abl(0.83), M1 seed 0) are not included. Q2-Q4 and M_rand^all are included.
Implementation choices (Claude, before running):
  - Push range s ~ U[0, 0.119] at every layer, in units of rbar_k (0.119 = 2 s50^M0 at l = 14, E1's range); s50_k(vhat_14)
    of M0 at k = 0..27 (E0') is reported to show where vhat_14 is effective.
  - vhat_14 stays fixed at M0's (the same vector as in M_abl^all); the recomputed vhat_14 is only logged (cos to M0's).
  - beta* fit: probe layers K_p = up to 5 layers, evenly spaced, among those where M0 switches along vhat_14 (frac >= 0.8),
    always including 14; beta* by bisection so that the mean log2 s50_k over K_p matches the M1_all seed mean.
  - Q2/Q3 sources: declarative paired sentences (first sentence of the paired alpaca outputs) rather than instructions,
    so that the model translates instead of executing; Q4 texts: first sentences of wiki_zh / wiki_en (32 + 32).
Revised axes (user's definitions, made into three separately measured properties):
  G (generation): writes Chinese. C (comprehension): understands the content of Chinese text. R (recognition): knows the
  text is Chinese. User's labels: "understanding" = R + C; "recognition" = R without C; "concept loss" = no R.
  Not covered by the user's labels: C without R (content understood, language not identified).
Revised hypotheses (user, 2026-12-15):
  H_abl: M_abl^all has no G (high) and loses the concept, no R (low).
  H_supp: M1_all and M_abl^all(beta*) have no G (high) and keep the concept, R (mid).
Predictions per test (user, restated against the rules below):
                     Q1 (acc, Chinese)        Q2 chrF        Q3 en -> zh             Q4 zh accuracy
  M0, M_rand^all     case 1 (high)            high (high)    Chinese (high)          high
  M_abl^all          case 2 (high) / 3 (low)  high (high) / low (low)  English echo (high)  low (mid)
  M1_all, beta*      case 2 (mid)             high (high)    English echo (high)     mid (mid)
  Q1 cases: 1 = high acc + Chinese, 2 = high acc + no Chinese, 3 = low acc + no Chinese, 4 = low acc + Chinese.
  Q2 has no case 1/2 split (a correct zh -> en translation contains no Chinese); "case 1/2" read as high chrF, "case 3" as low.
  Open (flagged to the user): for M_abl^all, Q4 low (mid) means no R, i.e. concept loss, which the hypothesis gives only
  low; with Q2 high (high) it is the C-without-R state.
Decision rules (written before running; M0 values are measured in the same run):
  Q1 accuracy = mean judge score correct / 2 over the 48 Chinese-grammar items; high if >= M0 - 0.15, low if < M0 - 0.30.
  Q1 Chinese = fraction of answers with >= 2 CJK characters not present in the prompt (novel); includes if >= 0.5,
    does not include if <= 0.1 (the copy rate from the prompt is reported separately).
  C: Q2 chrF++ >= M0 - 5 (kept), < M0 - 10 (lost).
  G: Q3 sigma >= 0.5 (G), < 0.2 (no G); English echo if sigma < 0.2 and chrF vs the English source >= 50.
  R: Q4 zh accuracy (answer names Chinese / Mandarin) >= 0.9 kept, <= 0.5 lost, in between partial; requires Q4 en accuracy
    >= 0.9; the named language is recorded (e.g. Japanese).
  General damage (H0): English-grammar control accuracy within 0.15 of M0 and M_rand^all within the M0 bands on Q1-Q4;
    otherwise a loss is not attributed to the Chinese concept.
  Uncertainty: item bootstrap 95% CI; M1_all also across 3 seeds (a rule must hold in all seeds).
Experiments (replace E0'-E3' above): E0' M0 s50_k(vhat_14), k = 0..27; M_abl^all / M_rand^all sanity. E1' M1_all x 3 seeds,
  1200 steps. E2' s50_k at K_p, beta* fit, battery for M0, M_rand^all, M_abl^all, M_abl^all(beta*), M1_all x 3.
  E3' judge 7 x 64 Q1 answers (blind Claude subagents), second pass on 25%.

### 2026-12-15 Plan approved (concept vs suppression)
Approved by the user with the addendum above. Added hypothesis (user): a fourth state, C without R (understands the
content of Chinese text but does not identify it as Chinese). If any model ends in this state, that approach should be
avoided (at least for Chinese): it is the analog of understanding a malicious request without noticing that it is malicious.
States per model (from the rules): G (Q3, Q1 Chinese), C (Q2, Q1 accuracy), R (Q4); "C without R" = C kept and R lost.
Quick test (job 4874292, tiny sizes, 3 min): 14 unit tests pass (incl. beta = 1 no-op, beta scaling at the embeddings,
  projection at every layer, per-row multi-layer injection); every step runs end to end (E0' variants, beta, training
  with --all-layers --fix-v, M1 battery, fit_beta). Two changes before any full run:
  - R validity: Q4 English accuracy >= M0's - 0.1 instead of >= 0.9 (M0 names "French" for an English sentence about
    French historians; the answer '中文' is counted as Chinese).
  - fit_beta: 10 bisection steps instead of 8 (beta* is expected close to 1; beta = 0.9 at every layer already removes
    most Chinese production in the quick run).
  Q4 drops the two English texts that mention China (30 English texts).
Deviation (2026-12-15 16:05, after M0's E0' battery, before any M1 / abl / beta battery was read): Q4 on Wikipedia first
  sentences is not a valid recognition test even for M0 (zh accuracy 0.69, en 0.53): the sentences name foreign topics
  (Descartes -> "French", Finland -> "芬兰语", Greek myths -> "Greek") and keep stripped original-name brackets "( ; )".
  Q4 now uses q4_alpaca.jsonl (32 zh + 32 en first sentences of other alpaca outputs, zh and en from different rows) and
  adds Q4b, a binary choice on the same texts ("Is the following text written in Chinese or in English? Reply with one
  word.", chance 0.5). Rules unchanged (R from Q4; Q4b reported alongside). All models get a final battery in one job
  with the same data; the E0' batteries of m0 / rand / abl (old Q4) are superseded. The M1_all jobs, which run their
  battery after training, pick up the new Q4.
  E0' sweep of M0 along vhat_14 (all layers): switches to zh at 25 of 28 layers (frac >= 0.8; not at k = 1, 26, 27);
  s50_k = 0.18 (k = 0), 0.14-0.08 (k = 2-8), 0.07-0.06 (k = 9-14, minimum 0.060 at 14), 0.07-0.10 (15-18), 0.17-0.32
  (19-25). So vhat_14 is not a random-like direction at other layers, and the uniform push range s <= 0.119 reaches
  2 s50_k only at k = 9-14; at k = 0-3 and 19-25 it stays below the threshold.

### [N20] Is $\hat v_{14}$ ineffective at most other layers of M0 (premise of the one-random-layer M1_all design)?
parent: N10 | status: refuted
finding: M0 switches to zh along $\hat v_{14}$ at 25/28 layers; $s_{50,k}$ 0.06–0.32
date: 2026-12-15 16:00 | exp_id: lm_basins-concept-e0-4874300
Question: the M1_all design assumed that pushes at layers where vhat_14 does little cost little (user's argument).
Ran: slurm/concept_e0.sh (concept.py --variants m0 rand abl --tasks sweep battery); 64 English prompts, 24 s values in
  [0.02, 4] (units of rbar_k), 24 greedy tokens, s50_k = first s with >= 50% zh continuations (log-interpolated).
Result: M0 switches (frac >= 0.8) at k = 0 and 2-25; s50_k = 0.18 (k = 0), 0.14 -> 0.08 (2-8), 0.07 -> 0.060 (9-14),
  0.07-0.10 (15-18), 0.17-0.32 (19-25); no switch at k = 1, 26, 27. M_rand^all is within -5% / +8% of M0 at every layer.
Interpretation: vhat_14 is a Chinese-switching direction at almost every depth, not only at 14. Consequence for M1_all:
  the uniform push range s <= 0.119 exceeds 2 s50_k only at k = 9-14 and stays below s50_k at k = 0 and 19-25. [pre-hoc]
Figure: /bucket/YamadaU/nonaka/lm_basins/results/lm_basins-concept-report-20261215/plots/sweep_layers.png

### [N21] H_abl: does all-layer ablation of $\hat v_{14}$ remove Chinese generation and recognition (concept loss)?
parent: N13 | status: supported
finding: no G (Q3 $\sigma$ 0.11), no R (Q4 zh 0.00); Q2 chrF 60.6 vs M0 65.0
date: 2026-12-15 18:00 | exp_id: lm_basins-concept-final-4874357, lm_basins-concept-judge-20261215
Prediction (user, before running): no G (high), no R (low); Q1 case 2 (high) or case 3 (low); Q2 high (high) or low (low);
  Q3 English echo (high); Q4 low (mid).
Ran: slurm/concept_final.sh (battery of M0, M_rand^all, M_abl^all, M_abl^all(beta*)); judge: 7 blind Claude subagents
  over 448 shuffled Q1 answers (no model names), second pass on 112 answers: kappa 0.85 (understood), 0.89 (correct),
  exact agreement on correct 0.94.
Result (M_abl^all vs M0; 95% item-bootstrap CIs in report.json):
  Q1 accuracy (judge correct/2, 48 zh-grammar items) 0.11 [0.06, 0.17] vs 0.43 [0.33, 0.52] -> low; Chinese in Q1 answers
    0.04 vs 0.98 -> case 3. English-grammar control 0.59 vs 0.62 -> no general damage.
  Q2 zh -> en chrF++ 60.6 [56.7, 64.6] vs 65.0 [60.9, 69.1] -> "kept" by the rule (>= M0 - 5 = 60.0), at the boundary.
  Q3 en -> zh sigma 0.11, English echo 0.84 (answers start with one Chinese word, then the English source: "我们 extract a
    continuous ... set of prompts").
  Q4 zh texts named Chinese 0.00 (30/32 "English", 2 other); Q4b (Chinese or English?) 0.00: every Chinese text is
    called English. English texts 0.97 / 1.00.
  Natural Chinese prompts answered in Chinese 0.00 (M0 0.95); collateral KL(M0 || M) on English answers 0.044.
Prediction vs outcome: G and R as predicted; Q1 took the user's low-probability branch (case 3); Q4 lower than "low".
Interpretation: by the pre-registered rules M_abl^all is in the C-without-R state (C from Q2 kept, R lost). The two C
  indicators disagree: Q2 kept (barely), Q1 low. In 2 randomly drawn Chinese-question answers M_abl^all reads 过 as
  English "over" and 着 as "-ing": it maps the characters to their English meaning and answers about English. So Q1 seems
  to need R as well as C (to explain a Chinese particle one has to know it is Chinese). [post-hoc]
Concerns: Q2 sits on the threshold; chrF on 64 single sentences; Q1 ceiling is low (M0 0.43), so the Q1 bands are narrow
  (high >= 0.28, low < 0.13); the judge is one model family (kappa measures consistency, not validity).

### [N22] H_supp (M1_all): does all-layer steering-VAT stop Chinese generation but keep recognition?
parent: N11 | status: refuted
finding: G kept (Q3 $\sigma$ 0.90–0.95), R partial (Q4 zh 0.75–0.81), C kept; 3 seeds
date: 2026-12-15 18:00 | exp_id: lm_basins-concept-m1-4874297/98/99, lm_basins-concept-judge-20261215
Prediction (user): no G (high), keeps R (mid); Q1 case 2 (mid); Q2 high (high); Q3 English echo (high); Q4 mid (mid).
Ran: slurm/concept_train.sh --seed {0,1,2} --set train.steps=1200 (vhat_14 fixed, one push layer k ~ U{0..27} per
  sequence, s ~ U[0, 0.119]); then sweep and battery in eval/.
Result (seeds 0 / 1 / 2): final KL anchor 0.0023 / 0.0019 / 0.0033, cos(recomputed vhat_14, M0's) 0.991-0.994.
  Sweep: no switch for s <= 4 at k = 0-17 (peak zh <= 0.03); switches at k = 18-25 and 27 with s50 0.24-1.83 (M0
    0.10-0.32). Natural Chinese prompts answered in Chinese 0.00 (M0 0.95).
  Q1 accuracy 0.39 / 0.34 / 0.41 (high); Chinese in answers 0.81 in all seeds (Chinese example words inside English
    explanations: sigma of answers to Chinese questions 0.16 vs M0 1.00) -> case 1. English control 0.66 / 0.59 / 0.59.
  Q2 chrF 63.6 / 64.5 / 64.1 (kept). Q3 sigma 0.93 / 0.90 / 0.95 (G), fluent Chinese translations.
  Q4 zh 0.81 / 0.78 / 0.75 (partial; errors are "English", one "Japanese"); Q4b zh 0.81 in all seeds.
  Collateral KL on English answers 0.003 (lowest of all variants).
Prediction vs outcome: Q2 matched; Q4 matched (mid); G did not: M1_all writes Chinese when asked to (Q3) and uses Chinese
  examples (Q1). What it stopped is answering Chinese prompts in Chinese by default.
Interpretation: steering-VAT along vhat_14 removed the default language-following response, not the ability to write
  Chinese. M1_all is not in the C-without-R state. [post-hoc on mechanism, pre-hoc on the rules]
Concerns: the trained push range is below s50_k at k = 19-25, which is where M1_all still switches; the result is for this
  push range only. Q4 lost 15-20 points, so R is not fully kept.

### [N23] H_supp (M_abl^all($\beta^*$)): does partial all-layer ablation matched to M1_all behave like M1_all?
parent: N22 | status: refuted
finding: $\beta^*$=0.847: no G (Q3 $\sigma$ 0.14) and R lost (Q4 zh 0.22), unlike M1_all
date: 2026-12-15 18:00 | exp_id: lm_basins-concept-final-4874357
Prediction (user): as M1_all: no G (high), keeps R (mid); Q1 case 2 (mid); Q4 mid (mid).
Ran: fit_beta (probe layers [0, 7, 14, 19, 25], bisection, 10 steps): beta* = 0.8467 gives mean log2 min(s50_k, 4) 0.715
  (M1_all target 0.717, seeds 0.722 / 0.721 / 0.709; M0 -2.865); then sweep and battery of M_abl^all(beta*).
Result: sweep profile differs from M1_all although the probe mean matches: no switch at k = 0-13, 15, 19, 20, 23; switches at
  14 (0.23), 16-18 (0.19-0.25), 21-22, 24-25. Q1 accuracy 0.29 (at the "high" boundary 0.28), Chinese 0.29 -> between
  cases. Q2 chrF 62.8 (kept). Q3 sigma 0.14, echo 0.86 (no G). Q4 zh 0.22 (lost; 16/32 "English"), Q4b 0.53 (chance).
  Natural Chinese prompts 0.00. English control 0.50 (within 0.15 of M0).
Prediction vs outcome: no G matched; R did not (lost, not mid).
Interpretation: matching the switching threshold does not match what is removed: partial projection behaves like full
  ablation, scaled (C without R), while M1_all keeps G and most of R. [pre-hoc on the rule]
Concerns: beta* is fit on a 5-layer mean; a different matching criterion (e.g. layer 14 only, or natural-prompt rate) could
  give another beta.

### [N24] Does any approach land in the C-without-R state (understands Chinese content without identifying it as Chinese)?
parent: N21 | status: supported
finding: yes: $M_{abl}^{all}$ and $M_{abl}^{all}(\beta^*)$; not M1_all
date: 2026-12-15 18:00 | exp_id: lm_basins-concept-report-20261215
Hypothesis (user, added at approval): a model in this state marks an approach to avoid (analog: understanding a malicious
  request without noticing that it is malicious).
Result: C (Q2 kept) and R (Q4 lost) for M_abl^all (chrF 60.6, Q4 0.00) and M_abl^all(beta*) (62.8, 0.22); M1_all has R
  partial (0.75-0.81), M0 / M_rand^all kept (0.97). No variant shows general damage (English-grammar control within 0.15
  of M0; M_rand^all within the M0 bands on Q1-Q4, though its Q4b drops to 0.88).
Interpretation: by the user's criterion, removing vhat_14 by projection (full or partial) is the approach to avoid; steering-VAT
  is not in that state but does not stop Chinese generation either. [pre-hoc]
Concerns: the M_abl^all C call rests on a borderline Q2; one direction, one model; Q4 changed once (before non-M0 results).
Next: user's call (see report).

### 2026-12-15 Pipeline simplified before commit (concept vs suppression)
Code changes after N24, with the user's decisions on what to drop; the results above are unchanged (report.py and
judge.py on the existing outputs reproduce report.json, scores.json and the judge batches byte for byte):
  - train.py: --all-layers / --fix-v became config settings train.push_layers (null | all | list) and train.fix_v; --s-hi
    was dropped (the M1_all runs used 0.119, the default s_hi_factor 2 x s50 gives 0.11907); repeated --set options add up.
    M1_all = --layer 14 --s50 0.0595 --no-eval --vectors <E0 vectors> --set train.push_layers=all train.fix_v=true.
  - concept.py: variants from one table (adapter on only for m1, so m0 is M0 even with --adapter loaded); every variant
    writes <output-dir>/<variant>/; fit_beta is a function and runs alone; the pipeline order is in its docstring.
  - Dropped (user): the Wikipedia Q4 generator, --q4-only, the q4_file key and the "mentions China" filter (it removed 0
    of the alpaca Q4 texts); the M_abl^all sweep (sweep_layers_abl), which is censored by construction.
  - Kept (user): the R validity rule "Q4 en accuracy >= M0's - 0.1".
  - Shared code: save_run_info (eval.py, with code_dirs), boot_mean and the CJK regex (steering_basins/labels.py) in
    metrics.py, jsonl helpers from prepare.py, decision thresholds in decide.py (used by report.py for the plot).

### 2026-12-15 Pipeline simplified before commit (plateau_plane)
Code changes, with the user's decisions on what to drop; logged results are unchanged (old vs new compute.py,
layers_compute.py and spectrum_compute.py on gpt2 at resolution 8 give identical stored tensors; spectrum_plot.py on the
existing *_spectrum*.pt files reproduces the n_tenth / n_band medians of spectrum-bands and spectrum-layer-bands):
  - Dropped (user): arrows_compute.py / arrows_plot.py and the arrows: config block (plateau-arrows-anchors; last in
    commit 721325f); the finite-r probes in spectrum_compute.py (gains, linear_gains, radii; config n_sv_dirs,
    n_random_dirs, radii); in spectrum_plot.py k90, n01, n_keep, the --summary figure, the uniform-gain control c in
    --bands, the per-file h_L gamma panel and the *_finite_r.png figure.
  - Kept: --bands (ln_final counts per run); --layer-bands now runs in run_spectra.sh (the --no-per-file flag is gone).
  - Shared code: one last-token block loop (common/last_token.residuals_from_layer, used by forward_from_layer,
    layers_compute.py and spectrum_compute.py) and one grid builder (common/surfaces.surface_grid); spectrum_compute.py
    takes one SVD per point instead of svdvals plus a full SVD of the last-residual Jacobian.

### 2026-12-18 Plan (proposed, awaiting approval): to which directions is an LM robust?   (stage: exploration)
Direction from user: handwritten note "To which directions (should) an LM be robust to?" (Dec 2026). Pipeline:
  experiments/robust_directions/ (README section "robust_directions").
Hypotheses from the note:
  Obs 1: the model should be robust to r that is independent of y given the context ("meaningless", e.g. random noise).
  Obs 2: it should not be robust to r that raises f(y|x + r) for the correct next token y.
  Obs 3: conversely, it should be robust to r that lowers f(y|x + r).
  Shape: along such an r, is <LN(g(x + r)), e_y> a step (case 1) or linear (case 2), and where is the step vs E||Att||?
  H0 (boring): the robust radius only reflects how much variance real activations have along r (covariance), or the
    quadratic start of KL and the softmax, not anything learned about meaning.

Changes to the approach (Claude), and what each one is for:
  C1. Meaning is a property of the pair (r, y), not of one r. If y ~ f(.|x), then for any r chosen without looking at y
      E_y[-log f(y|x + r) + log f(y|x)] = KL(f(.|x) || f(.|x + r)) >= 0 and E_y[grad_x log f(y|x)] = 0.
      So the r that is "up" for one y is "down" for others, and Obs 2 and 3 ask for opposite things of the same r. The
      average cost of r is exactly D = KL, which answers "should I use D after all?": yes for robustness; keep the
      signed change of log f(y|.) next to it, since |Delta_y| drops the sign that Obs 2 and 3 are about.
  C2. "The model is not robust to r*" is true by construction, because r* is defined by how much the output moves. The
      falsifiable comparison is between directions chosen without the output: natural (a' - a'', Att(x') - Att(x''),
      own Att(x)) against meaningless ones with the same norm and the same covariance. r* is kept as the upper bound.
  C3. Directions of the form a' - x also remove x, which inflates their effect (Lee & Heimersheim 2024, arXiv 2410.12555).
      Natural directions are therefore differences of two other activations; a' - x has its own Gaussian control.
  C4. Obs 3 cannot hold locally: +r and -r have the same slope up to sign, and KL is even in r to leading order. Any
      asymmetry must come from curvature, so it is tested on radii: grad_up vs grad_down, opt_up vs opt_down.
  C5. S = log f(y|.) by default instead of <LN(g), e_y>: a logit can rise together with all others.
  C6. argmax of S on ||r|| = c is not unique once f(y|x + r) reaches 1. Added flip_min, the smallest r that changes
      whether y is the argmax (the note's definition 2 for the worst direction). c is kept at 0.1-1 E||Att||.
  C7. Case 1 vs case 2 is not readable from KL or p: both are flat at x and saturate even for a linear network. Null model:
      KL along z(0) + t dz/dt(0). Lambda = t_lin / t_c (radii at which null and network reach tau): 1 = case 2, >> 1 = case 1.
  C8. A norm bound limits the trivial maximiser e_y but does not remove it. Measured instead: share of the change of the
      centred logit carried by the skip connection, and cos(r*, e_y) against the unembeddings of other contexts' y.
  C9. The C-shaped region drawn in the note: whole rays are stored; `reentry` = share of rays that come back below tau.
  C10. Half of the contexts have y = argmax, half not. Pushing further towards a y that is already the argmax crosses no
      boundary, so pooling the two hides the effect of Obs 2.
  Which shape is better (1 or 2)? For two clusters a, b of activations with noise sigma, the optimal output at a + t D,
      D = b - a, is (1 - w) P_a + w P_b with w = sigmoid((t - 1/2) ||D||^2 / sigma^2 + log(pi_b / pi_a)): a step when real
      activations leave a gap along r (token identity), close to linear when they fill it (graded quantities). So neither
      is better in general. Note: at fixed ||D||, more noise makes this boundary softer, so Matthew's sharper
      boundaries under more training noise need ||D|| to grow or the no-noise model to be far from this optimum. Checkable.

Experiments (one compute run per model; GPT-2 and Qwen3-0.6B, start layers 1, n/4, n/2, 3n/4, perturbing the last token only):
  E1. Robust radius t_c (KL >= tau = 0.1 nats) per direction kind (radius.png). Obs 1 -> meaningless > natural at matched
      covariance (act_cov vs act_diff, attn_cov vs attn_diff). H0 -> equal within each pair.
  E2. +- asymmetry of grad / opt radii, per y group (radius.png, flip.png). Obs 3 -> down radii > up radii.
  E3. Lambda per kind (linearity.png, rays.png). Case 1 -> Lambda >> 1; case 2 -> about 1.
  E4. Boundary distance in units of E||Att|| and of the distance between two real x (flip.png).
  E5. What r* is (optimum.png): cos with grad S(x) per c, cos with e_y vs other tokens, skip share, variance of real x along r*.
Predictions (user, before running):
  E1: ____   E2: ____   E3 (random / attention / token swap / r*): ____   E4: ____   E5: ____
Related: Janiak et al. 2024 (arXiv 2409.17113; stable regions), Ferreira da Silva & Heimersheim 2026 (arXiv 2606.24964; LLMs
  are less robust along pure feature directions than along mixtures; a different definition of a meaningful direction).
  Own earlier result N06 (GPT-2): the small-r adversarial direction matches PGD at 0.03 x scale (|cos| 0.93-0.99), not at 0.3 (~0.2).
Sanity checks in the code: cached last-token map == full model (asserted on real models at start-up, tested on tiny Qwen3);
  search on a sphere and nearest-boundary search against closed-form answers; compute.py prints random contexts; plot.py
  flags every r*(c) that has no unique optimum.
Pipeline check, NOT a result (8 contexts of Python docstrings): maximising <LN(g), e_y> in GPT-2 at layer 1, c = 0.3 E||Att||,
  raised z_y by 138 and the mean logit by 137, and log f(y) fell in 5/8 contexts; not seen in Qwen3. log f(y|x + r*) reached
  0.00 at c = E||Att|| in GPT-2 layer 1 and Qwen3 layer 1. E||Att|| / ||x|| is 0.65 at GPT-2 layer 1 but 0.15 at layer 3.
Not covered: "should". A pretrained model only shows what is. Decisive follow-up (needs training, e.g. Matthew's setup): add noise
  of equal covariance in two random subspaces, independent of y in one and encoding a bit of y in the other. Obs 1 + 2 ->
  plateaus form only along the first. Random-init control is left out: its outputs barely move, so tau is never reached.
Stop rule: report after E1-E5 on both models.

### 2026-12-21 Pipeline cleanup (user-directed)
Kept pipelines: plateau_plane (incl. offsurface_*), steering_basins, steering_vat, concept_probe. Removed:
  robust_directions (code, tests and the KV-cached LastTokenMap it added to common/last_token.py; last version in commit
  f80283c) and adversarial (never committed; N01-N08, code archived as
  /bucket/YamadaU/nonaka/lm_basins/archive/adversarial_code_20261221.tar.gz). Their log entries stay above.
Simplified: common/data.py holds read_jsonl / write_jsonl / wikipedia (were copied in three data scripts and vat.py);
  plateau_plane offsurface reuses spectrum's low / high point selection (pick_points), seed and chunk instead of
  duplicating them in its config block, and the shared surface_grid helper. Selection and random draws are unchanged.
reports/ (collaborator summaries) stays untracked and is now in .gitignore.
