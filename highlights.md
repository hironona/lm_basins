# Highlights

- **Residual-shift arrows are not anchor-robust; the sentence activations are not special attractors** (gpt2, layer 0,
  "The house is big/large/in", spherical). Random anchors in the ' enough'/' and' zones look as much like local sinks
  as the sentence anchors (local score 0.10-0.42 vs 0.29); 'in' is not a sink (-0.01); fields agree only at mean cos 0.35.
  Confidence: medium. Status: exploratory (post-hoc local metric, 3 anchors/zone).
  Evidence: outputs/plateau_plane/gpt2/The_house_is_big_large_in__layer0_spherical_res100_arrows_{fields,scores}.png

- **Plateau zones contract through the layers, but mostly onto a line, not a point** (gpt2, layer 0 -> 12, same prompt).
  ' the' zone: in-plane spread shrinks 7x by layer 3 (near-point); ' enough'/' and': minor axis 6-13x, major only 2-2.6x,
  ending on one shared curve through big and large. Same picture with planes through random reference points.
  Ambient within-zone/total spread halves (0.52-0.69 -> 0.26-0.38 at layer 11) and re-expands at layer 12.
  Confidence: medium (one prompt, no convergence threshold). Status: exploratory.
  Evidence: outputs/plateau_plane/gpt2/The_house_is_big_large_in__layer0_spherical_res100_layers_res50_{stack3d,planes,spread}.png

- **PCA effective dimension of plateau zones grows across layers in GPT-2 and Qwen3-0.6B** (two prompts each); k90 2-3 ->
  4-16 in Qwen3. H3 as operationalized by k90 is not supported, but k90 measures how much the 2D sheet bends, not its
  intrinsic dimension, so this does not refute H3. Visually, GPT-2 "I hate" zones flow into their anchors' corners.
  Confidence: medium on the numbers, low on the interpretation. Status: exploratory.
  Evidence: outputs/plateau_plane/{gpt2,Qwen/Qwen3-0.6B}/*_layers_res50_{spread,planes}.png

- **Trained LMs compress the start-layer neighbourhood into few directions; random-init models do not** (GPT-2, Pythia,
  two prompts each). Directions with normalized gain gamma >= 0.1 at the ln_final output: trained 4-109 of 768, random
  init 316-477. Qwen3 / Llama keep 108-373 of 1024 / 2048. Confidence: medium. Status: exploratory.
  Evidence: outputs/plateau_plane/spectrum_summary.png
- **Plateau vs boundary points differ mainly in overall gain, not in the number of surviving dimensions** (8 runs):
  boundary points have 1.2-8.7x larger gains across the spectrum and 2-63x in the top direction; scale-free PR is lower
  at boundaries. H3 is not supported in its scale-free form. Confidence: low-medium (5-6 points per group). Status: exploratory.
  Evidence: <map stem>_spectrum.png per run, research_log 2026-11-29 spectrum-models
  Update 2026-11-29 (spectrum-bands): n_band = #{0.1 <= gamma < 1} is also smaller at low points (8/8 runs,
  against the user's prediction), and one uniform gain factor per run reproduces the high-point counts.
  Evidence: outputs/plateau_plane/spectrum_bands.png
- **The tail of the linear Jacobian spectrum is not real compression**: along the weakest direction the finite-r gain
  is 4e3-3e4x s_d already at r = 0.01 x anchor triangle. Confidence: high (all 8 runs). Status: exploratory.
- **GPT-2's small-eps adversarial direction u_1 (top eigenvector of the pulled-back Fisher metric G) is not a
  model-wide loophole; it is shared within argmax zones and mostly equals grad(z_top1 - z_top2).** Pairwise |cos| over
  200 contexts 0.04-0.055 (random 0.026) at layers 0-11; within zone 0.19-0.81 vs between 0.06-0.08; |cos(u_1,
  grad(z_1 - z_2))| median 0.64-0.91. Random-init GPT-2 shares u_1 more (0.20-0.33). Confidence: medium (one model,
  2 prompts). Status: exploratory. Evidence: lm_basins-4847896 plots/{globality,cos_matrix,grid_maps}.png
- **G is low-rank everywhere, and boundaries are more one-directional than plateau interiors** (kappa = lambda_1 / tr G
  rises with ||dp/dx||_F, Spearman 0.38 / 0.87 on the grids; PR 2-17 of 768). No plateau-specific "single hole".
  Confidence: medium. Status: exploratory. Evidence: lm_basins-4847896 plots/kappa_vs_sensitivity.png
- **u_1 = the finite-eps adversarial direction only up to eps ~ 0.03-0.1 x scale** (|cos(r*_PGD, u_1)| 0.93-0.99 at
  0.03, ~0.2 at 0.3); no shared target token. Confidence: high for the proxy range. Evidence: plots/attack_kl.png
- **The PR collapse of J_LN (to ~2-3 of 768) is not specific to on-manifold start points in GPT-2 "The house is"
  from layer 1**: real tokens, surface points and points moved off the anchor span by up to theta_A (0.66 rad) all end
  at PR 1.1-5.1; |dPR| <= 0.11 up to 0.3 theta_A. Caveat: the farthest off points are only at the 95th percentile of
  real tokens' nearest-neighbour distance, so strongly off-distribution points are untested. Confidence: low-medium.
  Status: exploratory. Evidence: lm_basins-offsurface-4853857 plots/offsurface_{pr_ln,delta}.png (N09)

- **Steering-VAT raises the en->zh steering threshold 4x, but stays within what rank-1 ablation predicts** (Qwen3-1.7B,
  LoRA, l = 14, 3 seeds). s50 along v 0.060 -> 0.22-0.24 (about 2x the largest training push); KL8 along v at s0 falls to
  0.4-0.5% of M0, random directions unchanged (K(u) 0.98-1.11). Along c_perp M1 gains 1.8-2.0x vs 3.2x for M0abl
  (E = -0.7 to -0.8); from l' = 10 and on natural Chinese prompts M1 behaves like M0abl (Chinese prompts answered in
  English, 0.95 -> 0.00). M0 amplifies a v push (rho_k ~ 0.9, ||Delta h|| x82); M1 damps it below passive in layers 15-20.
  Confidence: medium. Status: exploratory (one model, one layer, no adaptive attack).
  Evidence: /bucket/YamadaU/nonaka/lm_basins/results/lm_basins-vat-plot-4864960/plots/{curves,kl8,rho}.png, research_log N11-N14
- **All-layer ablation of the Chinese direction leaves models that translate Chinese but call it English; steering-VAT
  does not** (Qwen3-1.7B, vhat_14 at every layer). M_abl^all: Q2 zh->en chrF 60.6 (M0 65.0), Chinese texts named Chinese
  0.00 (M0 0.97), no Chinese generation (Q3 sigma 0.11). M_abl^all(beta* = 0.85) matched to M1_all's switching threshold:
  chrF 62.8, recognition 0.22. M1_all (3 seeds): chrF 63.6-64.5, recognition 0.75-0.81, still translates into Chinese
  (sigma 0.90-0.95) while answering Chinese prompts in English (0.95 -> 0.00). Confidence: medium (one model, one
  direction; M_abl^all's comprehension call is at the threshold). Status: exploratory.
  Evidence: /bucket/YamadaU/nonaka/lm_basins/results/lm_basins-concept-report-20261215/plots/battery.png, research_log N20-N24
