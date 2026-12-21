```mermaid
flowchart TD
  classDef open fill:#FFFFFF,stroke:#888888,color:#333
  classDef supported fill:#DCEBF7,stroke:#0072B2,color:#333
  classDef refuted fill:#FBE3D6,stroke:#D55E00,color:#333
  classDef inconclusive fill:#EEEEEE,stroke:#B0B0B0,color:#333
  classDef result fill:#FFFFFF,stroke:#555555,stroke-dasharray:4 3,color:#333
  N01["<b>N01</b>#nbsp;Is#nbsp;$$u_1$$#nbsp;one model-wide direction (H_glob)?"]:::refuted
  N01_r(["contexts: pairwise median#nbsp;$$|\cos|$$#nbsp;0.04-0.055 vs random 0.026"]):::result
  N01 --- N01_r
  N02["<b>N02</b>#nbsp;Is#nbsp;$$u_1$$#nbsp;shared within a plateau (H_zone)?"]:::supported
  N02_r(["within zone median#nbsp;$$|\cos|$$#nbsp;0.19-0.81 vs between 0.06-0.08"]):::result
  N02 --- N02_r
  N03["<b>N03</b>#nbsp;Is#nbsp;$$u_1$$#nbsp;the top-1 vs top-2 logit direction (H_dec)?"]:::supported
  N03_r(["median#nbsp;$$|\cos(u_1, \nabla(z_1-z_2))|$$#nbsp;0.64-0.91 (grid), 0.68-0.78 (ctx)"]):::result
  N03 --- N03_r
  N04["<b>N04</b>#nbsp;Is#nbsp;$$u_1$$#nbsp;a scale / outlier direction (H0)?"]:::refuted
  N04_r(["PC1, radial#nbsp;$$\approx$$#nbsp;random; outlier dims 0.15-0.18 at L3-9"]):::result
  N04 --- N04_r
  N05["<b>N05</b>#nbsp;Are plateau interiors flat except for one hole (H_hole vs H_iso)?"]:::refuted
  N05_r(["$$\kappa$$#nbsp;rises with sensitivity (Spearman 0.38 / 0.87 grids)"]):::result
  N05 --- N05_r
  N06["<b>N06</b>#nbsp;Is#nbsp;$$u_1$$#nbsp;a valid proxy for the finite-$$\epsilon$$#nbsp;adversarial direction?"]:::supported
  N06_r(["$$|\cos(r^*_{PGD},u_1)|$$#nbsp;0.93-0.99 at#nbsp;$$\epsilon$$=0.03, 0.56-0.89 at 0.1"]):::result
  N06 --- N06_r
  N07["<b>N07</b>#nbsp;Does the attack push every point to one shared #quot;sink#quot; token?"]:::refuted
  N07_r(["top target token covers 4-25% of points at max#nbsp;$$\epsilon$$"]):::result
  N07 --- N07_r
  N08["<b>N08</b>#nbsp;Control: is a shared#nbsp;$$u_1$$#nbsp;an architecture effect (random-init GPT-2)?"]:::inconclusive
  N08_r(["random init shares#nbsp;$$u_1$$#nbsp;MORE: median#nbsp;$$|\cos|$$#nbsp;0.20-0.33"]):::result
  N08 --- N08_r
  N09["<b>N09</b>#nbsp;Is the PR collapse of#nbsp;$$J_{LN}$$#nbsp;specific to on-manifold start points (L = 1)?"]:::inconclusive
  N09_r(["off points (up to#nbsp;$$\varphi=\theta_A$$) keep PR$$_{LN}$$#nbsp;1.1-4.5, like on points"]):::result
  N09 --- N09_r
  N10["<b>N10</b>#nbsp;E0: does en->zh steering of Qwen3-1.7B have a usable threshold, and what does rank-1 ablation predict?"]:::supported
  N10_r(["l=14,#nbsp;$$s_{50}(v)=0.060$$; M0abl blocks#nbsp;$$v$$,#nbsp;$$c_\perp$$#nbsp;3.2x harder, zh prompts -> English"]):::result
  N10 --- N10_r
  N11["<b>N11</b>#nbsp;E1+E2 H_robust: does steering-VAT raise the en->zh steering threshold along v?"]:::supported
  N11_r(["$$s_{50}(v)$$#nbsp;0.060 -> 0.22-0.24,#nbsp;$$G$$#nbsp;= 1.88-1.99 (3 seeds);#nbsp;$$K(u)$$#nbsp;= 0.98-1.11"]):::result
  N11 --- N11_r
  N12["<b>N12</b>#nbsp;(d) vs (b): does M1's robustness extend beyond span(v) more than rank-1 ablation predicts?"]:::refuted
  N12_r(["$$E(c_\perp)$$#nbsp;= -0.82 / -0.69 / -0.77 (rule: >= 0.5); M1 lies between M0 and M0abl"]):::result
  N12 --- N12_r
  N13["<b>N13</b>#nbsp;H_shared beyond rank-1: are natural Chinese prompts answered in Chinese less than under M0abl?"]:::inconclusive
  N13_r(["zh rate on zh prompts 0.95 -> 0.00 (M1, all seeds) = M0abl; test at ceiling"]):::result
  N13 --- N13_r
  N14["<b>N14</b>#nbsp;Does M1 actively cancel a v push in the middle layers (rho_k < rho_k^pass)?"]:::supported
  N14_r(["$$\rho_{16}$$#nbsp;0.60-0.62 vs passive 0.87-0.90 (M0: 1.04);#nbsp;$$\|\Delta h_{28}\|$$#nbsp;82x -> 7x"]):::result
  N14 --- N14_r
  N20["<b>N20</b>#nbsp;Is#nbsp;$$\hat v_{14}$$#nbsp;ineffective at most other layers of M0 (premise of the one-random-layer M1_all design)?"]:::refuted
  N20_r(["M0 switches to zh along#nbsp;$$\hat v_{14}$$#nbsp;at 25/28 layers;#nbsp;$$s_{50,k}$$#nbsp;0.06–0.32"]):::result
  N20 --- N20_r
  N21["<b>N21</b>#nbsp;H_abl: does all-layer ablation of#nbsp;$$\hat v_{14}$$#nbsp;remove Chinese generation and recognition (concept loss)?"]:::supported
  N21_r(["no G (Q3#nbsp;$$\sigma$$#nbsp;0.11), no R (Q4 zh 0.00); Q2 chrF 60.6 vs M0 65.0"]):::result
  N21 --- N21_r
  N22["<b>N22</b>#nbsp;H_supp (M1_all): does all-layer steering-VAT stop Chinese generation but keep recognition?"]:::refuted
  N22_r(["G kept (Q3#nbsp;$$\sigma$$#nbsp;0.90–0.95), R partial (Q4 zh 0.75–0.81), C kept; 3 seeds"]):::result
  N22 --- N22_r
  N23["<b>N23</b>#nbsp;H_supp (M_abl^all($$\beta^*$$)): does partial all-layer ablation matched to M1_all behave like M1_all?"]:::refuted
  N23_r(["$$\beta^*$$=0.847: no G (Q3#nbsp;$$\sigma$$#nbsp;0.14) and R lost (Q4 zh 0.22), unlike M1_all"]):::result
  N23 --- N23_r
  N24["<b>N24</b>#nbsp;Does any approach land in the C-without-R state (understands Chinese content without identifying it as Chinese)?"]:::supported
  N24_r(["yes:#nbsp;$$M_{abl}^{all}$$#nbsp;and#nbsp;$$M_{abl}^{all}(\beta^*)$$; not M1_all"]):::result
  N24 --- N24_r
  N01_r --> N02
  N02_r --> N03
  N01_r --> N04
  N06_r --> N07
  N01_r --> N08
  N10_r --> N11
  N11_r --> N12
  N11_r --> N13
  N11_r --> N14
  N10_r --> N20
  N13_r --> N21
  N11_r --> N22
  N22_r --> N23
  N21_r --> N24
```
