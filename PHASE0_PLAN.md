# SAAE — Phase 0 Implementation Plan
*Sparse Atlas Autoencoder: synthetic single-chart vertical slice*

> Scope chosen with the user: **Phase 0 only**, **PyTorch**, design **grounded in the reference papers** (read, not trusted from memory). This doc is the reviewable plan; no source code is written yet.

---

## 1. Context — why we are building this

The design brief (`manifold_native_featurization_brief.md`) argues that standard SAEs use the wrong primitive: they model concepts as fixed linear **directions**, but many concepts live on curved low-dimensional **manifolds** [Engels et al. 2025; Modell et al. 2025] (day→circle, number→helix, color→paraboloid, plus tori and Möbius bands). Forced to tile a curved object with straight atoms, trained SAEs land in a **"dilution"** regime [Bhalla, Fel et al. 2026] — the manifold is fragmented across many redundant, mixed-selectivity atoms, which in turn causes brittle steering [Sarfati et al. 2026], auto-interp failure, and seed instability.

The proposed fix: define a feature as a **flow** (a one-parameter group action whose orbit *is* the concept manifold), learn an **atlas** of parametrized charts whose atoms are `(which manifold, where on it)`, train with a **transport loss** (binding + equivariance + factoriality + isometry) that binds atoms into coherent objects, then **glue** charts over the **nerve** of their overlaps — assembling a *union of manifolds* [Brown et al. 2023] into one stratified object — and read topology off it via **sheaf cohomology** [Hansen & Gebhart 2020; Bodnar et al. 2022].

**Phase 0 is the minimal vertical slice that proves the core thesis on synthetic data with known ground truth**, before any LLM activations. It exercises every novel idea except superposition (Phase 1) and real activations (Phase 2): the bilinear chart decoder, typed + generic flows, the full transport loss with gauge-fixing, and the cohomology showpiece (Möbius vs. cylinder). It is CPU-friendly; Kaggle GPU is **not** needed until Phase 2.

### Phase 0 success criteria (from brief §9)
1. **Geometry recovery** — recover circle / helix / Möbius geometry from synthetic samples.
2. **Zero dilution** — effective rank of the active chart group ≈ intrinsic dimension (one bound object, not a fragmented tile-set), and beats a TopK-SAE baseline on dilution metrics.
3. **Topology** — computed `H¹` correctly distinguishes a Möbius cover from a cylinder cover.

---

## 2. Grounding (verified against the actual PDFs)

| Component | Source paper (in `papers/`) | What we reuse |
|---|---|---|
| Bilinear chart **decoder** | Dooms & Gauderis, *Bilinear autoencoders find interpretable manifolds* — `2605.08891` (`github.com/tdooms/bae`) | Quadratic maps are the minimal curvature-capturing family; **orthogonal init**; **Hoyer density** as a scale-invariant sparsity option; **eigendecomposition of the quadratic form for manifold visualization**. ⚠️ Their `X=xx⊤` lifting is their *encoder*; our decoder `g_i:ℝᵏ→ℝᵈ` is the inverse direction — we borrow technique/justification, not their architecture. |
| **Synthetic zoo** + **metrics** + **recovery theorem** | Bhalla, Fel et al., *Do SAEs Capture Concept Manifolds?* — `2604.28119` (`github.com/goodfire-ai/sae-manifold`) | Manifold parametrizations (circle `kᵢ=2`, helix `kᵢ=3`, Möbius `kᵢ=3`, torus `4`, sphere/Swiss-roll/disk/segment); **RMS-norm** normalization; random-orthonormal embedding into ℝᵈ; **sparse additive mixture** sampling; **restricted-R²**, **support size**, **effective rank**, **Ising/Louvain** dilution diagnostics; the **μ-incoherence + `|S*|=k` + recon-error ≤ λ** recovery theorem to mirror. |
| **Gluing / cohomology** | Hansen & Gebhart, *Sheaf Neural Networks* — `2012.06333`; Bodnar et al., *Neural Sheaf Diffusion* — `2202.04579` | Cellular sheaf (Def. 1): stalks + restriction maps `F_{v⊴e}`. Coboundary `δ`; **sheaf Laplacian `L_F = δᵀδ`** (Def. 2); `H⁰ = ker δ = ker L_F`; `dim H¹ = dim C¹ − rank δ`. **O(d)-bundle / connection-Laplacian** view; a **single sign-flipped restriction map** turns a trivial bundle (cylinder) into a twisted one (Möbius). |

---

## 3. Tech stack & repo layout

- **PyTorch** — model (`/model`) and transport loss (`/loss`); autograd Jacobians for the pullback metric.
- **NumPy / SciPy** — synthetic zoo (`/data`), metrics (`/metric`, `/eval`), and the sheaf-cohomology core (`/glue`, pure linear algebra).
- **matplotlib / plotly** — manifold + nerve visualizations.
- No external SAE library needed for Phase 0; one small TopK-SAE baseline is written in-repo.

```
SAAE/
├── data/          synthetic manifold zoo, transport-pair (sweep) generator
├── model/         encoder/router, typed+generic chart bank, bilinear decoder, action head
├── loss/          recon, sparsity, binding, equivariance, factoriality, isometry; gauge fixing
├── glue/          nerve construction, transition-map estimation, sheaf Laplacian, H^0/H^1
├── metric/        pullback metric, effective rank, restricted-R^2, dilution + topology metrics
├── eval/          geometry-recovery + dilution + topology reports; baseline runner
├── baselines/     TopK SAE wrapper (the dilution contrast)
├── experiments/   phase0 configs + the 0a..0e driver scripts
└── tests/         unit tests (sheaf Laplacian, generators, gauge, metrics)
```

---

## 4. Component designs

### 4.1 `/data` — synthetic manifold zoo (grounded in Bhalla, Fel et al. 2026, App. E)
- Parametric generators returning intrinsic coord `θ`, ambient point, and ground-truth `(generator G, intrinsic dim, topology)`:
  - **segment** `kᵢ=1`, **circle** `kᵢ=2`, **helix** `kᵢ=3`, **torus T²** `kᵢ=4`, **sphere** `kᵢ=3`, **Swiss roll** `kᵢ=3`, **Möbius band** `kᵢ=3`.
- Pipeline per instance: sample θ → embed → **RMS-normalize** (Bhalla Eq. 12) → map into ℝᵈ via a random **orthonormal** basis (QR) → add small Gaussian noise (σ≈1e-3). Default ambient `d = 64` (Bhalla uses 128; smaller keeps Phase 0 fast — configurable).
- **Transport-pair generator** (the data the loss needs): templated **sweeps** — fix a chart, draw `θ` and a step `a`, emit `(x=g(θ), x'=g(θ+aG), a, c)`. Supervised-action by default; a slowness-only variant drops `a` and uses small random steps.
- The **Möbius/cylinder line-bundle** generator (for the topology test): base angle `φ∈[0,2π)` × fiber `t∈[−w,w]`; cylinder = product, Möbius = half-twist on the fiber.

### 4.2 `/model` — the Sparse Atlas Autoencoder
- **Encoder / router** `E(x)`: shared trunk → (a) **gates** `gate_i(x)∈[0,1]` over the chart bank with **BatchTopK over charts** (sparse at the chart level, not scalar atoms); (b) per active chart, an intrinsic-coordinate head `z_i(x)∈ℝ^{kᵢ}` (project onto the chart subspace, small MLP to the coordinate).
- **Chart bank**:
  - **Typed charts** — fixed generator `G_i` from the library (`line: G=0`; `circle: [[0,−1],[1,0]]`; `torus`: block-diag of circle blocks), learnable subspace `V_i` (a per-chart decoder subspace as the atomic unit, à la SASA [Dalili & Mahdavi 2026]) and origin `b_i`.
  - **Generic charts** — learned `G_i` (a `kᵢ×kᵢ` matrix; flow = `exp(a·G_i)` via `torch.matrix_exp`), learned `kᵢ` via a width/nesting prior. Introduced only after typed charts warm-start.
- **Decoder** — bilinear (≥quadratic) immersion per brief §2.3; the quadratic family as the minimal curvature-capturing primitive is from **Dooms & Gauderis 2026** (bilinear AEs):
  `g_i(z) = b_i + V_i z + ( zᵀQ_i⁽¹⁾z, …, zᵀQ_i⁽ᵈ⁾z )`, reconstruction `x̂ = Σ_{i∈S} g_i(z_i)`.
  For typed Phase 0 charts `kᵢ≤3`, the quadratic part is only `d·kᵢ(kᵢ+1)/2` params (cheap; no low-rank needed) — **low-rank `Q` factorization is reserved for generic / larger-`k` charts**. Orthogonal init for `V_i` (per Dooms & Gauderis 2026).
- **Action head** (inferred-action variant, later in Phase 0): small head on a pair `(x,x')` predicting relative action `â` and driven chart `c`, so the loss never needs ground-truth `a` — a JEPA-style latent action-predictor [Ghaemi et al. 2025 (seq-JEPA); Garrido et al. 2024 (Image World Models)].

### 4.3 `/loss` — transport loss + gauge fixing (brief §4, §2.6)
```
L = L_recon + λ_s · sparsity(gates) + λ_t · L_transport
L_transport(x,x',a,c) =
    α·Σ_i |gate_i(x) − gate_i(x')|                 # (1) binding  — kills dilution
  + γ·‖ z_c(x') − exp(a·G_c)·z_c(x) ‖²             # (2) equivariance (flow) — steering = flowing
  + β·Σ_{j≠c} ‖ z_j(x') − z_j(x) ‖²                # (3) factoriality — untouched concepts don't move
  + δ·( ‖ z_c(x') − z_c(x) ‖ − η·|a| )²            # (4) isometry — load-bearing vs. collapse
```
- **Term provenance**: the **equivariance / flow** term is a JEPA-style latent action-predictor [Ghaemi et al. 2025; Garrido et al. 2024]. **Binding**, **factoriality**, and **isometry** are the brief's own contributions — the isometry / "distance encodes uncertainty" framing follows **Karkada et al. 2026** (`2602.15029`).
- **Gauge fixing from step 0** (else the optimizer wanders): unit-speed coordinates via the isometry term (fix `η`), chart **origin = activation centroid**, fixed orientation.
- **Curriculum** (brief §4 optimization notes): stabilize reconstruction → anneal `λ_t` up → warm-start typed charts → open generic charts; gate-temperature annealing to tame routing.

### 4.4 `/glue` — nerve + sheaf cohomology (grounded; ~pure NumPy)
- **Nerve `N`**: charts = vertices; edge per populated pairwise overlap `U_ij` (charts co-active on a shared region); higher simplices per triple overlap.
- **Transition / restriction maps**: on each overlap, estimate `ψ_ij` by **orthogonal Procrustes** between the two charts' recovered coordinates on shared points → an `O(k)` matrix (a discrete `O(d)`-bundle restriction map). For the line bundle this collapses to a sign `±1`.
- **Cohomology** (Bodnar et al. 2022, Def. 2; Hansen & Gebhart 2020): assemble coboundary `δ⁰` from restriction maps — for oriented edge `e=(u,v)`, `(δx)_e = F_{v⊴e}x_v − F_{u⊴e}x_u`; sheaf Laplacian `L_F = δᵀδ`; compute `dim H⁰ = dim ker L_F` (via SVD null-space / smallest eigenvalues), `rank δ`, `dim H¹ = dim C¹ − rank δ`, and `λ_min(L_F)`.
- **Möbius test**: cover the base circle with `n≥3` charts; cylinder restriction maps all `+1` → `H⁰=H¹=1`, `λ_min=0`; one sign-flip (holonomy −1) → `H⁰=H¹=0`, `λ_min>0`. The obstruction class is the holonomy / `w₁∈H¹(S¹;ℤ/2)`.
- **Cocycle check** (brief §2.5): verify `ψ_ii=id`, `ψ_ij=ψ_ji⁻¹`, `ψ_ik=ψ_jk∘ψ_ij` on triples; a non-coboundary cocycle = the obstruction.

### 4.5 `/metric` + `/eval` — measurement (grounded in Bhalla, Fel et al. 2026)
- **Geometry recovery**: restricted/manifold **R²**; **intrinsic-dim** estimate of the active group vs. ground truth; **Chamfer/Hausdorff** decoded-chart→true-manifold; topology match (recovered nerve homology vs. ground truth).
- **Dilution**: **atoms/effective-rank** of the active group (target ≈ intrinsic dim); **support size** (Bhalla App. E filtering); optional **Ising-coupling / Louvain** community check (one community per concept).
- **Pullback metric** `𝔤_i(z)=J_{g_i}(z)ᵀJ_{g_i}(z)` via autograd Jacobian — for isometry diagnostics and (later) geodesic steering.

### 4.6 `/baselines` — TopK SAE
- Minimal TopK SAE (same width/data) to reproduce the **dilution contrast**: it should fragment the circle/helix across many mixed atoms where the atlas binds them into one object. This is the headline comparison for success criterion #2.

### 4.7 Recovery target & conjecture (what the Phase 0 gates implicitly test)
Two prior theorems bracket the brief's recovery conjecture (§2.6):
- **Bhalla, Fel et al. 2026** (idealized, *dictionary* form): if the dictionary is **μ-incoherent** (`μ < 1/(2k−1)`), the manifold's ambient subspace is spanned by `k` atoms (`|S*| = k`), and reconstruction error ≤ `λ`, the SAE **captures** the manifold at precision `O(λ)`, recovered up to **permutation + scale**.
- **Dalili & Mahdavi 2026 (SASA)** (*subspace* form — the closer parallel to us): once a group's block size `r ≥ dᵢ`, a single decoder **subspace** both represents the whole feature slice and is the **global minimizer**, **unique up to block index + orthogonal rotation** — exactly our gauge (chart permutation + `O(kᵢ)` on the coordinate).

**Our conjecture** adds **dynamics** on top of the static subspace result: if (i) active charts per sample are sparse, (ii) chart ambient subspaces are mutually incoherent, and (iii) transport pairs exercise each chart's flow, then the transport-loss minimizer recovers the true charts **and their generators `Gᵢ`** up to gauge (chart permutation + `O(kᵢ)` reparametrization, with the isometry term fixing unit-speed / origin / orientation). The subspace part `Vᵢ` inherits SASA's guarantee; the **new** content is recovering the *flow* `exp(a·Gᵢ)`, which no prior result covers.

This is what the §5 gates operationalize: **0b** effective rank ≈ intrinsic dim (capture, not dilution); **0c** learned `Gᵢ` ≈ true generator up to gauge **and** cross-seed atlases isometric (identifiability under the stated gauge).

---

## 5. Execution order (de-risking sub-milestones, each with a gate)

| # | Milestone | Success gate |
|---|---|---|
| **0a** | `/data` zoo + visualization (no learning) | Ground-truth manifolds + nerve render correctly; sweep pairs `(x,x',a,c)` satisfy `g(θ+aG)=g(θ)·exp` numerically. |
| **0b** | Single **typed circle** chart: encoder→`z`, bilinear decoder, full loss, gauge fixing | Recover the circle; effective rank ≈ 2; restricted-R² peaks at `k=2`; beats TopK-SAE baseline on support size / dilution. |
| **0c** | Add **helix** + the **generic (learned-G)** chart | Learned `G` ≈ true generator up to gauge; helix recovered; cross-seed atlases isometric (Procrustes). |
| **0d** | `/glue` + cohomology on a **hand-built** nerve | Unit tests pass: constant sheaf → graph Laplacian; signed `n`-cycle → `H⁰/H¹` dims as predicted; Möbius vs. cylinder separated. |
| **0e** | **End-to-end**: learn charts on Möbius samples → build nerve from learned charts → detect twist | **Brief success criterion**: computed `H¹` distinguishes learned Möbius cover from cylinder cover. |

---

## 6. Verification

- **Unit tests** (`/tests`): (a) sheaf Laplacian — constant sheaf equals the scalar graph Laplacian; a signed cycle gives the predicted `H⁰/H¹`; (b) `exp(aG)` flows match closed-form for line/circle/torus; (c) gauge invariants (unit-speed, centroid origin) hold post-training; (d) metric formulas on a known manifold (circle effective rank → 2).
- **Synthetic recovery** (`/eval`): metrics-vs-ground-truth table per manifold; atlas vs. TopK-SAE dilution comparison.
- **End-to-end driver**: `experiments/phase0/run.py` produces the metrics table + manifold/nerve figures + the Möbius-vs-cylinder cohomology result. Runs on CPU in minutes.

---

## 7. Risks & mitigations (brief §10, scoped to Phase 0)
- **Collapse to trivial code** — detect: good recon but degenerate coordinates / isometry spikes. Mitigate: isometry term + unit-speed gauge (load-bearing).
- **Routing instability** — detect: gate assignments thrash. Mitigate: curriculum (few→many charts), warm-start typed charts, gate-temperature annealing.
- **Gauge non-identifiability** — detect: cross-seed atlases not isometric. Mitigate: tighten gauge constraints; Procrustes-align before comparing.
- **Cohomology correctness** — detect: wrong `H¹` on known bundles. Mitigate: the `/tests` against constant/ signed-cycle sheaves before any learned nerve.

---

## 8. Defaults chosen (flag if you'd change any)
- Synthetic ambient `d = 64`; noise σ ≈ 1e-3; chart-bank width ≈ small multiple of #true-charts.
- **Supervised-action** sweeps first (known `a`); inferred-action + slowness-only added at 0c/0e.
- **Typed charts first** (line/circle/torus), generic learned-`G` charts opened after warm-start.
- Möbius topology test built as a **line-bundle over the base circle** (cleanest `H¹` signal), in addition to the full immersed-band recovery.
- TopK SAE is the single Phase 0 baseline (full baseline suite — SASA, Matryoshka, etc. — deferred to later phases).

---

## 9. Method provenance — what comes from where

*"read & verified" = I extracted and checked the PDF text; "from brief" = the brief attributes it and I confirmed the paper's identity/title/authors but did not re-read its method; "motivation" = cited as evidence/framing, not an implemented mechanism.*

| Method component (our plan) | Source | Status |
|---|---|---|
| Bilinear / ≥quadratic chart **decoder** `g_i` (curvature); orthogonal init; eigendecomposition for manifold visualization; Hoyer-density sparsity option | **Dooms & Gauderis 2026**, *Bilinear autoencoders find interpretable manifolds* (`2605.08891`) | read & verified |
| Per-chart **decoder subspace** `V_i` as the atomic unit; **Top-s group gating** (≈ our chart-level routing); **nuclear-norm rank** adaptation (≈ our effective-rank target); subspace recovery unique up to **block index + orthogonal rotation** (= our gauge); the SASA baseline | **Dalili & Mahdavi 2026**, *Subspace-Aware Sparse Autoencoders* (`2606.06333`) | read & verified |
| **"Dilution"** diagnosis; the **idealized recovery theorem** (μ-incoherence, `|S*|=k`, recon-error ≤ λ); **synthetic manifold zoo** + normalization; metrics (**restricted-R²**, support size, effective rank, **Ising / Louvain** community detection) | **Bhalla, Fel et al. 2026**, *Do SAEs Capture Concept Manifolds?* (`2604.28119`) | read & verified |
| **Equivariance / flow** loss term as a latent **relative-action predictor** (encode view + relative action → predict next representation); the **action head** (inferred-action) | **Ghaemi et al. 2025**, *seq-JEPA* (`2505.03176`); **Garrido et al. 2024**, *Image World Models / IWM* (`2403.00504`) | read & verified |
| **Cellular sheaf**; **sheaf Laplacian** `L_F=δᵀδ`; gluing over the nerve; **H⁰/H¹**; `O(d)`-bundle / connection-Laplacian view; sign-flip = twist | **Hansen & Gebhart 2020**, *Sheaf Neural Networks* (`2012.06333`); **Bodnar et al. 2022**, *Neural Sheaf Diffusion* (`2202.04579`) | read & verified |
| **Union-of-manifolds** framing of the glued global object | **Brown et al. 2023**, *Verifying the Union of Manifolds Hypothesis* (`2207.02862`) | motivation |
| Concepts are **multi-dimensional / non-linear** (empirical basis for "features ≠ 1-D directions") | **Engels et al. 2025**, *Not All LM Features Are One-Dimensionally Linear* (`2405.14860`) | motivation |
| **Origins** of representation manifolds; feature-splitting as a symptom of multi-dim features | **Modell et al. 2025**, *The Origins of Representation Manifolds in LLMs* (`2505.18235`) | motivation |
| **Dynamics / steering along manifolds** (steering = geodesic) | **Sarfati et al. 2026**, *The Shape of Beliefs* (`2602.02315`) | motivation |
| Cross-model **universality** of the global object (Phase 4 metric) | **Huh et al. 2024**, *Platonic Representation Hypothesis* (`2405.07987`); **Marcos-Manchón et al. 2026**, *Platonic Representations in the Human Brain* (`2605.20496`) | motivation (Phase 4) |
| Matryoshka-style **nested coordinate** for learning `kᵢ` (generic charts) | **Bussmann et al. 2025**, *Learning Multi-Level Features with Matryoshka SAEs* (`2503.17547`) | identified; PDF added to `papers/` |
| Isometry / **"distance encodes uncertainty"**; symmetry in data statistics → curved representation geometry | **Karkada et al. 2026**, *Symmetry in language statistics shapes the geometry of model representations* (`2602.15029`) | identified; PDF added to `papers/` |

**Novel to this work (no single source):** the **binding** loss term; the **chart-as-flow** primitive itself; the specific **transport-loss** combination; and gluing *learned* charts via sheaf cohomology to read concept topology. The brief also cites vec2vec (Jha et al. 2025, universal embedding geometry) for Phase 4 — referenced, not in `papers/`.

## 10. References

- **[Bhalla, Fel et al. 2026]** U. Bhalla, T. Fel, C. Rager, S. Feucht, T. Haklay, D. Wurgaft, S. Boppana, M. Kowal, V. Shyam, J. Merullo, et al. *Do Sparse Autoencoders Capture Concept Manifolds?* arXiv:2604.28119, 2026. `github.com/goodfire-ai/sae-manifold`
- **[Bodnar et al. 2022]** C. Bodnar, B. P. Chamberlain, et al. *Neural Sheaf Diffusion: A Topological Perspective on Heterophily and Oversmoothing in GNNs.* arXiv:2202.04579, 2022 (NeurIPS 2022).
- **[Brown et al. 2023]** B. C. A. Brown, et al. *Verifying the Union of Manifolds Hypothesis for Image Data.* arXiv:2207.02862, ICLR 2023.
- **[Bussmann et al. 2025]** B. Bussmann, N. Nabeshima, A. Karvonen, N. Nanda. *Learning Multi-Level Features with Matryoshka Sparse Autoencoders.* arXiv:2503.17547, 2025.
- **[Dalili & Mahdavi 2026]** S. A. Dalili, M. Mahdavi. *Subspace-Aware Sparse Autoencoders for Effective Mechanistic Interpretability.* arXiv:2606.06333, 2026.
- **[Dooms & Gauderis 2026]** T. Dooms, W. Gauderis. *Bilinear autoencoders find interpretable manifolds.* arXiv:2605.08891, 2026. `github.com/tdooms/bae`
- **[Engels et al. 2025]** J. Engels, et al. *Not All Language Model Features Are One-Dimensionally Linear.* arXiv:2405.14860, ICLR 2025.
- **[Garrido et al. 2024]** Q. Garrido, M. Assran, N. Ballas, A. Bardes, L. Najman, Y. LeCun. *Learning and Leveraging World Models in Visual Representation Learning (IWM).* arXiv:2403.00504, 2024.
- **[Ghaemi et al. 2025]** H. Ghaemi, et al. *seq-JEPA: Autoregressive Predictive Learning of Invariant-Equivariant World Models.* arXiv:2505.03176, 2025.
- **[Hansen & Gebhart 2020]** J. Hansen, T. Gebhart. *Sheaf Neural Networks.* arXiv:2012.06333, 2020 (NeurIPS 2020 TDA Workshop).
- **[Huh et al. 2024]** M. Huh, B. Cheung, T. Wang, P. Isola. *The Platonic Representation Hypothesis.* arXiv:2405.07987, ICML 2024.
- **[Karkada et al. 2026]** D. Karkada, D. J. Korchinski, A. Nava, M. Wyart, Y. Bahri. *Symmetry in language statistics shapes the geometry of model representations.* arXiv:2602.15029, 2026.
- **[Marcos-Manchón et al. 2026]** P. Marcos-Manchón, R. Jha, et al. *Platonic Representations in the Human Brain: Unsupervised Recovery of Universal Geometry.* arXiv:2605.20496, 2026.
- **[Modell et al. 2025]** A. Modell, et al. *The Origins of Representation Manifolds in Large Language Models.* arXiv:2505.18235, 2025.
- **[Sarfati et al. 2026]** R. Sarfati, E. Bigelow, D. Wurgaft, S. Boppana, J. Merullo, et al. *The Shape of Beliefs: Geometry, Dynamics, and Interventions along Representation Manifolds of Language Models' Posteriors.* arXiv:2602.02315, 2026.
