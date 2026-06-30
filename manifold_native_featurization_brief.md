# Manifold-Native Featurization via Flows — Research & Experiment Brief

**Handoff target:** Claude Code (agentic implementation).
**One-line thesis:** Define an interpretability feature by *how it transforms a representation* (a **flow** — a one-parameter group action whose orbit is the concept's manifold), not by *where it points* (a fixed direction). Build a **sparse atlas autoencoder** whose atomic unit is a parametrized chart, train it with a **transport loss** that binds atoms into coherent geometric objects, then assemble the discovered charts into a **single global stratified object** by gluing them over the **nerve** of their overlaps (a cellular sheaf), using **sheaf cohomology** to detect topological obstructions (twists, holes, genuinely-separate concepts).

This brief is self-contained: it carries the full mathematical framework, architecture, loss, data plan, baselines, metrics, ablations, a phased schedule, and known risks.

---

## 1. Motivation and the failures we are fixing

Standard sparse autoencoders (SAEs) assume the Linear Representation Hypothesis: concepts are independent 1-D directions, compose additively, and are read off by linear projection. Recent evidence says many concepts instead live on curved low-dimensional **manifolds** (days→circle, number→line/helix, color→paraboloid, plus tori, Möbius bands, Swiss rolls). An additive dictionary of straight directions can only approximate a curved object by **tiling** it with many localized atoms, and trained SAEs do this incoherently — they land in a **"dilution"** regime where the manifold is fragmented across many redundant, mixed-selectivity atoms (Bhalla et al. 2026, arXiv:2604.28119).

Four downstream pathologies are all symptoms of this single "wrong primitive" problem, and are our concrete targets:
1. **Dilution / fragmentation** — geometry survives but is invisible at any single atom; only the group means anything.
2. **Brittle steering** — single-feature interventions push *off* the manifold; behavior changes unpredictably.
3. **Auto-interp failure** — labeling one atom (a fragment of a larger object) fails or hallucinates.
4. **Dictionary instability** — different seeds give different atom sets (different *atlases* of the same object).

Foundational context the implementation should pull and skim:
- Bhalla et al. 2026 — "Do Sparse Autoencoders Capture Concept Manifolds?" arXiv:2604.28119 (the dilution result; idealized recovery theorem).
- "Subspace-Aware Sparse Autoencoders (SASA)" arXiv:2606.06333 (learns a decoder *subspace* as the unit; static, no dynamics term — we add the dynamics).
- "Bilinear autoencoders find interpretable manifolds" arXiv:2605.08891 (quadratic latents give curvature).
- Engels et al. — "Not All Language Model Features Are Linear" (multi-dimensional / circular features; verify ID by search).
- Modell et al. 2025 — origins of representation manifolds; feature-splitting as a symptom of multi-dim features (verify ID).
- Karkada et al. — representation geometry reflects data symmetry/statistics; distance encodes uncertainty (verify ID).
- Sarfati et al. 2026 — "The shape of beliefs: geometry, dynamics, and interventions along representation manifolds" arXiv:2602.02315 (dynamics/steering along LLM manifolds).
- Union-of-Manifolds Hypothesis — arXiv:2207.02862 (data = union of manifolds of varying intrinsic dim — the precursor to our *glued* global object).
- Platonic Representation Hypothesis — arXiv:2405.07987; universal geometry / vec2vec (Jha et al. 2025) and brain version arXiv:2605.20496 (evidence that the global object is partly shared across models).
- Neural Sheaf Diffusion — arXiv:2202.04579; Sheaf Neural Networks (Hansen & Gebhart) (cellular sheaves: stalks + restriction maps, gluing, cohomology).
- Equivariant world models — seq-JEPA arXiv:2505.03176, Image World Models arXiv:2403.00504 (the equivariance/relative-action machinery our transport loss builds on).

---

## 2. Mathematical framework

### 2.1 Generative model (additive mixture of charts)
A model activation `x ∈ R^d` is a sparse sum of points drawn from a few immersed low-dimensional manifolds:
```
x = Σ_{i ∈ S(x)} g_i(z_i),    |S(x)| small (sparse support over charts)
```
- Chart `i`: intrinsic coordinate `z_i ∈ R^{k_i}` (k_i = intrinsic dim, e.g. 1 for a line, 2 for a circle/paraboloid), immersion `g_i: R^{k_i} → R^d`.
- An ordinary SAE is the degenerate case `k_i = 1`, `g_i(z) = z · v_i` (a ray). We generalize `g_i` to curve.

### 2.2 Charts as orbits; the flow and its generator
Each chart's manifold is the **orbit of a one-parameter group** acting on its coordinate plane:
```
Φ_a(z) = exp(a · G_i) · z,     manifold_i = { exp(t G_i) z_0 : t }
```
- `G_i` = infinitesimal generator (Lie-algebra element; a `k_i × k_i` matrix).
- **Typed charts** fix `G_i` from a small library:
  - line: `G = 0`, translation coordinate, `Φ_a(θ) = θ + a`
  - circle: `G = [[0,-1],[1,0]]` (skew), `Φ_a` rotates `(cosθ, sinθ)` by `a`
  - torus `T^n`: block-diagonal sum of circle generators
  - (optionally) sphere / SO(3) etc. as needed
- **Generic charts** learn `G_i` (and `k_i` via a width prior). The orbit handles topology the library doesn't enumerate.
- Steering = flowing: move from value `a` to `b` by applying `exp((b-a) G_i)`.

### 2.3 Decoder (must be ≥ quadratic)
Curvature cannot be produced by a linear map. Use a bilinear / low-rank-quadratic immersion:
```
g_i(z) = b_i + V_i z + ( z^T Q_i^{(1)} z, …, z^T Q_i^{(d)} z ),   Q_i low-rank
```
This is the minimal family that detects curved concepts (cf. bilinear AEs). Keep `V_i` and the `Q_i` low-rank for parameter efficiency.

### 2.4 Metric and geodesics (defines "steering = geodesic")
Each chart carries the pullback (first fundamental form) of its immersion:
```
𝔤_i(z) = J_{g_i}(z)^T J_{g_i}(z),    J = Jacobian of g_i
```
Geodesic distance on the **glued** global object = shortest path in this metric that may cross between charts through their overlaps. Steering = follow the geodesic. The isometry loss term (below) is the first-order surrogate that pushes coordinates toward arc-length so a Euclidean step ≈ a geodesic step.

### 2.5 Gluing: nerve, transition maps, cohomology
- **Nerve** `N`: charts are vertices; an edge per populated pairwise overlap `U_ij`; a 2-simplex per triple overlap; etc.
- **Transition maps** on overlaps: `ψ_ij : z_i ↦ z_j`.
- The charts assemble into **one consistent space iff the Čech cocycle conditions hold**:
  ```
  ψ_ii = id,    ψ_ij = ψ_ji^{-1},    ψ_ik = ψ_jk ∘ ψ_ij  (on every triple)
  ```
- Failure = a Čech 1-cocycle that is not a coboundary, i.e. a class in `H^1(N; 𝒮)` — **the obstruction**.
- Canonical test: line bundle over the circle. Trivial transitions → cylinder; one sign-flip → Möbius band; distinguished exactly by `H^1(S^1; Z/2)`. "Detect a Möbius twist" = "show this 1-cocycle is nontrivial."
- The nerve's combinatorics carry global topology: a cycle of charts → circle; a wrapping grid → torus. Its **edges are the model's relational/compositional structure** (overlapping charts = co-varying concepts).

### 2.6 Identifiability and gauge fixing
The decomposition is invariant under: (a) reparametrizing each coordinate `z_i ↦ φ(z_i)` (with `g_i ↦ g_i∘φ^{-1}`); (b) permuting charts; (c) rotations inside any degenerate shared subspace. Quotient these or the optimizer wanders:
- (a) → fix **unit-speed** coordinates (isometry term) + fix each chart **origin** to its activation centroid + fix **orientation**.
- (b) → match on permutation at evaluation.
- (c) → sparsity + factoriality term.
**Recovery conjecture to test (parallels Bhalla's idealized result):** if active charts per token are sparse, chart ambient subspaces are mutually incoherent, and transport pairs exercise each chart's flow, the loss minimizer recovers the true charts and generators up to gauge.

---

## 3. Architecture: the Sparse Atlas Autoencoder

**Encoder / router** `E(x)`:
- produces gates `gate_i(x) ∈ [0,1]` over a bank of charts (sparse: TopK or BatchTopK over charts, not over scalar atoms);
- for each active chart, predicts its intrinsic coordinate `z_i(x) ∈ R^{k_i}` (project `x` onto the chart's subspace, then a small MLP to the coordinate).

**Chart bank:**
- a **typed library** (line, circle, torus, optionally sphere) with fixed generators `G_i`, learnable subspace `V_i`, origin `b_i`;
- a pool of **generic charts** with learned `G_i`, learned `k_i` (width prior / nested coordinate à la Matryoshka), learned bilinear `g_i`.

**Decoder** `D`: `x̂ = Σ_{i ∈ S} g_i(z_i)` with the bilinear immersion of §2.3.

**Inferred-action module** (for the unsupervised variant): given a transport pair `(x, x')`, predict the relative action `â` and which chart `c` it drives (a small head on the pair), so the loss never needs ground-truth action magnitude.

Suggested config to start: residual-stream activations of a small open LLM at one mid layer; ambient `d` per that model; chart bank size comparable to a baseline SAE width; `k_i ∈ {1,2,3}`.

---

## 4. Training objective (the transport loss)

```
L = L_recon + λ_s · sparsity(gates) + λ_t · L_transport

L_transport(x, x', a, c) =
      α · Σ_i | gate_i(x) − gate_i(x') |               # (1) binding
    + γ · ‖ z_c(x') − exp(a·G_c) · z_c(x) ‖²           # (2) equivariance (flow)
    + β · Σ_{j ≠ c} ‖ z_j(x') − z_j(x) ‖²              # (3) factoriality
    + δ · ( ‖ z_c(x') − z_c(x) ‖ − η·|a| )²            # (4) isometry
```

- **(1) Binding** — the term the SAE objective lacks. Punishes representing a small concept change by *switching atoms* (the shattering that causes dilution); fuses a cluster of atoms into one object.
- **(2) Equivariance** — `Φ_a = exp(a·G_c)` is the chart's flow (typed → fixed `G`; generic → learned `G`, a JEPA-style latent predictor). Makes steering = flowing.
- **(3) Factoriality** — concepts you didn't touch must not move. The disentanglement pressure; untangles superposition; dynamic version of the invariant("which manifold")-vs-equivariant("where on it") split.
- **(4) Isometry** — latent distance tracks concept distance (semantic neighborhoods; the Karkada "distance encodes uncertainty" property). **Load-bearing against collapse**: equivariance alone admits the trivial constant solution; the scale term rules it out.

**Where transport pairs come from** (any of):
- templated **concept sweeps** (vary one value in a fixed template → a swept trajectory);
- **temporal adjacency** (consecutive tokens/contexts as small-`a` pairs — pure "slowness" variant, no labeled `a`);
- **minimal counterfactual** prompt pairs (change one concept value, hold the rest).

**Variants:**
- *Supervised-action*: `a` known from the sweep → use the loss as written.
- *Inferred-action*: predict `â` jointly (autoregressive / seq-JEPA style).
- *Slowness-only*: drop `a`; require a small, single-chart displacement (set `δ`'s target to a small constant; rely on (1)+(3)).

**Optimization notes:** anneal `λ_t` up after reconstruction stabilizes; warm-start typed charts before opening generic charts; gauge-fix (unit-speed `η`, centroid origin) from the start; watch for routing instability under superposition (curriculum: few charts → many).

---

## 5. Data

### 5.1 Synthetic manifold zoo (ground truth known — primary validation)
Generate immersions into `R^d` (with random rotation + noise) for: line/segment, circle, helix, paraboloid, sphere, torus `T^2`, **Möbius band** (the topology test), Swiss roll. Then form **additive superpositions** (random sparse sums of several charts) to test disentanglement under superposition. Ground truth: intrinsic coordinate, generator, topology, and the correct nerve.

### 5.2 Real LLM activations
- Model + layer: a small open model with available baseline SAEs for comparison (e.g. Gemma-2 + Gemma Scope; verify availability). Extract residual-stream activations at one or two mid layers.
- Concepts with known continuous structure to probe first: day-of-week, month, time-of-day, color, number magnitude, geographic lat/long, sentiment intensity.
- Transport pairs: templated sweeps over each concept, temporal adjacency in natural text, and counterfactual minimal pairs.

---

## 6. Baselines (run identically, same width/data)
ReLU SAE; TopK SAE; BatchTopK SAE; Matryoshka SAE; **SASA** (subspace-aware); **bilinear AE**. Expectation: all linear/atomic baselines show dilution and brittle steering on curved concepts; SASA recovers the *subspace* but not the intrinsic coordinate/flow; bilinear AE captures curvature but lacks the binding/disentanglement dynamics.

---

## 7. Metrics

**Geometry recovery**
- restricted / manifold `R²` (variance of the concept manifold captured by the active group);
- intrinsic-dimension estimate of the recovered group vs ground truth;
- **topology match**: does the recovered nerve's homology match ground truth (cycle→circle, etc.)?;
- Chamfer / Hausdorff distance from decoded chart to the true manifold (synthetic).

**Fragmentation / dilution**
- atoms-per-concept and effective rank of the active group (target: ≈ intrinsic dim, i.e. one bound object);
- co-activation community structure (should be one community per concept, not many).

**Steering**
- **on-manifold-ness**: distance of the post-intervention activation from the recovered manifold (lower = stays on);
- **behavioral smoothness** along geodesic interpolation (monotone/smooth change in the target behavior);
- controllability vs an off-manifold direction baseline (AxBench-style steering eval).

**Interpretability**
- can auto-interp label the *object* + its coordinate axes (e.g. "day-of-week cycle, position = which day") vs labeling fragments? Judge by LLM/human rater coherence; compare to single-atom labels.

**Stability / universality**
- cross-seed: are two runs **isometric atlases of the same object**? (Procrustes / CKA between recovered global objects).
- cross-model (Phase 4): can atlases from two models be translated vec2vec-style (evidence for one shared structure, per PRH)?

**Topology obstruction**
- on synthetic Möbius vs cylinder: does the computed `H^1` correctly flag the twist? On real concepts: report any nonzero obstruction classes and where they sit on the nerve.

---

## 8. Ablations
- **Binding term off** → does dilution return? (key causal check that (1) fixes the core failure).
- **Typed vs learned `G`** (recovery quality and stability).
- **Bilinear vs linear decoder** (curvature capture).
- **Isometry term off** → collapse / loss of metric meaning?
- **Factoriality off** → superposition disentanglement degrades?
- **Supervised vs inferred-action vs slowness-only**.
- Sparsity level / chart-bank size sweep.

---

## 9. Phased plan (milestones + success criteria)

- **Phase 0 — Synthetic single chart.** Implement encoder/decoder/flow/loss + gauge fixing. *Success:* recover circle/helix/Möbius geometry; effective rank ≈ intrinsic dim (≈ zero dilution); `H^1` correctly distinguishes Möbius from cylinder.
- **Phase 1 — Synthetic superposition.** Random sparse sums of multiple charts. *Success:* factoriality recovers each chart independently; binding prevents fragmentation under superposition; nerve recovered correctly.
- **Phase 2 — Single real concept (LLM).** e.g. day-of-week from residual activations. *Success:* recover the circle; beat all baselines on dilution and on the two steering metrics.
- **Phase 3 — Multi-concept real + global object.** Build the nerve across several concepts; assemble the partial global stratified object; verify overlap edges correspond to genuine concept interactions; report cohomology obstructions.
- **Phase 4 — Scale + universality.** Larger model / more concepts; test PRH-style cross-model translatability of the recovered atlases (one shared structure?).

---

## 10. Risks and failure criteria (with detection + mitigation)
- **Collapse to trivial code** — detect: reconstruction good but coordinates degenerate / isometry term spikes. Mitigate: isometry/non-degeneracy term, unit-speed gauge.
- **Non-Abelian / graph-structured concepts** (no smooth flow; in-context graph or hierarchical reps) — detect: equivariance term won't go down with any single `G`. Mitigate: fall back to **discrete moves on the nerve** (graph transitions) instead of a continuous flow — links back to §2.5; flag these as a distinct regime.
- **Data bottleneck** — transport pairs (not iid activations) are the real cost. Mitigate: start with templated sweeps where pairs are free; use slowness-only on natural text.
- **Routing instability under superposition** — detect: gate assignments thrash across steps. Mitigate: curriculum (few→many charts), warm-start typed charts, gate temperature annealing.
- **Gauge non-identifiability** — detect: cross-seed atlases not isometric. Mitigate: tighten gauge constraints; align to data-statistical symmetry (Karkada).
- **Cohomology at scale** — computing `H^1` on a large nerve is expensive. Mitigate: restrict to candidate twisted overlaps flagged by transition-map inconsistency; sparsify the nerve.

---

## 11. Suggested repo structure & deliverables
```
/data        synthetic zoo generators; LLM activation extraction; transport-pair miners
/model       sparse atlas autoencoder (encoder/router, chart bank, bilinear decoder, action head)
/loss        recon, sparsity, binding, equivariance(flow), factoriality, isometry; variants
/glue        nerve construction, transition-map estimation, cocycle check, H^1 obstruction
/metric      pullback metric, geodesic solver, on-manifold + smoothness steering evals
/eval        geometry recovery, dilution, interp, stability, topology metrics; baseline runners
/baselines   ReLU/TopK/BatchTopK/Matryoshka/SASA/bilinear-AE wrappers
/experiments phase0..phase4 configs + ablation grid
```
Deliverables: per-phase report (metrics vs baselines + ablations), the recovered global object visualizations (per-concept manifold + nerve), and the cohomology obstruction table.

---

### Core idea in one breath (for the implementer)
A feature is a **flow**, not a direction. Learn an **atlas** of charts whose atoms are `(which manifold, where on it)` with a bilinear immersion; train with a **transport loss** whose **binding + equivariance + factoriality + isometry** terms kill dilution, make steering a geodesic, and disentangle superposition; then **glue** the charts over their **nerve** into one **stratified global object**, reading topology off the nerve and using **sheaf cohomology** to catch twists. SAEs are the degenerate (1-D, linear, constant-flow) special case this subsumes.
