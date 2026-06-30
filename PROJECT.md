# SAAE — Project Status & Direction

> Manifold-native featurization via flows. Original brief: `manifold_native_featurization_brief.md`.
> Phase 0 design + full citation provenance: `PHASE0_PLAN.md` (§9 provenance map, §10 references).
> This file is the compact, current source of truth.

## Status (2026-06-28)
**Phase 0 COMPLETE; M1; M2 (geometric + co-activation); H² engine; PHASE 2 — days-of-week circle RECOVERED in Llama-2-7b; PHASE 3 — month circle recovered UNSUPERVISED + its flow shown CAUSAL by steering (the precision wall: geometry can't certify cyclicity, causality can); PHASE 6 — functional-geometry certifier bake-off on Llama-2-7b: **`cyclic_closure` (‖Rⁿ−I‖, free) wins** — isolates the months cycle (p≈0.02) where §1 output-winding and even causal steering can't (it's the only test separating a CYCLE from an ordered LINE — numbers counts but doesn't wrap); 149 tests green.** **Pivoted** from the
fully-unsupervised Phase 1 to a **reframed scope**: build on Modell's Manifold Probe for manifold
*recovery*; SAAE contributes the **flows + the glued union-of-manifolds + topology** on top.
Milestone 1 reads the **joint topology of two glued concept-manifolds** end-to-end (see below).

---

## Phase 0 — built & proved (synthetic vertical slice)
| # | milestone | key result |
|---|---|---|
| 0a | synthetic zoo + flows + topology primitive | equivariance identity ~1e-15; Möbius/cylinder holonomy ∓1 |
| 0b | Sparse Atlas AE recovers the circle; dilution contrast | recon 1e-4, eff-rank **2.0**, flow learned; atlas **2 atoms** vs TopK-SAE **8** (greedy elbow 2 vs 4) |
| 0c | generic chart, **learned free generator** + bilinear curvature | circle eig **±i**; helix eig {±i,0}+drift=screw; paraboloid recon 0.039 with ‖Q‖ **6.0** (vs circle 0.02); cross-seed Procrustes res 0.0 |
| 0d | cellular-sheaf **cohomology engine** | cylinder (H⁰,H¹)=(1,1), λ_min≈0, holonomy +1; Möbius (0,0), λ_min 0.27, holonomy −1 |
| 0e | end-to-end Möbius via a **minimal genuine atlas** (K=3 charts) | learned-transition parity (Procrustes det); cylinder H¹=1, Möbius H¹=0 |

**Package:** `src/saae/{config,data,model,loss,metric,baselines,glue}` ; drivers in `experiments/phase0/`
and `experiments/phase1/`.
**Run:** `PYTHONPATH=src .venv/bin/python experiments/<phase>/<driver>.py` · **Tests:** `.venv/bin/python -m pytest -q`.

### Key design decisions that made Phase 0 work (each was a real bug fixed)
Tied **orthogonal-projection** encoder for typed charts (`z=Vᵀ(x−b)`); **straight-through binary** gating;
**frozen-centroid** origin gauge; learnable **flow_scale** (orientation gauge); learned **free generator**
G (small init, ‖sym(G)‖² penalty); **‖Q‖²** penalty keeps linear charts linear; router now routes by
each chart's **activation ‖z_i‖** (not a free gate head). Full detail in memory + `PHASE0_PLAN.md`.

## Two research findings (durable)
1. **Sub-action collapse:** when a manifold's flow is a *sub-action* (paraboloid rotation, Möbius base),
   the equivariance term collapses the coordinate onto the invariant direction. → needs the
   **invariant/equivariant split**. (Workaround in 0c: validate curvature with the flow off.)
2. **Non-orientability lives in the gluing:** a single k=2 chart *cannot* hold the Möbius twist — it folds
   (the band doesn't embed in R²) and loses it even in ambient reconstruction at low recon error. The twist
   is carried by transition maps between charts. → vindicates the nerve.

## The Phase 1 pivot (why we reframed)
The first true multi-chart atlas (`experiments/phase1/superposition.py`) showed **unsupervised
disentanglement of superposition does not self-organize**: charts collapse into duplicates (free gate) or
over-orthogonalize *off* the concept subspaces (distinctness penalty); routing fails (a chart's activation
can't separate concepts under cross-talk at d=64). This is the known-hard SAE/disentanglement crux — the
one **Modell's probe sidesteps with supervision**. Decision: **don't reinvent it** (option B).

---

## Reframed architecture — "Glued Atlas over recovered manifolds"
1. **Input (Modell, `papers/2605.18537`):** recover each concept's manifold via the Manifold Probe
   (supervised, superposition-robust). Disentanglement solved upstream.
2. **Flows (reuse 0c):** identify each recovered manifold's generator → steering = flowing.
3. **Nerve (new core):** vertices = recovered manifolds; edges = interactions (co-variation / shared
   subspace / geometric overlap) = compositional structure.
4. **Sheaf cohomology (reuse 0d/0e):** joint topology of the union — independent → product (two circles →
   **torus**, H¹ rank 2); correlated → winding (rank 1); twisted → Möbius-like obstruction.
5. **Output:** stratified glued object + concept-interaction graph + joint topology + steering flows.

**Milestone 1 — DONE** (`experiments/phase1/joint_topology.py`, gate PASS): two recovered circles in
superposition, concept A as the base loop covered by the K=24 cycle nerve, concept B transported
around it. Each monodromy type read by the invariant that is well-posed for it, all from the data:
| regime | data | fiber | invariant | joint object |
|---|---|---|---|---|
| independent | θ_B ⟂ θ_A | circle | global frame ⇒ orientable | **Torus T²**, b₁=2, (H⁰,H¹)=(1,1) |
| winding(n) | θ_B = n·θ_A | point | SO(2) holonomy → winding **n** | **(1,n) curve**, b₁=1 |
| flat-torus | circle×circle | circle | plane-frame holonomy **+1** | **Torus T²**, b₁=2, (1,1) |
| **klein** | circle×circle | **circle** | plane-frame holonomy **−1** | **Klein bottle**, w₁≠0, (0,0) |
| cylinder | circle×segment | line | O(2) holonomy **+1** | product, w₁=0, (1,1) |
| mobius | circle×segment | line | O(2) holonomy **−1** | twisted Möbius, w₁≠0, (0,0) |
New, test-first: `saae.glue.bundle` (`factor_coords`, `circular_mean_resultant`/`fiber_dimension`,
`o2_transition` = SO(2)-generalised `procrustes_orientation`, `loop_holonomy` = winding number,
`base_arcs`, `fit_plane_frame`, `plane_frame_holonomy`) + `saae.data.{make_coupled_circles,
make_glued_circles}`. **Honest split:** winding (SO(2)) measured on circle fibers; reflection/w₁
(O(2)∖SO(2)) via `frame_holonomy` (segment fiber) **or** `plane_frame_holonomy` (circle fiber) —
orientation of a *free* fiber is not Procrustes-measurable (no point-correspondence), it's given by the
global recovered frame. Cylinder/Möbius (and flat-torus/Klein) share Betti numbers (retract to S¹) → the
discriminator is w₁, which is *why* twisted-coefficient sheaf cohomology (not a bare Betti count) is right.
**Circle-fiber Klein DONE** (closes the fiber-type asymmetry): genuine S¹-bundle over S¹,
`γ(φ,ψ)=(cos ψ, sin ψ cos(φ/2), sin ψ sin(φ/2), ρcos φ, ρsin φ)`, fiber = unit circle whose plane rotates
with φ/2 ⇒ `γ(φ+2π,ψ)=γ(φ,−ψ)`; `plane_frame_holonomy = sign(∏ det(Fᵢᵀ Fᵢ₊₁))` is gauge-invariant (per-arc
O(2) enters squared) = w₁. The twist is now read on a round circle fiber, not only a segment.

**Milestone 2 (GEOMETRIC, canonical) — DONE** (`experiments/phase1/joint_manifold.py`, gate PASS):
the thesis-pure ≥3 layer — the concepts are **one joint manifold** over a T² base (A,B) + fiber C,
densely sampled, **no atoms**. M1 lifted to a higher-dimensional base: the "compositional cycle" is a
genuine generator loop of the base, read by `base_loop_holonomy` (fix the other base angle in a band,
cover the loop, transport the fiber — M1's machinery per loop). The per-loop invariants form a lattice a
single base loop can't carry:
| object | C fiber-dim | loop A | loop B | joint manifold |
|---|---|---|---|---|
| independent | 1 | +1 (1,1) | +1 (1,1) | **T³**, b₁=3 |
| winding C=A+B | 0 | wind 1 | wind 1 | **sub-T²**, compositional (1,1), b₁=2 |
| twist ∥A | 1 | **−1 (0,0)** | +1 (1,1) | **MIXED-orientability** (Klein ∥A, cylinder ∥B) |
| twist ∥A,B | 1 | −1 (0,0) | −1 (0,0) | non-orientable around both loops |
Headline = `twist ∥A`: a 3-manifold non-orientable around one base loop and orientable around the other —
no analog in M1. New, test-first: `saae.data.make_joint_manifold` (the data-generator swap),
`saae.glue.base_loop_holonomy`. **Boundary (flagged, not built):** the genuinely-3-D invariants that
distinguish a T²-base from two S¹-bases — the **Euler/Chern class** and **non-commuting holonomy**
(nilmanifolds) — live in H² and need **2-cells**; the current 1-complex engine reads the flat/abelian
part (orientation-(Z/2)² + winding-(Z)² lattice), which is the bulk. (Why not grid the T²: the 1-skeleton
of a triangulated T² has a huge spurious b₁ — every face is an unfilled hole — so we read per-generator
loops, not a grid.)

**Milestone 2 (co-activation, ALTERNATIVE/behavioral) — DONE** (`experiments/phase1/concept_nerve.py`,
gate PASS): the **concept nerve** — compositional topology of ≥3 glued concepts. Vertex per concept
(R² stalk), edge per **co-firing** pair
(measured O(2) transport); the cellular sheaf's (H⁰,H¹) classifies the structure. Edge criterion =
**co-activation** (chosen via AskUserQuestion after deliberation: it's M1's winding lifted to concept-cycles,
the biggest gap vs linear SAEs, and measurable on real recovered manifolds; geometric/flow deferred).
**Key insight (resolves a real subtlety):** naive soft co-activation has *no frozen holonomy* (every
realized sample is internally consistent → offsets gauge away). **Sparsity freezes it** — each sample
co-fires only one pair, so the pairwise couplings are never globally pinned and their cyclic composition
carries a genuine obstruction `[g] ∈ H¹(graph; O(2))`. Signatures (the ≥3-concept lift of cylinder/Möbius):
| structure | holonomy | (H⁰,H¹) |
|---|---|---|
| tree | — | (2,0) |
| consistent cycle | I | (2,2) |
| frustrated (rotation) | R(δ≠0) | (0,0) — SO(2) defect |
| frustrated (reflection) | reflection | (1,1) — **non-orientable, Möbius on the concept graph** |
| two consistent loops (4 concepts) | I | (2,4) — **H¹ rank 2**, counts multiple cycles |
New, test-first: `connection_sheaf` (R²-stalk O(2)-connection sheaf; `cohomology(rtol=…)` for measured
maps), `saae.glue.coactivation_nerve` (edges + transports from data), `saae.data.make_coactivation_data`.
All four signatures recovered from sampled embedded data; gauge cancels in the cyclic product.

**H² ENGINE — DONE** (`experiments/phase1/joint_homology.py`, gate PASS): integer cellular homology
(`saae.glue.homology`) — `ChainComplex` (∂₁,∂₂,∂₃,…), `smith_normal_form` (the kernel: invariant factors
→ Betti + **torsion**), `tensor` (product manifolds from factor complexes), minimal CW builders
(`circle/torus/sphere/klein_bottle/rp2`). First invariants past H¹: **b₂, b₃** and **integer torsion**,
where orientability lives. Validated: T²(1,2,1), S²(1,0,1), Klein (1,1,0)+Z/2, RP²(1,0,0)+Z/2; M2-geo
3-manifolds assembled by `tensor`: **T³** (1,3,3,1) orientable; **Klein×S¹** (twist∥A) (1,2,1,0) with Z/2
in H₁,H₂ → **non-orientable** (b₃=0). Orientability = sharp homological signature (Z fundamental class
⇔ b_top=1), the M2-geo per-loop twist promoted to integer torsion of the whole manifold.
**Why integer homology, not local curvature (the obstruction that reshaped this):** the Euler/Chern number
of a *free circle fiber* is **gauge-invisible** in the point cloud — SO(2) rotates the symmetric fiber onto
itself, so the naive nilmanifold embedding W(a,b)=R(2πab) collapses to T³. The invariant lives only in the
total space's homology (T³ b₁=3 vs nilmanifold b₁=2 ⊕ torsion Z/e). Same SO(2)-gauge wall as M1's free-fiber
orientation. So we read homology, not curvature.

## Phase 2 — real LLM (Llama-2-7b)
**Target:** recover the **days-of-week circle** in Llama-2-7b and validate the flow + topology machinery on
it (Engels et al. ground truth: weekday tokens form a circle in the residual stream). Decisions (AskUserQuestion):
days-of-week first; **Modell's full probe** for recovery; **Kaggle GPU** for extraction.
**Blocker surfaced:** Ollama can't extract hidden states (pooled final-layer only, quantized) → need HF FP16
weights (`NousResearch/Llama-2-7b-hf` ungated mirror) + `transformers` `output_hidden_states`.
**Modell setup (from `papers/2605.18537`):** layer-16 residual stream, last-token; closed form (Prop. 4) =
``d`` smallest generalized eigvecs of ``Mβ=νΣβ``, ``M=HᵀH−(XᵀH)ᵀ(XᵀX+λ_wI)⁻¹(XᵀH)+λ_fS``, ``Σ=HᵀH/n``;
``ûₖ=XᵀHβₖ/n``, ``ŵₖ=(XᵀX+λ_wI)⁻¹XᵀHβₖ``. Σ-orthonormal features = the superposition deflation. Basis-agnostic
(he uses cubic B-splines/280 knots); cyclic concepts → periodic Fourier basis.
**Build order:** (1) **probe + basis — DONE** (`saae.probe.manifold_probe`, validated on synthetic
circle-in-superposition). (2) **Kaggle extraction — DONE** (`experiments/phase2/kaggle/run.py`; P100, ~3 min;
NousResearch/Llama-2-7b-hf fp16; 70 templates × 7 days = 490 last-token activations × 33 layers →
`experiments/phase2/output/activations.npy`). (3) **recovery + SAAE — DONE** (`experiments/phase2/recover_weekday.py`).

**RESULT — the days-of-week circle is real in Llama-2-7b (gate PASS):**
- Probe linear-decodability R² **saturates ~0.99 at every layer** (7 tokens are trivially separable) → a weak
  signal; we select on **unsupervised** circle quality (PCA of the 7 day-means, no cyclic labels) instead.
- **Circle is NOT in the embeddings** — layers 0–3 are not calendar-ordered (planarity 0); it **emerges at
  layer ~4** and persists to 32, peaking at **layer 13** (planarity **0.72** vs 0.33 for generic 7 points).
- Layer 13 unsupervised: 7 day-means in a 2-plane, **calendar order** (Sat→Sun reflection), consistent across
  ~25 layers (random order passes ~0.3% → not a fluke).
- **Flow:** next-day map = a **rotation of +55.8° ≈ 360/7** (ideal 51.4°) — SAAE's one-parameter group action,
  recovered on real activations. Topology b₁=1.
- **Honest caveats:** irregular circle (radius CV 0.39, spacing CV 0.59 — midweek days bunch); recovery uses
  day-final templates + last-token (so high R² is partly trivial — the unsupervised geometry is the real
  evidence). Figure: `experiments/phase2/output/weekday_circle.png`.
**This validates the whole SAAE premise on a real LLM:** Modell-probe recovery → genuine circle (topology) →
flow (2π/7 rotation). **Next:** glue two real concepts (days × months/hours) → joint topology (M1/M2 on real
data); the irregular spacing is itself a finding worth probing.

**Deferred frontier:** nilmanifold/Euler-number (faithful Heisenberg embedding + total-space homology; gated by
the gauge wall).

## Phase 3 — unsupervised discovery + causal validation (Llama-2-7b)
**Goal:** glue two real concepts → joint topology (M1 on real data). User **reframed** ("find them naturally,
unsupervised — the bitter lesson; brainstorm"): don't hand-pick concepts/grids, let manifolds fall out of a
broad word cloud and name them only at the end. Chose the **token-cloud ring-finder** (broad-filtered
single-token words) over the SAE / flow-first routes.
**Extraction** (`experiments/phase3/kaggle/run.py`): 6001 single-token frequency-ranked words (wordfreq,
lower+capitalized) × 5 neutral frames, **frame-averaged** residual at the word token × 33 layers →
`word_acts.npy` (6001, 33, 4096). New package **`saae.discover`**:
- **ring.py** — `ring_score` (label-free certifier: planar + **encircles its least-squares circle-center**
  (b₁; about the *center*, not the mass centroid, else an arc self-encircles) + round/hollow); `cosine_components`
  (adaptive swept-percentile cosine-floor connected components — the fix for **percolation**: a diffuse cloud's
  heavy coincidental cosine tail makes plain kNN chain everything into one blob).
- **cycle.py** — `flow_consistency` + `order_stability` + `cycle_score` (flow = one rotation by ≈2π/n walks the
  points; stability = same cyclic order across layers via `cyclic_agreement`, up to rotation+reflection).
- **steer.py** — `rotate_in_plane` (causal intervention: advance a residual's in-plane angle by k steps, leave
  the orthogonal complement untouched) + `flow_generator`.

**The arc — three results:**
1. **Month circle recovered UNSUPERVISED** (`find_rings`/`find_cycles`, fig `month_circle.png`). The 12 months
   emerged from the cloud as a tight cluster (mutual nearest-neighbours, cosine 0.87), in **perfect calendar
   order** around their top-2 plane at layers 4–8 (degrades by L20+); next-month **flow +30.7° ≈ ideal 30°
   (2π/12)**. Found without ever naming "months."
2. **The precision wall (reported, not pushed past).** Geometric `ring_score` certified **245** "rings," almost
   all semantic *blobs* (kinship, colours, metals, body-parts, even rhymes) — with 7–12 points a tight cluster
   is as planar/round/hollow as a circle. **Planarity is nearly backwards:** the real month circle is planarity
   ~0.40 (rejected by a 0.5 gate) while blobs sit at 0.6–0.8. Flow + order-stability + encircling cut 245→**65**
   and *certify* months, but months is **not geometrically privileged** — ~17 clusters tie at stability 1.0.
   **Circular, stably-ordered, flowing geometry is pervasive in LLM word-reps; geometry alone cannot certify
   cyclicity.** (Also: only 4/7 weekday words are single Llama tokens — the single-token filter physically
   excluded the day cycle.)
3. **Causality is the discriminator** (`causal/run.py` + `analyze.py`, fig `causal_steering.png`). What makes
   months a cycle and metals a blob is **function**: the model does modular month arithmetic, not metal
   arithmetic. Recover the month plane V (2×4096) + per-step generator R (2π/12 along calendar order) at the
   month-token position; hook a layer, rotate that residual by k steps, read the predicted month. Best layer
   L11, baseline copy acc 1.00, controls = random plane + metals plane:

   | condition | cells changed | mean forward shift vs k=0…8 |
   |---|---|---|
   | **months** | **32%** | `0,0,0,0.9,2.8,3.7,4.2,5.1,5.2` — monotone (dose–response) |
   | random | 0% | flat 0 |
   | metals | 0% | flat 0 |

   **Specific** (controls move months 0% of the time), **directional** (rotate further along the flow → predict
   further forward), **partial / honestly bounded** (only overcomes the dominant token-**copy** path for k≥3,
   gain ~0.65×k, fades at extreme k — the copy readout *resists* the circle, so this is a lower bound). The
   recovered month circle is the **causal, specific substrate** of the model's month behaviour; what geometry
   couldn't certify, causality does. **SAAE's flows-are-causal thesis validated on a real LLM, with controls.**

**Phase-3 takeaway:** unsupervised geometry *finds* real cyclic features (months) but *cannot certify* them —
circles are everywhere; **causal flow-steering is the certifier.** New, test-first: `saae.discover.{ring,cycle,
steer}`. Lineage: discovery follows Engels et al. 2024 (cluster→read geometry; here mutual-floor groups, no SAE);
causal patching of a circular feature follows the same paper; flow/generator reuse `glue.o2_transition`.
**Deferred from Phase 3:** the **arithmetic-readout** causal test (sharper; gated by 7B arithmetic reliability);
days via multi-token re-extraction; the original **joint topology (M1 on real data)** — glue the
causally-confirmed month cycle with a second concept (product torus / shared axis / nontrivial bundle).

## Phase 6 — functional geometry (§1 of the novel-directions brainstorm)
**Reframe (vault: `Concepts/Functional Geometry of LLM Computation`):** every method so far reads the
geometry of the *raw activation point cloud*; the precision wall proves that's not enough (circles are
everywhere). §1 reads the geometry the **computation** induces — the **pullback-Fisher metric**
`g = Jᵀ(diag p − ppᵀ)J` (FishBack 2605.17231, used there for *steering*; here as a **certifier**, the open
move). A ring is *functional* iff walking it makes the model's **output distribution wind once** (cycle,
not merely move) and stepping along it is **Fisher-active**.
**Why winding, not flatness:** both months and metals move the next-token output (gold≠silver); only months
moves it *cyclically*. So the load-bearing statistic is the **winding of the output trajectory** (Hellinger/
Fisher-Rao embedding of the per-ring-point output dists), with tangent Fisher energy as the inert-ring guard.
**Built, test-first** (`saae.functional`): `metric.py` (`fisher_quadratic` = Var_{∼p}(Jv), `fisher_metric`,
`hellinger_embed`), `certify.py` (`functional_winding`, `tangent_fisher_energy`, `certify_ring`,
`winding_of_distributions`). `tests/test_functional_certify.py` is the precision wall in miniature: THREE
rings with **identical residual geometry**, separated only by readout — REAL (φ=θ, winds), NON-CYCLIC
(φ=sin θ, active but doesn't wind = metals), INERT (κ≈0, Fisher-flat); certifier passes REAL, rejects both.
Also pins the metric identities (Fisher length = variance under p; quadratic-form/jvp agreement; PSD;
shift-invariance). **Real-data wall confirmed** locally on `word_acts.npy` L8: months vs metals planarity
**0.431 vs 0.442** (geometric twins) — geometry can't separate; the functional metric is what must.
**Driver:** `experiments/phase6/kaggle/run.py` (Llama-2-7b; recover months/metals/random rings; `logits_fn`
= activation-patch a query residual into a carrier prompt → real tail; vendored certifier) + `certify.py`
(table + gate + figure). **RAN ON GPU** (`foudrayelias/saae-phase6-certify`, P100 ~240s) — **honest PARTIAL:**
output-winding separates months (wind 1.0) from **metals (wind 0.0** at L5/L8 — a tight semantic cluster
whose outputs don't spread, so they can't loop), reproducing the Phase-3 kill of the hardest blob from ONE
geometric criterion — **but random nouns also wind (1.0)**. Offline diagnosis on saved `rings.npz`: refined
output stats (step-uniformity, monotonicity, output flow-consistency, closure) do NOT rescue it — months is
privileged on none (it's *less* output-flow-consistent than metals). **Deeper finding: the precision wall
extends to the OUTPUT side** — cyclicity is certified by *no* static geometry (residual or output); it lives
in the **transition dynamics** (the +k modular flow Dec→Jan). So the pullback-Fisher metric is a useful
**prefilter** (cheaply kills tight-cluster blobs) but the certifier must probe the flow — vindicating that
Phase-3 causal steering was necessary, and pointing to **§2 flow-isometry** (does a recovered rotation R
preserve g?) as the dynamical-geometric certifier to build next. **Reproduce:** `kaggle kernels push -p
experiments/phase6/kaggle` → `kaggle kernels output foudrayelias/saae-phase6-certify -p
experiments/phase6/output` → `PYTHONPATH=src .venv/bin/python experiments/phase6/certify.py`.
**Next §-directions (vault page, ranked):** §2 non-abelian commutators / Berry phase (unblocks the deferred
nilmanifold frontier past the gauge wall — measure `[A,B]` causally); §3 mechanistic sheaf over the
attention graph (H¹ = binding inconsistency); §4 topological surgery; §5 Ollivier–Ricci bridge-finder.

### Phase 6b — the WINNER: `cyclic_closure` (full report: `experiments/phase6/REPORT.md`)
After §1's partial result I ran a **three-method bake-off** for *certifying cyclicity* (isolating the true
cycle). Winner = **`saae.functional.cyclic_closure`** — fit the recovered ring's successor-rotation R and
score **‖Rⁿ − I‖** (the ℤ/n group law `Rⁿ=I`); free, no model. It is the **only** method that isolates
**months (p≈0.02 vs matched-n nulls, robust L2–16/L7–13/L8–12)** from tight clusters, blobs, **and an ordered
line**. Headline: **numbers is *more planar* than months (0.51 vs 0.40) and recovers perfect counting order
("two…ten one") yet closure=2.76 (p=1.0)** — a line doesn't wrap; closure ⊥ planarity, which is the precision
wall dissolved for the cyclic case. **Causal gold standard** (`experiments/phase6/kaggle_causal`, generalized
Phase-3 steering over 6 concepts): months AND numbers are both genuine causal **flows** (dose-response peak
5.2 / 4.1, copy 1.0 — *the model counts*), metals/colors/directions weak, random flat@chance. So **causal
steering proves a successor action but CANNOT separate cycle from line; closure can, for free** — the
expensive intervention *validates* the cheap static certifier. **Brings to the field:** a principled model-free
cyclicity certifier + the first explicit **flow-vs-cycle** separation in an LLM (modular `months` vs monotone
`numbers`). Built test-first (`tests/test_functional_certify.py`, 149 green: full-circle vs planar-arc vs
blob). Drivers: `experiments/phase6/{bakeoff,causal_analyze}.py`; figs `output/bakeoff_closure.png`,
`output_causal/causal_doseresponse.png`. **Honest limits:** weak concepts (kinship/emotions/directions) sit
at p≈0.13–0.19 (graded, not labeled); needs a recovered ring; compass is *not* cleanly cyclic in Llama (true
negative). **§2 flow-isometry TESTED — informative NEGATIVE** (`saae.functional.flow_isometry_defect`,
`experiments/phase6/kaggle_isometry`): does R preserve the pullback-Fisher metric (output rotationally
symmetric)? Synthetic-validated (sym 0.01 / line 1.0 / irregular-sym 0.1–0.2, robust to spacing), but on
Llama **months is the cleanest cycle (closure 0.03) yet the LEAST metric-symmetric (defect 0.83, max of 6
concepts)**. → **cyclicity is a property of the recovered low-D COORDINATE (circle+flow, where closure reads
it), NOT a symmetry of the full output readout** — pulling the metric back from 32000-dim logits reintroduces
per-month lexical idiosyncrasy the 2-D circle abstracts away. Sharpens why closure wins (right level of
abstraction). The OTHER §2 idea (non-abelian commutators of two flows) and §3–§5 remain open.

## Deferred
- **Invariant/equivariant split** (fixes sub-action collapse + the isometry term; route to a flow-based 0e).
- **Pullback-metric isometry** (uniform-speed `‖Δz‖=η|a|` mis-fires on multi-dim manifolds).
- **Real-LLM phases:** run the actual probe; data-driven nerve (co-activation overlaps); inferred-action head.
- **Fully-unsupervised atlas** (sequential deflation/curriculum) — only if the unsupervised vision is revived.
- **Per-manifold tuning** → a principled, normalized, manifold-agnostic loss recipe (the 9-term loss is fragile).

## Reference corpus (`papers/`, 16 PDFs)
- **Build ON:** Modell, *Probing for Representation Manifolds in Superposition* (`2605.18537`, the input
  layer) and *Origins of Representation Manifolds* (`2505.18235`).
- **Phase 0 grounding:** Dooms & Gauderis `2605.08891` (bilinear decoder); Bhalla et al. `2604.28119`
  (dilution metrics, recovery theorem — `github.com/goodfire-ai/sae-manifold`, MIT, adapted in
  `saae.metric`/`saae.baselines`); Hansen & Gebhart `2012.06333` + Bodnar et al. `2202.04579` (sheaf
  cohomology); Brown et al. `2207.02862` (union-of-manifolds). Full map: `PHASE0_PLAN.md` §9–§10.

## Env / repo notes
uv venv (`.venv`); imports via root `conftest.py` (tests) + `PYTHONPATH=src` (scripts); no git yet
(user's call); **do not** run `uv pip install` in the background — it corrupts the hatchling editable
install (`--force-reinstall` repairs it). Python 3.14, torch 2.12 (MPS, CPU is fine for synthetic).
