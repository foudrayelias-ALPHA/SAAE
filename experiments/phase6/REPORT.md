# Phase 6 — Certifying cyclicity in an LLM: a three-method bake-off

**Lead-scientist report · Llama-2-7b · 2026-06-28**

## TL;DR

The winner is **`cyclic_closure`** — a *free, model-free* statistic that asks whether a recovered ring's
own successor-rotation `R` satisfies `Rⁿ ≈ I` (the defining law of a ℤ/n cyclic group). It is the **only**
method tested that **isolates the one true cyclic feature (months, p≈0.02)** from tight clusters, blobs,
**and a genuinely ordered line (numbers)** — and an expensive causal experiment confirms its verdict.

## The question

Phase 3 established the **precision wall**: circular *geometry* is ubiquitous in LLM word-reps, so planarity/
roundness cannot certify that a feature is actually *cyclic* (245 "rings", only months causal). The task
here: find a statistic that **isolates the true cycle** — separating months not just from blobs but from the
deceptive near-misses (tight clusters, and ordered *lines* that look circular).

## The three methods

| method | what it asks | cost | result |
|---|---|---|---|
| **§1 output-winding** (Fisher-metric) | does the *output distribution* loop as you walk the ring? | GPU (1 fwd/point) | **partial** — kills the tight cluster (metals, winding 0) but **passes random** (winding 1) |
| **causal flow-steering** (Phase-3, generalized) | does steering by `Rᵏ` advance the prediction by k? | GPU (n² fwd) | **gold standard but can't separate cycle from line** — months *and* numbers are both flows |
| **`cyclic_closure`** ‖Rⁿ−I‖ | does the recovered successor-rotation **close** into a ℤ/n? | **free** (no model) | **WINNER — isolates months (p≈0.02)** |

### Bake-off scoreboard (Llama-2-7b, mid-layers)

| concept | true type | §1 winding | causal flow (peak dose) | **cyclic_closure** (p) |
|---|---|---|---|---|
| **months** | **cycle** | 1.0 ✓ | **5.2 ✓** (flow) | **0.13–0.32 ✓ (p≈0.02)** |
| numbers | ordered **line** | — | **4.1 ✓** (counts!) | 2.76 ✗ (p=1.0) |
| metals | tight cluster | 0.0 ✗ | 2.0 ~weak | 1.21 ✗ |
| colors | blob | — | 0–2.1 ~weak | 1.90 ✗ |
| directions | weak/none | — | 1.5 ~weak | 0.81 ~ (p≈0.19) |
| random | spread blob | 1.0 ✗ | flat@chance ✗ | ≈null ✗ |

✓ = certified cyclic, ✗ = rejected. Only **closure** gives ✓ to **months alone**.

## The winner: `cyclic_closure` — exactly how it works

Given a recovered concept ring `X ∈ ℝ^{n×d}` (the n concept-value means in the residual stream):

1. Project to the top-2 plane and **angle-sort** the points (their candidate cyclic order).
2. Fit the single O(2) map `R` that sends each point to its cyclic successor (Procrustes; `discover.cycle.flow_map`).
3. Score `‖Rⁿ − I‖` — the **closure defect**. Low ⇒ the points are a closed rotational orbit (a cycle); high ⇒ they are not.

That is the **defining property of a ℤ/n group action** (`Rⁿ = I`). Crucially it is **orthogonal to
planarity**: an arc or a *line* can be perfectly planar and round yet fail to close, because the n-fold
periodicity **amplifies any step error by n**. This is the precise sense in which it dissolves the wall.

**Headline evidence.** `numbers` is **more planar than months** (0.51 vs 0.40) and recovers **perfect counting
order** ("two three … ten one") — yet its closure is **2.76 (p=1.0)** because a line does not wrap. Months'
closure is **0.13–0.32 (p≈0.02)**, the only concept below the null across every layer range tested (L2–16,
L7–13, L8–12). See `output/bakeoff_closure.png` (closure ⊥ planarity scatter; months alone in the cyclic zone)
and the per-layer curve (months closes cleanly L8–12, degrades late — the mid-network circle).

## Why the causal experiment matters: flow ≠ cycle

Steering each concept by `Rᵏ` and reading the prediction (`output_causal/causal_doseresponse.png`):

- **months** advances cleanly (dose 0→5.2, copy 1.0) — a causal flow **that wraps** (Phase 3: Dec+1→Jan).
- **numbers** *also* advances (dose 0→4.1) — **the model counts** — but it is a **line** (ten+1 ≠ one).
- metals/colors/directions are weak; random is flat at chance (copy 0.50, no dose-response).

So **causal flow-steering proves a *successor action* but cannot separate a cycle from a line** — months and
numbers both pass. **`cyclic_closure` is the piece that separates them**, and it agrees with the causal
evidence (months wraps, numbers doesn't) **at zero model cost**. The expensive intervention *validates* the
free static certifier.

## What it brings the field

1. **A principled, model-free certifier for *cyclicity itself*.** Interpretability has probes/steering for
   "is this feature *used*", and TDA for "is there a loop", but no cheap test for "is this feature a **closed
   cycle** vs a line/arc/blob." Closure is that test, grounded in the ℤ/n group law `Rⁿ=I`.
2. **The flow-vs-cycle distinction, made operational.** `causal-flow ∧ closure` cleanly classifies LLM
   ordered features into **cycles** (months — modular) and **lines** (numbers — counting). This is, as far
   as the 2025–26 literature shows, the first explicit separation of the two in an LLM, and it predicts which
   features support *modular* vs *monotone* arithmetic.
3. **It dissolves the precision wall for the cyclic case.** Planarity ranks numbers *above* months; closure
   inverts that correctly. The wall was "geometry can't certify cyclicity" — closure is the geometry that can,
   because it reads the *transition operator's* closure, not the point cloud's shape.
4. **An honest map of what does and doesn't work.** Output-side Fisher geometry (§1) and causal steering
   alone are each *insufficient* — the first passes spread blobs, the second can't see the wrap. The decisive
   signal is the **ℤ/n closure of the recovered flow**, the cheapest of the three.

## §2 follow-up — flow-isometry: an informative negative

I then tested **closure's functional twin** (`flow_isometry_defect`): does the recovered rotation `R`
**preserve the pullback-Fisher metric** — i.e., is the feature's *output* geometry rotationally symmetric
(a genuine U(1))? It reads the metric's *orientation* in a co-rotating frame, so it is robust to irregular
spacing (validated synthetically: symmetric cycle 0.01, fixed-direction line 1.0, irregular-but-symmetric
0.1–0.2). Run on Llama-2-7b (`output_isometry/closure_vs_isometry.png`):

**It fails as a certifier — and the failure is the finding.** months is the cleanest **cycle** (closure 0.03)
yet the **LEAST** metric-symmetric of all six concepts (isometry defect **0.83**, the maximum). Every real
concept lands in a compressed 0.37–0.83 band — none approach the symmetric-synthetic floor.

**Interpretation:** **cyclicity is a property of the recovered low-dimensional *coordinate* (the circle + its
flow, where `cyclic_closure` reads it), not a symmetry of the full output readout.** Pulling the Fisher metric
back from the 32000-dim logits reintroduces every month's idiosyncratic lexical associations — which the 2-D
circle abstracts away. The most semantically-rich cyclic concept is, fittingly, the *least* output-symmetric.
This **sharpens why closure wins**: it operates at the right level of abstraction (the recovered ring),
whereas the full-metric symmetry is the wrong level — swamped by per-token lexical structure. (It also retires
"§2 flow-isometry" as a certifier; the *other* §2 idea — non-abelian commutators of two flows — is untouched.)

## Honest limitations

- **Weak/ambiguous concepts** (directions/compass, kinship, emotions) sit at p≈0.13–0.19 — not certified, not
  cleanly rejected. Closure gives a graded "cyclicity," not a hard label; months is unique only at p<0.05.
- **Needs a recovered ring** (a member set or a discovery front-end like `discover.find_cycles`); it certifies
  a candidate, it doesn't find one.
- **Tuned for full cycles**: on *clean synthetic* geometry a long arc partially closes; closure works on real
  data because real non-cycles are genuinely non-rotational. The synthetic test pins the honest claim
  (full circle vs incomplete arc / blob), not "any arc."
- `directions` shows the compass is **not** cleanly cyclic in Llama word-reps (recovered order S-W-E-N) — a
  true-negative for a hoped-for positive control, reported as-is.

## Reproduce

```
PYTHONPATH=src .venv/bin/python -m pytest tests/test_functional_certify.py   # the certifier, test-first (7/7)
PYTHONPATH=src .venv/bin/python experiments/phase6/bakeoff.py                # static bake-off + figure (no GPU)
kaggle kernels push -p experiments/phase6/kaggle_causal                      # causal gold standard (GPU)
kaggle kernels output foudrayelias/saae-phase6-causal -p experiments/phase6/output_causal
PYTHONPATH=src .venv/bin/python experiments/phase6/causal_analyze.py         # causal dose-response + figure
kaggle kernels push -p experiments/phase6/kaggle_isometry                    # §2 flow-isometry (GPU)
kaggle kernels output foudrayelias/saae-phase6-isometry -p experiments/phase6/output_isometry
PYTHONPATH=src .venv/bin/python experiments/phase6/isometry_analyze.py       # closure-vs-isometry + figure
```

Method lives in `saae.functional.cyclic_closure`. Artifacts: `output/bakeoff_closure.png`,
`output_causal/causal_doseresponse.png`, `output/bakeoff.json`, `output_causal/causal.json`.
