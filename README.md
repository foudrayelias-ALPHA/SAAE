# SAAE — Sparse Atlas Autoencoder

**Manifold-native featurization for language models.** Instead of representing a model's
features as a dictionary of *directions* (the SAE approach), SAAE represents each feature as a
**chart on a manifold** — a low-dimensional coordinate, a learned *flow* (the generator that moves
along the manifold), and a *topology* readout — and glues those charts into the joint object the
concepts actually form.

> Built on top of Alexander Modell's Manifold Probe (arXiv:2605.18537) for manifold *recovery*;
> SAAE contributes the flows, the glued union-of-manifolds, and the topology on top. Detailed,
> current status lives in [`PROJECT.md`](PROJECT.md); the Phase-0 design + full citation provenance
> in [`PHASE0_PLAN.md`](PHASE0_PLAN.md); the original thesis in
> [`manifold_native_featurization_brief.md`](manifold_native_featurization_brief.md).

## What it found

- **Synthetic validation (Phase 0).** On a planted circle, the atlas recovers the manifold with
  effective rank **2.0** using **2 atoms**, where a TopK-SAE dilutes the same circle across ~8 — a
  concrete, controlled instance of SAE *dilution*. A cellular-sheaf cohomology engine distinguishes
  a cylinder (orientable, H¹=1) from a Möbius band (non-orientable) by holonomy ±1.
- **On Llama-2-7B (Phases 2–3).** Recovers the **days-of-week** and **month** concepts as clean
  circles *unsupervised*, and shows the month's cyclic flow is **causal** by steering. The lesson —
  *the precision wall* — is that **geometry alone cannot certify that a recovered ring is genuinely
  cyclic; only a causal intervention can.**
- **A model-free cyclicity certifier (Phase 6).** In a bake-off of candidate certifiers,
  `cyclic_closure` = ‖Rⁿ − I‖ (fit the ring's successor rotation R, test the group law Rⁿ=I) is the
  **only** test that isolates a true cycle (months, p≈0.02) from a merely *ordered line* (counting,
  which recovers perfect order but never wraps). Closure ⊥ planarity.
- **Joint topology of glued concepts.** A nerve + twisted-coefficient sheaf cohomology reads the
  joint object two coupled concept-manifolds form — torus, winding curve, Möbius, or Klein bottle —
  from the data alone, discriminated by the first Stiefel–Whitney class w₁ rather than a bare Betti
  count.

The project is built **test-first** (~150 passing tests) with a synthetic "zoo" providing
known-ground-truth manifolds for every claim.

## Layout

```
src/saae/        core library: config, data, model, loss, metric, baselines, glue, functional, probe
experiments/     phase0 … phase6 drivers (synthetic slice → Llama-2-7B → certifier bake-off)
tests/           the pytest suite
PROJECT.md       current source of truth (status, results, design decisions)
```

## Run

```bash
PYTHONPATH=src .venv/bin/python experiments/<phase>/<driver>.py
.venv/bin/python -m pytest -q
```

> Note on provenance: this is an AI-assisted research project — much of the implementation and the
> experiment running was done with coding agents under my direction. The results (code, tests, and
> the Kaggle GPU runs behind the Llama-2-7B numbers) are real and reproducible from this repo.
