# Phase 3 — unsupervised cycle discovery + causal validation (Llama-2-7b)

The arc: **found → wall → causality.** Unsupervised geometry *finds* a real cyclic feature (the month
circle) but *cannot certify* it (circular geometry is pervasive in LLM word-reps); **causal flow-steering**
is the certifier. Full writeup in repo `PROJECT.md` (Phase 3). Engine: `src/saae/discover/{ring,cycle,steer}.py`.

## Pipeline

| step | command | output |
|---|---|---|
| 1. extract word cloud | Kaggle `kaggle/run.py` (`foudrayelias/saae-ringcloud-extract`) | `output/word_acts.npy` (6001, 33, 4096) + `words.json` |
| 2. geometric ring-finder | `PYTHONPATH=src .venv/bin/python find_rings.py output` | `output/rings.{json,png}` — 245 certified (mostly semantic blobs) |
| 3. flow + order-stability | `PYTHONPATH=src .venv/bin/python find_cycles.py output` | `output/cycles.{json,png}` — 65 certified; months in top tier but not privileged |
| 4. causal steering | Kaggle `causal/run.py` (`foudrayelias/saae-month-causal`) | `causal/causal.json` |
| 5. causal analysis | `PYTHONPATH=src .venv/bin/python causal/analyze.py causal` | `causal/causal_steering.png` |

## Results (figures)

- **`output/month_circle.png`** — the 12 months recovered **unsupervised** from the 6001-word cloud, in
  perfect calendar order at layer 8, next-month flow **+30.7° ≈ 30° (2π/12)**. Named only at the end.
- **`causal/causal_steering.png`** — steering the month plane moves the predicted month **forward,
  monotonically with rotation** (dose–response); **random and metals control planes do nothing** (0% of
  cells). Specific + directional; partial because a token-copy readout resists small nudges.

## The precision wall (the key finding)

With 7–12 points, a tight *semantic* cluster (kinship, colours, metals, body-parts, rhymes) is as planar,
round and hollow as a real circle — `ring_score` certified **245** "rings." Planarity is nearly backwards
(the genuine month circle is planarity ~0.40; blobs are 0.6–0.8). Flow + order-stability + encircling cut
this to **65**, but months still isn't geometrically privileged (~17 clusters tie at stability 1.0). **What
separates a cycle from a blob is function, not shape** — the model does modular arithmetic on months, not on
metals — so the causal steering test (step 4–5) is what actually certifies the month cycle.

> Caveat: only 4/7 weekday words are single Llama tokens, so the single-token cloud cannot contain the day
> cycle; recovering days needs a multi-token re-extraction.
