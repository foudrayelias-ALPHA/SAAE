"""SAAE Phase 3 — UNSUPERVISED ring discovery in the Llama-2-7b word cloud + their joint relations.

Input: ``word_acts.npy`` (n_words, n_layers, 4096) + ``words.json`` from the Kaggle extraction.  No
labels, no chosen concept.  For each layer we group the cloud (connected components of the cosine graph
at an adaptive, swept similarity floor — so concept rings fall out instead of percolating through the
diffuse background) and run the label-free ``ring_score`` certifier; rings (b₁ = 1) that survive — days,
months, numbers, … — are deduped across layers, ranked by **layer-persistence** (the real/coincidence
separator), and **named only at the end** by printing their member words.  Then Stage 2: for
each pair of discovered rings we measure the principal angles between their planes *at a common layer*
(shared subspace ⇒ the model reuses a cyclic axis; orthogonal ⇒ independent factors / product-torus
regime).  The full bundle holonomy (Klein/winding) needs co-presentation data — a clean follow-up on
the pairs discovered here.

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase3/find_rings.py [acts_dir]``
"""

from __future__ import annotations

import json
import sys

import numpy as np

from saae.discover import ring_score, cosine_components, pca_reduce, subspace_relation
from saae.glue import fit_plane_frame

QUANTILES = (99.0, 99.5, 99.8, 99.9, 99.95)   # adaptive cosine-floor sweep (loose→tight; no single floor fits all)
# size band: ≥7 because b₁ certification on <7 points has a high false-positive rate (random small sets look
# ring-ish) — this deliberately forgoes small real cycles (seasons=4, compass=4) for trustworthy topology;
# ≤50 excludes merged blobs.  days=7 and months=12 sit comfortably inside.
MIN_SIZE, MAX_SIZE = 7, 50
JACCARD = 0.5                    # two rings sharing >half their words are the same concept (dedup)


def load(path):
    acts = np.load(f"{path}/word_acts.npy")
    words = json.load(open(f"{path}/words.json"))
    return acts, words


def find_at_layer(Xl: np.ndarray):
    """All certified rings among the adaptive-floor groups at one layer (full-dim ring test, PCA-reduced graph)."""
    Xr = pca_reduce(Xl, 128)                                  # reduce only for the cosine graph (speed/denoise)
    out, seen = [], set()
    for q in QUANTILES:
        for g in cosine_components(Xr, quantile=q, min_size=MIN_SIZE, max_size=MAX_SIZE):
            key = frozenset(g.tolist())
            if key in seen:
                continue
            seen.add(key)
            s = ring_score(Xl[g])                            # certify in the FULL residual space
            if s["is_ring"]:
                out.append({"idx": g, "score": s})
    return out


def _jaccard(a, b):
    A, B = set(int(i) for i in a), set(int(i) for i in b)
    return len(A & B) / len(A | B)


def dedup(rings):
    """Keep the highest-scoring representative of each concept (member-word Jaccard > JACCARD = same)."""
    kept = []
    for r in sorted(rings, key=lambda r: -r["score"]["score"]):
        if all(_jaccard(r["idx"], k["idx"]) <= JACCARD for k in kept):
            kept.append(r)
    return kept


def persistence(acts, idx, layers):
    """Layers at which this fixed word-set still certifies as a ring (the weekday 'present across N layers').

    The key separator between a real concept ring (certifies across many layers, as the weekday circle did
    across ~25) and a coincidental component that slipped through the floor at one layer (persistence ≈ 1).
    """
    return [int(l) for l in layers if ring_score(acts[idx, l, :].astype(np.float64))["is_ring"]]


def _rank(r):
    """Rank rings by layer-persistence first (real ⇒ many layers), then ring-score — the honest ordering."""
    return (len(r["persistence"]), r["score"]["score"])


def sweep(acts, words, layers):
    rings = []
    for ell in layers:
        for r in find_at_layer(acts[:, ell, :].astype(np.float64)):
            r["layer"] = int(ell)
            rings.append(r)
    kept = dedup(rings)
    for r in kept:
        r["words"] = [words[i] for i in r["idx"]]
        r["persistence"] = persistence(acts, r["idx"], layers)
    return sorted(kept, key=_rank, reverse=True)


def subspace_table(rings, acts):
    """Pairwise principal-angle relation between ring planes, evaluated at a layer both rings occupy."""
    rows = []
    for a in range(len(rings)):
        for b in range(a + 1, len(rings)):
            common = sorted(set(rings[a]["persistence"]) & set(rings[b]["persistence"]))
            if not common:
                continue
            ell = common[len(common) // 2]                   # a layer where BOTH are rings (same ambient space)
            Fa = fit_plane_frame(acts[rings[a]["idx"], ell, :].astype(np.float64))
            Fb = fit_plane_frame(acts[rings[b]["idx"], ell, :].astype(np.float64))
            rel = subspace_relation(Fa, Fb)
            rows.append((a, b, ell, rel["min_angle_deg"], rel["max_angle_deg"]))
    return rows


def robust_threshold(layers):
    """A ring is 'robust' if it certifies across ≥30% of swept layers (≥2) — real concepts persist;
    components that slipped the floor at one layer do not (the weekday circle held across ~25 layers)."""
    return max(2, round(0.3 * len(layers)))


def report(rings, acts, words, layers):
    thr = robust_threshold(layers)
    robust = [r for r in rings if len(r["persistence"]) >= thr]
    transient = len(rings) - len(robust)
    print(f"\n{'='*78}\nUNSUPERVISED RINGS  ({len(robust)} robust of {len(rings)} certified, from a "
          f"{acts.shape[0]}-word cloud, layers {layers[0]}–{layers[-1]})\n"
          f"  robust = certifies across ≥{thr} layers (real concepts persist; coincidences don't)\n{'='*78}")
    for r in sorted(robust, key=_rank, reverse=True):
        s = r["score"]
        pers = r["persistence"]
        span = f"{min(pers)}–{max(pers)}" if pers else "—"
        print(f"\n● persists {len(pers):>2} layers ({span}) | score {s['score']:.3f} | n={s['n']:>2} | "
              f"first seen L{r['layer']}")
        print(f"  planarity {s['planarity']:.2f}  isotropy {s['isotropy']:.2f}  radius_cv "
              f"{s['radius_cv']:.2f}  hollow {s['hollowness']:.2f}  max_gap {s['max_gap']/np.pi:.2f}π")
        print(f"  words: {', '.join(r['words'])}")
    if transient:
        print(f"\n  ({transient} transient candidates persisting <{thr} layers omitted — likely coincidental)")

    rows = subspace_table(robust, acts)
    if rows:
        print(f"\n{'-'*78}\nSTAGE 2 — pairwise plane relation (shared axis ⇔ small min-angle; "
              f"orthogonal ⇔ ~90°)\n{'-'*78}")
        for a, b, ell, mn, mx in sorted(rows, key=lambda x: x[3]):
            rel = "SHARED axis" if mn < 25 else ("orthogonal" if mn > 65 else "partial overlap")
            wa = ", ".join(robust[a]["words"][:4]); wb = ", ".join(robust[b]["words"][:4])
            print(f"  [{wa}…] vs [{wb}…]  @L{ell}:  min∠ {mn:5.1f}°  max∠ {mx:5.1f}°  → {rel}")


def save_summary(rings, path):
    out = [{"words": r["words"], "first_layer": r["layer"], "persistence": r["persistence"],
            "n_layers": len(r["persistence"]),
            **{k: float(r["score"][k]) for k in ("score", "planarity", "isotropy", "radius_cv",
                                                 "hollowness", "max_gap")}}
           for r in sorted(rings, key=_rank, reverse=True)]
    with open(f"{path}/rings.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved {path}/rings.json")


def plot(rings, path, top=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rings = sorted(rings, key=_rank, reverse=True)[:top]
    if not rings:
        return
    cols = min(4, len(rings)); rowsn = (len(rings) + cols - 1) // cols
    fig, axes = plt.subplots(rowsn, cols, figsize=(4.2 * cols, 4.0 * rowsn), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r, ax in zip(rings, axes.flat):
        ax.axis("on")
        c = r["score"]["coords"]
        ax.scatter(c[:, 0], c[:, 1], s=18, c="tab:blue", zorder=3)
        for (x, y), w in zip(c, r["words"]):
            ax.annotate(w, (x, y), fontsize=7, ha="center", va="bottom")
        ax.set_title(f"L{r['layer']} · score {r['score']['score']:.2f} · n{r['score']['n']}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    fig.suptitle("Unsupervised rings discovered in Llama-2-7b (word cloud)", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{path}/rings.png", dpi=130)
    print(f"saved {path}/rings.png")


def main(path="experiments/phase3/output"):
    acts, words = load(path)
    L = acts.shape[1]
    layers = list(range(2, L, 2))                            # skip embeddings; sweep mid/late residuals
    print(f"loaded word_acts {acts.shape} · {len(words)} words · sweeping layers {layers}")
    rings = sweep(acts, words, layers)
    report(rings, acts, words, layers)
    save_summary(rings, path)
    plot(rings, path)
    return rings


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
