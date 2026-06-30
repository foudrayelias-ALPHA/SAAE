"""SAAE Phase 3 — UNSUPERVISED cycle discovery in the Llama-2-7b word cloud (flow + order-stability).

Supersedes the geometry-only ``find_rings.py``, whose ``ring_score`` certified 245 semantic blobs while
rejecting the genuine month circle (planarity ≠ cyclic-ness).  Here grouping is unchanged (adaptive
cosine-floor connected components — concept clusters fall out of the diffuse cloud), but a candidate is
certified a CYCLE only by the SAAE-thesis-true test (``cycle_score``): it must **encircle** (b₁≠0),
**flow** (one rotation by ≈2π/n walks the points around), and keep that **cyclic order stable across
layers**.  Cycles are deduped, ranked by (stability, flow), and read out — named only at the end.

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase3/find_cycles.py [acts_dir]``
"""

from __future__ import annotations

import json
import sys

import numpy as np

from saae.discover import pca_reduce, cycle_score, flow_map, project_top2

QUANTILES = (99.0, 99.5, 99.8, 99.9, 99.95)
MIN_SIZE, MAX_SIZE = 7, 40
JACCARD = 0.5


def load(path):
    return np.load(f"{path}/word_acts.npy"), json.load(open(f"{path}/words.json"))


def _jaccard(a, b):
    A, B = set(int(i) for i in a), set(int(i) for i in b)
    return len(A & B) / len(A | B)


def candidate_sets(acts, layers):
    """Unique candidate word-groups = connected components of the adaptive-floor cosine graph, swept over
    layers and quantiles, deduped by Jaccard (the same concept recurs across layers/floors)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    sets = {}
    for ell in layers:
        Xr = pca_reduce(acts[:, ell, :].astype(np.float64), 128)
        Xn = Xr / (np.linalg.norm(Xr, axis=1, keepdims=True) + 1e-12)
        S = Xn @ Xn.T
        off = S[np.triu_indices(len(S), 1)]
        np.fill_diagonal(S, 0.0)
        for q in QUANTILES:
            ncomp, lab = connected_components(csr_matrix(S >= np.percentile(off, q)), directed=False)
            cnt = np.bincount(lab)
            for c in range(ncomp):
                if MIN_SIZE <= cnt[c] <= MAX_SIZE:
                    idx = np.where(lab == c)[0]
                    sets[frozenset(idx.tolist())] = idx
    uniq = []
    for idx in sorted(sets.values(), key=lambda x: -len(x)):
        if all(_jaccard(idx, u) <= JACCARD for u in uniq):
            uniq.append(idx)
    return uniq


def discover(acts, words, layers):
    cands = candidate_sets(acts, layers)
    cycles = []
    for idx in cands:
        r = cycle_score(acts, idx, layers)
        if r["is_cycle"]:
            r["idx"] = idx
            r["words_cyclic"] = [words[idx[o]] for o in r["order_best"]]   # member words in cyclic order
            cycles.append(r)
    kept = []
    for r in sorted(cycles, key=lambda r: (r["stability"], r["flow_best"], r["n_active"]), reverse=True):
        if all(_jaccard(r["idx"], k["idx"]) <= JACCARD for k in kept):
            kept.append(r)
    return kept, len(cands)


def report(cycles, n_cands):
    print(f"\n{'='*78}\nUNSUPERVISED CYCLES  ({len(cycles)} certified of {n_cands} candidate groups)\n"
          f"  a cycle = encircles (b₁≠0) + flows (one rotation by ≈2π/n) + stable order across layers\n{'='*78}")
    for r in cycles:
        al = r["active_layers"]
        span = f"{min(al)}–{max(al)}" if al else "—"
        print(f"\n● stability {r['stability']:.2f} | flow {r['flow_best']:.2f} | active {r['n_active']} layers "
              f"({span}) | best L{r['best_layer']}")
        print(f"  cyclic order: {' → '.join(r['words_cyclic'])}")


def plot(cycles, acts, path, top=9):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cycles = cycles[:top]
    if not cycles:
        return
    cols = min(3, len(cycles)); rows = (len(cycles) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r, ax in zip(cycles, axes.flat):
        ax.axis("on")
        idx = r["idx"]; ell = r["best_layer"]
        P = project_top2(acts[idx, ell, :].astype(np.float64))
        order = flow_map(P)["order"]
        co = P[order]; lab = [r["words_cyclic"][i][:4] for i in range(len(order))]
        cmap = plt.cm.twilight(np.linspace(0, 1, len(co)))
        for k in range(len(co)):
            ax.annotate("", xy=co[(k + 1) % len(co)], xytext=co[k],
                        arrowprops=dict(arrowstyle="-|>", color="0.6", lw=1.0, shrinkA=7, shrinkB=7))
        ax.scatter(co[:, 0], co[:, 1], c=cmap, s=130, zorder=3, edgecolors="k", linewidths=0.4)
        for k, w in enumerate(lab):
            ax.annotate(w, co[k], fontsize=7, ha="center", va="center", zorder=4)
        ax.set_title(f"L{ell} · stab {r['stability']:.2f} · flow {r['flow_best']:.2f} · n{len(idx)}", fontsize=9)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Unsupervised cycles in Llama-2-7b (flow + order-stability)", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{path}/cycles.png", dpi=130)
    print(f"\nsaved {path}/cycles.png")


def save_summary(cycles, path):
    out = [{"words_cyclic": r["words_cyclic"], "stability": r["stability"], "flow_best": r["flow_best"],
            "n_active": r["n_active"], "best_layer": r["best_layer"], "active_layers": r["active_layers"]}
           for r in cycles]
    json.dump(out, open(f"{path}/cycles.json", "w"), indent=2)
    print(f"saved {path}/cycles.json")


def main(path="experiments/phase3/output"):
    acts, words = load(path)
    layers = list(range(2, acts.shape[1], 2))
    print(f"loaded word_acts {acts.shape} · {len(words)} words · sweeping layers {layers}")
    cycles, n_cands = discover(acts, words, layers)
    report(cycles, n_cands)
    save_summary(cycles, path)
    plot(cycles, acts, path)
    return cycles


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
