"""SAAE Phase 5 — glue established manifolds where they CO-FIRE in a natural corpus.

Input: WikiText token residuals (`token_acts.npy`, `tokens.json`, `line_ids.npy`) from the Kaggle run, +
the Phase-3 word cloud (`word_acts.npy`/`words.json`) to recover each established manifold's subspace.

For each established manifold we compute its firing on every corpus token (projection strength), aggregate
to the **context** (line) level — does the manifold fire anywhere in this line? — and build the co-firing
graph across contexts, gated by a token-shuffle null.  The consistently co-firing manifolds are where the
model actually *uses* both together; we glue them (M2 `coactivation_nerve` → sheaf cohomology) and report
the overlap structure: which pairs, any hub, and example contexts where a top pair fires together.

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase5/cofiring_glue.py [corpus_dir] [cloud_dir]``
"""

from __future__ import annotations

import json
import sys

import numpy as np

from saae.glue import (manifold_firing, projection_strength, cofiring_significance,
                       connection_sheaf)

LAYER = 8
# established manifolds = curated member words (Phase-3 discoveries); each recovered as a top-2 PCA plane
MANIFOLDS = {
    "months": ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"],
    "numbers": ["million", "thousands", "billion", "hundred", "thousand", "hundreds", "dozen"],
    "colors": ["white", "black", "red", "blue", "yellow", "green", "brown"],
    "directions": ["north", "south", "east", "west", "North", "South", "East", "West"],
    "body": ["head", "hand", "heart", "hands", "heads", "eyes", "face"],
    "kinship": ["brother", "sister", "daughter", "sons", "father", "mother"],
    "metals": ["gold", "silver", "iron", "copper", "steel"],
    "emotions": ["hate", "fear", "anger", "love", "joy", "sadness"],
    "animals": ["dog", "cat", "horse", "cow", "dogs", "horses"],
}


def recover_planes(word_acts, words):
    widx = {w: i for i, w in enumerate(words)}
    X = word_acts[:, LAYER, :].astype(np.float64)
    center = X.mean(0)
    planes = {}
    for nm, ws in MANIFOLDS.items():
        idx = [widx[w] for w in ws if w in widx]
        M = X[idx]
        _, _, Vt = np.linalg.svd(M - M.mean(0), full_matrices=False)
        planes[nm] = Vt[:2]
    return planes, center


def main(corpus="experiments/phase5/output", cloud="experiments/phase3/output"):
    word_acts = np.load(f"{cloud}/word_acts.npy"); words = json.load(open(f"{cloud}/words.json"))
    acts = np.load(f"{corpus}/token_acts.npy").astype(np.float64)
    toks = json.load(open(f"{corpus}/tokens.json")); lids = np.load(f"{corpus}/line_ids.npy")
    print(f"corpus {acts.shape} tokens, {int(lids.max())+1} lines · {len(MANIFOLDS)} established manifolds")

    planes, _ = recover_planes(word_acts, words)
    names = list(planes)
    center = acts.mean(0)                                              # firing relative to the CORPUS baseline
    Ftok = np.stack([manifold_firing(acts, V, center) for V in planes.values()], 1)   # (n_tokens, K)

    # aggregate firing to the context (line) level: does each manifold fire anywhere in the line?
    n_lines = int(lids.max()) + 1
    Fctx = np.full((n_lines, len(names)), -np.inf)
    np.maximum.at(Fctx, lids, Ftok)                                   # context-max firing per manifold (vectorized)
    keep = np.isfinite(Fctx).all(1)
    Fctx = Fctx[keep]
    obs, z = cofiring_significance(Fctx, np.random.default_rng(0), n_shuffle=300)

    # token-level overlap: do two manifolds fire on the SAME activation (literal superposition overlap)?
    sub = np.random.default_rng(1).choice(len(Ftok), min(25000, len(Ftok)), replace=False)
    _, zt = cofiring_significance(Ftok[sub], np.random.default_rng(2), n_shuffle=200)
    print(f"\n{'-'*78}\nTOKEN-LEVEL overlap (same activation expresses both; z>4 = shared structure)\n{'-'*78}")
    print("            " + " ".join(f"{n[:5]:>6}" for n in names))
    for i, nm in enumerate(names):
        print(f"  {nm:<10}" + " ".join(f"{zt[i,j]:>6.1f}" for j in range(len(names))))
    tp = sorted([(zt[i, j], names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))],
                reverse=True)
    print("  strongest SAME-TOKEN overlaps:", [(f"{a}-{b}", round(zz, 1)) for zz, a, b in tp[:5]])

    print(f"\n{'='*78}\nCONTEXT CO-FIRING (both fire somewhere in a line; z vs shuffle null; >4 = co-occurrence)\n{'='*78}")
    print("            " + " ".join(f"{n[:5]:>6}" for n in names))
    for i, nm in enumerate(names):
        print(f"  {nm:<10}" + " ".join(f"{z[i,j]:>6.1f}" for j in range(len(names))))
    deg = [(nm, int(np.sum(z[i] > 4) - (z[i, i] > 4))) for i, nm in enumerate(names)]
    print("\n  co-firing degree (# partners at z>4):", sorted(deg, key=lambda x: -x[1]))
    pairs = sorted([(z[i, j], names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))],
                   reverse=True)
    print("  strongest co-firing pairs:", [(f"{a}-{b}", round(zz, 1)) for zz, a, b in pairs[:6]])

    # interpret the top pair — example contexts where BOTH fire
    _example_contexts(pairs[0][1], pairs[0][2], names, planes, acts, center, toks, lids)
    # glue the co-firing graph and read its joint topology (M2)
    _glue_and_read(names, planes, acts, center, z)
    _plot(names, z, corpus)
    return z


def _example_contexts(a, b, names, planes, acts, center, toks, lids, top=4):
    fa = manifold_firing(acts, planes[a], center); fb = manifold_firing(acts, planes[b], center)
    n_lines = int(lids.max()) + 1
    ctxA = np.full(n_lines, -np.inf); ctxB = np.full(n_lines, -np.inf)
    np.maximum.at(ctxA, lids, fa); np.maximum.at(ctxB, lids, fb)      # each manifold fires SOMEWHERE in the line
    score = np.minimum(ctxA, ctxB)                                    # both concepts present in the line
    print(f"\n  example contexts where [{a}] & [{b}] both fire:")
    for ln in np.argsort(-score)[:top]:
        txt = "".join(toks[t].replace("▁", " ") for t in np.where(lids == ln)[0])
        print(f"    · {txt.strip()[:120]}")


def _glue_and_read(names, planes, acts, center, z, zthr=4.0):
    edges = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names)) if z[i, j] > zthr]
    if not edges:
        print("\n  (no edges above z>4 to glue)"); return
    # restriction map per edge = O(2) transport between the two manifolds' angles on their co-firing tokens
    from saae.glue import o2_transition
    transports = []
    for i, j in edges:
        fi = projection_strength(acts, planes[names[i]], center); fj = projection_strength(acts, planes[names[j]], center)
        co = (fi > np.percentile(fi, 90)) & (fj > np.percentile(fj, 90))   # tokens where BOTH fire (top decile)
        Ai = (acts[co] - center) @ planes[names[i]].T; Aj = (acts[co] - center) @ planes[names[j]].T
        transports.append(o2_transition(Ai, Aj) if co.sum() >= 10 else np.eye(2))
    sheaf = connection_sheaf(len(names), edges, transports)
    h0, h1 = sheaf.cohomology(rtol=0.2)
    print(f"\n  GLUED co-firing graph: {len(edges)} edges over {len(names)} manifolds → "
          f"(H⁰,H¹)=({h0},{h1})  [H⁰=# components, H¹=independent co-firing loops/frustration]")


def _plot(names, z, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Z = z.copy(); np.fill_diagonal(Z, 0)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(Z, cmap="RdBu_r", vmin=-15, vmax=15)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and abs(Z[i, j]) > 4:
                ax.text(j, i, f"{Z[i,j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(Z[i, j]) > 9 else "black")
    fig.colorbar(im, label="co-firing z (red = co-fire, blue = mutually exclusive)")
    ax.set_title("Where established manifolds co-fire in Llama-2-7b (WikiText)", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{path}/cofiring.png", dpi=140)
    print(f"\nsaved {path}/cofiring.png")


if __name__ == "__main__":
    main(*(sys.argv[1:3] or []))
