"""SAAE Phase 5 — co-firing / manifold-overlap analysis (Kaggle CPU; reads prior extraction outputs).

Self-contained numpy analysis (no GPU): reads the WikiText token residuals (saae-cofiring-corpus) and the
word-cloud residuals (saae-ringcloud-extract) as kernel sources, recovers the established manifolds, and
measures where they OVERLAP in activation space — gated by token-shuffle nulls and, decisively, by whether
the overlap structure SURVIVES removing the top global PCs (the generic "content-noun" direction confound).

Output (→ /kaggle/working): cofiring.json (token-overlap z at K=0/3/10 PCs removed, context co-firing z) + cofiring.png
"""
import json, glob
import numpy as np

LAYER = 8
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


def _find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def projection_strength(H, V, center):
    return np.linalg.norm((H - center) @ V.T, axis=1)


def manifold_firing(H, V, center):
    frac = projection_strength(H, V, center) / (np.linalg.norm(H - center, axis=1) + 1e-12)
    return (frac - frac.mean()) / (frac.std() + 1e-12)


def cofiring_matrix(F):
    Fc = (F - F.mean(0)) / (F.std(0) + 1e-12)
    return (Fc.T @ Fc) / len(F)


def cofiring_significance(F, rng, n_shuffle):
    obs = cofiring_matrix(F)
    n, K = F.shape
    null = np.empty((n_shuffle, K, K))
    for s in range(n_shuffle):
        null[s] = cofiring_matrix(np.stack([F[rng.permutation(n), k] for k in range(K)], 1))
    return obs, (obs - null.mean(0)) / (null.std(0) + 1e-12)


acts = np.load(_find("token_acts.npy")).astype(np.float64)
lids = np.load(_find("line_ids.npy"))
wa = np.load(_find("word_acts.npy"))
words = json.load(open(_find("words.json")))
widx = {w: i for i, w in enumerate(words)}
names = list(MANIFOLDS)
mu = acts.mean(0)
print(f"corpus {acts.shape}, cloud {wa.shape}, {len(names)} manifolds")


def recover_and_fire(K):
    """Token-level overlap z after projecting out the top-K corpus PCs (K=0 ⇒ no removal)."""
    Ac = acts - mu
    Xw = wa[:, LAYER, :].astype(np.float64) - mu
    if K > 0:
        samp = Ac[np.random.default_rng(0).choice(len(Ac), 20000, replace=False)]
        Pc = np.linalg.svd(samp, full_matrices=False)[2][:K]
        Ac = Ac - Ac @ Pc.T @ Pc
        Xw = Xw - Xw @ Pc.T @ Pc
    planes = {}
    for nm, ws in MANIFOLDS.items():
        idx = [widx[w] for w in ws if w in widx]
        M = Xw[idx]
        planes[nm] = np.linalg.svd(M - M.mean(0), full_matrices=False)[2][:2]
    F = np.stack([manifold_firing(Ac, V, np.zeros(Ac.shape[1])) for V in planes.values()], 1)
    sub = np.random.default_rng(1).choice(len(F), 20000, replace=False)
    _, z = cofiring_significance(F[sub], np.random.default_rng(2), n_shuffle=150)
    return z, F


def summary(z):
    tp = sorted([(z[i, j], names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))],
                reverse=True)
    offd = z[~np.eye(len(names), dtype=bool)]
    return float(np.median(np.abs(offd))), [(f"{a}-{b}", round(float(zz), 1)) for zz, a, b in tp[:6]], \
        [(f"{a}-{b}", round(float(zz), 1)) for zz, a, b in tp[-4:]]


results = {"names": names, "token_overlap": {}}
for K in (0, 3, 10):
    z, F = recover_and_fire(K)
    med, top, bot = summary(z)
    results["token_overlap"][str(K)] = {"z": z.tolist(), "median_abs": med, "top": top, "bottom": bot}
    print(f"\ntop-{K} PCs removed: median|z|={med:.1f}")
    print(f"  strongest +: {top}")
    print(f"  strongest -: {bot}")

# context co-firing (co-occurrence) at K=0 for completeness
_, F0 = recover_and_fire(0)
n_lines = int(lids.max()) + 1
Fctx = np.full((n_lines, len(names)), -np.inf)
np.maximum.at(Fctx, lids, F0)
Fctx = Fctx[np.isfinite(Fctx).all(1)]
_, zc = cofiring_significance(Fctx, np.random.default_rng(3), n_shuffle=300)
results["context_cofiring"] = {"z": zc.tolist()}
json.dump(results, open("/kaggle/working/cofiring.json", "w"), indent=2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for a, (K, ttl) in zip(ax, [(0, "token overlap (raw)"), (10, "token overlap (top-10 PCs removed)"), (None, "context co-firing")]):
    Z = np.array(results["token_overlap"][str(K)]["z"]) if K is not None else zc
    Z = Z.copy(); np.fill_diagonal(Z, 0)
    im = a.imshow(Z, cmap="RdBu_r", vmin=-40 if K is not None else -10, vmax=40 if K is not None else 10)
    a.set_xticks(range(len(names))); a.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=8)
    a.set_title(ttl, fontsize=10); fig.colorbar(im, ax=a, fraction=0.046)
fig.suptitle("Manifold overlap in Llama-2-7b — does the structure survive removing the content direction?", fontsize=11)
fig.tight_layout(); fig.savefig("/kaggle/working/cofiring.png", dpi=140)
print("\nsaved cofiring.json + cofiring.png")
