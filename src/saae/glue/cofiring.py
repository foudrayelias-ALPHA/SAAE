"""Gluing manifolds by CO-FIRING — where established manifolds overlap in activation space.

Not geometric subspace overlap (which is generic in high-D — the audit showed months⊥days is the default),
but *activation* overlap: two manifolds are glued where they **fire together** on real inputs.  A manifold
"fires" on a token when that token's activation projects strongly onto the manifold's recovered subspace —
the Modell-style read-out magnitude, large exactly when the token lands on/in the manifold.  Two manifolds
**co-fire** when their firing signals rise and fall together across a corpus; the consistently co-firing
pairs are where the model actually *uses* both, and those become the glue edges fed to `coactivation_nerve`
→ the sheaf cohomology then reads the joint structure (consistent / frustrated / non-orientable).

Every co-firing claim is gated by a **token-shuffle null** (break the co-occurrence, keep the marginals) —
the audit's discipline: report only co-firing that exceeds what independent manifolds give by chance.

Lineage: the manifold read-out / projection is Modell (`2605.18537`); the co-activation nerve + frozen
holonomy is the Phase-1 M2 work (Hansen–Gebhart `2012.06333` restriction maps); sparse co-firing freezing
the compositional obstruction is the SAAE contribution.
"""

from __future__ import annotations

import numpy as np


def projection_strength(H: np.ndarray, V: np.ndarray, center: np.ndarray | None = None) -> np.ndarray:
    """Per-row magnitude ‖proj_V(h − center)‖ — the manifold's activation on each token (n,).

    ``V`` is ``(k, d)`` with orthonormal rows (the recovered manifold subspace).  Large when the token
    expresses the manifold (lands on/in it), ~0 when it doesn't.  ``center`` defaults to the corpus mean.
    """
    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)
    if center is None:
        center = H.mean(0)
    return np.linalg.norm((H - center) @ V.T, axis=1)


def manifold_firing(H: np.ndarray, V: np.ndarray, center: np.ndarray | None = None) -> np.ndarray:
    """z-scored firing signal — the FRACTION of a token's energy in the manifold subspace, then z-scored.

    Critically NOT the raw projection magnitude: that is confounded by token norm (a high-magnitude token
    projects strongly onto *every* subspace, so all manifolds appear to co-fire — a pure artifact).  The
    norm-invariant fraction ``‖proj_V(h−center)‖ / ‖h−center‖`` = cos(angle to the subspace) fixes this, and
    because a unit direction's energy is conserved across orthogonal planes a token cannot strongly express
    many manifolds at once — so co-firing reflects genuine overlap, not magnitude.
    """
    H = np.asarray(H, dtype=float)
    if center is None:
        center = H.mean(0)
    frac = projection_strength(H, V, center) / (np.linalg.norm(H - center, axis=1) + 1e-12)
    return (frac - frac.mean()) / (frac.std() + 1e-12)


def cofiring_matrix(F: np.ndarray) -> np.ndarray:
    """``(K, K)`` Pearson correlation of the K manifolds' firing across the n tokens of ``F`` (n, K).

    High positive ⇒ the two manifolds light up on the same inputs (activation-space overlap); ~0 ⇒ they
    fire independently; negative ⇒ mutually exclusive.
    """
    F = np.asarray(F, dtype=float)
    Fc = (F - F.mean(0)) / (F.std(0) + 1e-12)
    return (Fc.T @ Fc) / len(F)


def cofiring_significance(F: np.ndarray, rng: np.random.Generator, n_shuffle: int = 200):
    """Co-firing ``(obs, z)``: observed correlation and its z-score vs a per-column token-shuffle null.

    Shuffling each manifold's firing over tokens independently destroys co-occurrence while preserving each
    manifold's own firing distribution — so ``z`` isolates genuine co-firing from the chance overlap of two
    independent manifolds.  Glue only pairs with ``z`` above a threshold (e.g. 4).
    """
    obs = cofiring_matrix(F)
    n, K = F.shape
    null = np.empty((n_shuffle, K, K))
    for s in range(n_shuffle):
        Fs = np.stack([F[rng.permutation(n), k] for k in range(K)], axis=1)
        null[s] = cofiring_matrix(Fs)
    z = (obs - null.mean(0)) / (null.std(0) + 1e-12)
    return obs, z
