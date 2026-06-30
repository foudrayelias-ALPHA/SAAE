"""Capture vs. dilution metrics.

``greedy_variance_codes`` is adapted from goodfire-ai/sae-manifold's
``find_support_greedy_codes`` (MIT License; Bhalla et al. 2026, arXiv:2604.28119):
greedily add the latent whose actual code-contribution most reduces the residual,
giving the variance-explained-vs-#atoms curve.  A *capturing* code reaches full
variance at ≈ the manifold's ambient dimension; a *diluted* one needs far more
atoms (each tiling only an arc), so its elbow sits well above the intrinsic dim.
"""

from __future__ import annotations

import numpy as np


def effective_rank(X: np.ndarray) -> float:
    """exp(entropy of normalized singular values) of the centered point cloud."""
    s = np.linalg.svd(np.asarray(X, np.float64) - np.asarray(X, np.float64).mean(0),
                      compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def support_size(codes: np.ndarray, min_frac: float = 0.10, eps: float = 1e-6) -> int:
    """# latents that fire (|code| > eps) on at least ``min_frac`` of the points."""
    Z = np.asarray(codes)
    frac_active = (np.abs(Z) > eps).mean(0)
    return int((frac_active >= min_frac).sum())


def detect_elbow(curve: np.ndarray, min_k: int = 1) -> int:
    """Index of the point farthest from the chord of the curve (adapted from goodfire, MIT)."""
    n = len(curve)
    if n < 3:
        return max(0, n - 1)
    x = np.arange(n, dtype=float)
    y = np.asarray(curve, dtype=float)
    p0, p1 = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    line = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-12)
    pts = np.column_stack([x, y]) - p0
    # perpendicular distance to the chord = 2-D cross product (scalar); np.cross no
    # longer accepts 2-D vectors in numpy ≥2.0, so compute it explicitly.
    dist = np.abs(line[0] * pts[:, 1] - line[1] * pts[:, 0])
    dist[:min_k] = -1
    return int(np.argmax(dist))


def greedy_variance_codes(activations, codes, decoder, max_k: int = 64,
                          var_threshold: float = 0.999):
    """Greedy reconstruction of the manifold from actual codes (adapted from goodfire, MIT).

    activations X (n, d); codes Z (n, m); decoder D (m, d).  Returns
    (selected indices, variance-explained curve, elbow k).
    """
    X = np.asarray(activations, np.float64)
    Xc = X - X.mean(0)
    total = (Xc ** 2).sum()
    if total < 1e-12:
        return np.array([], int), np.array([]), 0
    Z = np.asarray(codes, np.float64)
    D = np.asarray(decoder, np.float64)
    cand = np.where((np.abs(Z) > 0).any(0))[0]
    if len(cand) == 0:
        return np.array([], int), np.array([]), 0
    Zc = Z[:, cand] - Z[:, cand].mean(0)
    Dc = D[cand]
    contrib_ss = (Zc ** 2).sum(0) * (Dc ** 2).sum(1)

    sel_local, sel, curve = [], [], []
    residual = Xc.copy()
    alive = np.ones(len(cand), bool)
    for _ in range(min(max_k, len(cand))):
        cross = (residual @ Dc.T) * Zc
        scores = 2 * cross.sum(0) - contrib_ss
        scores[~alive] = -np.inf
        best = int(np.argmax(scores))
        if not np.isfinite(scores[best]) or scores[best] <= 0:
            break
        sel_local.append(best)
        sel.append(int(cand[best]))
        alive[best] = False
        recon = Zc[:, sel_local] @ Dc[sel_local]
        residual = Xc - recon
        curve.append(1.0 - (residual ** 2).sum() / total)
        if curve[-1] >= var_threshold:
            break
    curve = np.array(curve)
    elbow = (detect_elbow(curve) + 1) if len(curve) > 2 else len(curve)
    return np.array(sel), curve, elbow
