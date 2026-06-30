"""Unsupervised ring discovery — find cyclic concept manifolds in an activation cloud, with no labels.

The bitter-lesson-honest front end for the joint-topology program.  Instead of hand-picking a concept
(days, months) and labelling grid prompts — which injects the answer — we feed a broad word cloud, let
groups of words emerge from their activation geometry, and *certify which groups form rings* (b₁ = 1),
circles the model computed.  We read what they are only at the very end ("oh — these are the weekdays").

Two pieces, both deliberately label-free:

  * ``ring_score(points)`` — the unsupervised circle certifier.  Unlike the weekday gate it needs **no
    calendar order** to lean on.  A genuine ring is

        (i)  *planar*      — its variance lives in a 2-plane (high ``planarity``);
        (ii) *encircling*  — the points surround their centroid, no empty semicircle, so the loop is
             non-contractible (``max_gap < π`` ⇔ centroid interior ⇔ b₁ ≠ 0);
        (iii)*round&hollow*— roughly constant radius, isotropic in-plane, and a genuine hole in the
             middle (``radius_cv`` small, ``isotropy`` high, ``hollowness`` high).

    Each clause kills one impostor: an **arc** fails encircling, a **line** fails encircling+isotropy, a
    filled **blob/disk** fails hollow, a generic high-dim **cluster** fails planar.  Thresholds are
    calibrated so the *irregular* real day-circle (planarity ≈ 0.72, radius-CV ≈ 0.39) still passes —
    planarity is the primary filter and ``score`` ranks survivors for the final human read.

  * ``mutual_knn_components(X, k)`` — candidate groups as connected components of the mutual-kNN cosine
    graph (i—j iff each is in the other's top-k).  Mutual-kNN isolates tight concept clusters with no
    preset cluster count and — unlike k-means — does **not** shatter a ring (a non-convex shape) into
    arcs, which would destroy the very topology we are hunting.

Lineage: discovering multi-dimensional ("irreducible") features unsupervised follows Engels et al. 2024
("Not All Language Model Features Are Linear"), which clustered SAE latents by co-occurrence and then
read the geometry.  Here the grouping is mutual-kNN on the raw cloud (no SAE to train) and the topology
test is the encircling/b₁ criterion rather than a visual circle — the discrete winding argument that a
loop encircles a point iff its directional samples leave no angular gap ≥ π.
"""

from __future__ import annotations

import numpy as np


# ── geometry primitives ───────────────────────────────────────────────────────
def _plane_coords(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center ``P`` and return ``(coords2, singular_values)``: top-2 PCA coordinates + full spectrum."""
    P = np.asarray(P, dtype=float)
    P = P - P.mean(0)
    _, s, Vt = np.linalg.svd(P, full_matrices=False)
    return P @ Vt[:2].T, s


def _fit_circle_center(xy: np.ndarray) -> np.ndarray:
    """Least-squares (Kasa) circle center of in-plane points ``xy`` (n, 2).

    Encircling and radius must be read about the circle's **center**, not the points' mass centroid:
    an arc's centroid is pulled inside its concavity, which would make the arc falsely "encircle" it.
    The algebraic fit ``[2x 2y 1]·[a b c] ≈ x²+y²`` gives the true center even from a partial arc.
    Falls back to the centroid (origin, since ``xy`` is already centered) when the fit is degenerate —
    collinear/line data, where the center runs to infinity (such inputs are rejected by isotropy anyway).
    """
    xy = np.asarray(xy, dtype=float)
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    sol, *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    center = sol[:2]
    scale = np.median(np.linalg.norm(xy, axis=1)) + 1e-12
    return center if np.all(np.isfinite(center)) and np.linalg.norm(center) < 1e3 * scale \
        else np.zeros(2)


def max_angular_gap(angles: np.ndarray) -> float:
    """Largest cyclic gap (radians) between consecutive angles.

    ``< π`` iff the points encircle the origin (the centroid is interior to their convex hull of
    directions) — the discrete statement that the loop is non-contractible (b₁ ≠ 0).  An arc or a line
    leaves an empty half, so its largest gap is ``≥ π``.
    """
    a = np.sort(np.asarray(angles, dtype=float) % (2 * np.pi))
    if len(a) < 2:
        return 2 * np.pi
    return float(np.max(np.diff(np.concatenate([a, [a[0] + 2 * np.pi]]))))


def ring_score(points: np.ndarray, planarity_min: float = 0.5, gap_max: float = 0.75 * np.pi,
               radius_cv_max: float = 0.5, isotropy_min: float = 0.4,
               hollowness_min: float = 0.45) -> dict:
    """Certify whether ``points`` (n, d) form a ring (b₁ = 1), label-free.  See module docstring.

    Returns the diagnostics (``planarity``, ``isotropy``, ``radius_cv``, ``hollowness``, ``max_gap``,
    ``encircles``), the boolean ``is_ring`` (all clauses pass), a continuous ``score`` for ranking, and
    the in-plane ``coords``/``angles`` for plotting.
    """
    P = np.asarray(points, dtype=float)
    n = len(P)
    coords, s = _plane_coords(P)
    planarity = float((s[:2] ** 2).sum() / (s ** 2).sum()) if s.size and (s ** 2).sum() > 0 else 0.0
    isotropy = float(s[1] / s[0]) if s.size > 1 and s[0] > 0 else 0.0
    rel = coords - _fit_circle_center(coords)               # angles/radius about the circle center, not centroid
    r = np.linalg.norm(rel, axis=1)
    rmean = float(r.mean())
    radius_cv = float(r.std() / rmean) if rmean > 0 else np.inf
    hollowness = float(np.quantile(r, 0.1) / np.median(r)) if np.median(r) > 0 else 0.0
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    gap = max_angular_gap(ang)
    encircles = gap < np.pi                                  # b₁: no empty semicircle ⇒ loops the centroid

    is_ring = bool(n >= 4 and planarity >= planarity_min and gap <= gap_max
                   and radius_cv <= radius_cv_max and isotropy >= isotropy_min
                   and hollowness >= hollowness_min)
    # smooth rank: planar · round · well-covered · hollow, each in [0,1]
    score = (planarity * isotropy * max(0.0, 1.0 - gap / np.pi)
             * max(0.0, 1.0 - radius_cv) * min(1.0, hollowness / 0.5))
    return {"n": n, "planarity": planarity, "isotropy": isotropy, "radius_cv": radius_cv,
            "hollowness": hollowness, "max_gap": gap, "encircles": encircles,
            "is_ring": is_ring, "score": float(score), "coords": coords, "angles": ang}


# ── grouping ───────────────────────────────────────────────────────────────────
def pca_reduce(X: np.ndarray, dim: int) -> np.ndarray:
    """Project ``X`` (n, D) onto its top-``dim`` principal axes (centered) — speeds the kNN graph and
    denoises, while preserving any low-rank ring (which lives in a 2-plane ⊂ the top PCs)."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:min(dim, Vt.shape[0])].T


def cosine_components(X: np.ndarray, quantile: float = 99.5, min_size: int = 5,
                      max_size: int = 50) -> list[np.ndarray]:
    """Candidate groups = connected components of the cosine graph thresholded at an adaptive floor.

    Keep only edges whose cosine exceeds the ``quantile``-th percentile of all off-diagonal similarities.
    In a broad word cloud the background is diffuse but has a heavy *coincidental* tail, so a plain kNN
    graph percolates — every concept ring chains through the background into one giant component.  The
    adaptive floor prunes each node's weak edges, so a ring connects **only** to its true ring-neighbours
    and falls out as its own small component.  No single floor serves every ring (a tight 12-cycle wants
    a higher percentile than a loose one), so the caller *sweeps* ``quantile``; a coincidental component
    that slips through at one floor is killed later by layer-persistence, not here.  Returns index arrays.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    Xn = np.asarray(X, dtype=float)
    Xn = Xn / (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-12)
    S = Xn @ Xn.T
    tau = float(np.percentile(S[np.triu_indices(len(S), 1)], quantile))
    np.fill_diagonal(S, 0.0)                                 # drop self-loops (cos = 1 on the diagonal)
    ncomp, lab = connected_components(csr_matrix(S >= tau), directed=False)
    counts = np.bincount(lab)
    return [np.where(lab == c)[0] for c in range(ncomp) if min_size <= counts[c] <= max_size]


def mutual_knn_components(X: np.ndarray, k: int = 8, min_size: int = 4,
                          max_size: int = 40) -> list[np.ndarray]:
    """Candidate groups = connected components of the mutual-kNN cosine graph, sized in [min,max].

    ``i—j`` iff each is among the other's ``k`` nearest by cosine.  Mutuality gives tight clusters with
    no preset count; component (not centroid) membership keeps a ring intact.  Returns index arrays.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    Xn = np.asarray(X, dtype=float)
    Xn = Xn / (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-12)
    n = len(Xn)
    k = max(1, min(k, n - 1))
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    nn = np.argpartition(-S, kth=k - 1, axis=1)[:, :k]      # top-k neighbours per row (unordered)
    nbr = [set(row.tolist()) for row in nn]
    rows, cols = [], []
    for i in range(n):
        for j in nn[i]:
            if i in nbr[j]:                                  # mutual edge
                rows.append(i); cols.append(j)
    if not rows:
        return []
    g = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    ncomp, lab = connected_components(g, directed=False, connection="weak")
    groups = []
    for c in range(ncomp):
        idx = np.where(lab == c)[0]
        if min_size <= len(idx) <= max_size:
            groups.append(idx)
    return groups


# ── pairwise subspace relation (Stage-2 seed: shared subspace vs orthogonal) ──
def subspace_relation(F1: np.ndarray, F2: np.ndarray) -> dict:
    """Principal angles between two plane-frames (d, m).  ``min_angle_deg → 0`` ⇒ they share an axis
    (the model *reuses* a cyclic subspace across the two concepts); ``→ 90`` ⇒ orthogonal (independent
    factors, the product-torus regime).  The full bundle holonomy still needs co-presentation data."""
    from scipy.linalg import subspace_angles

    Q1, _ = np.linalg.qr(np.asarray(F1, dtype=float))
    Q2, _ = np.linalg.qr(np.asarray(F2, dtype=float))
    ang = np.degrees(subspace_angles(Q1, Q2))
    return {"angles_deg": ang, "min_angle_deg": float(ang.min()), "max_angle_deg": float(ang.max())}
