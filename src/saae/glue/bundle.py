"""Base-cover bundle primitives — reading the joint topology of glued manifolds.

The reframed core (build ON Modell's recovered manifolds; glue them).  Given two recovered
concept-circles in superposition, treat one as the **base** and the other as the **fiber**, cover
the base loop with arcs (the cycle nerve of 0d/0e), and read how the fiber is transported around
the base.  The monodromy classifies the joint object:

    fiber-dim 1, holonomy +1   → trivial product            → torus  T²  (b₁ = 2)
    fiber-dim 0, winding n      → (1,n) sub-cycle            → winding curve (b₁ = 1)
    fiber-dim 1, holonomy −1    → orientation-reversal       → Klein / Möbius (b₁ = 1, w₁ ≠ 0)

These are the pieces *beyond* the sheaf engine: invert a known embedding to recover a factor's
coordinate (``factor_coords``), measure a fiber's circular concentration to get its dimension
(``circular_mean_resultant`` / ``fiber_dimension``), the O(2) transition between two fiber states
generalising 0e's sign-only ``procrustes_orientation`` to a full rotation (``o2_transition``), and
the accumulated SO(2) holonomy → winding number around the base loop (``loop_holonomy``).  The
±1 orientation holonomy and its cohomology stay in ``sheaf.py`` (reused unchanged).

Lineage: cover/nerve + restriction-map holonomy from Hansen & Gebhart 2012.06333 / Bodnar
2202.04579 (as in 0d/0e); the winding number is the degree of the fiber-phase map S¹→S¹ = the
homology class in H₁(T²)=Z² of the data sub-cycle.
"""

from __future__ import annotations

import numpy as np


def factor_coords(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Recover a factor's clean coordinate from a superposed embedding.

    ``V`` is ``(d, k)`` with orthonormal columns, so ``X @ V`` inverts ``P ↦ P @ Vᵀ`` exactly and
    is blind to any other factor embedded in an orthogonal subspace (Modell's deflation makes the
    recovered subspaces orthogonal, so this is the faithful read-out).
    """
    return np.asarray(X) @ np.asarray(V)


def circular_mean_resultant(angles: np.ndarray) -> tuple[float, float]:
    """Circular mean and resultant length ``R = |⟨e^{iθ}⟩| ∈ [0,1]`` of a set of angles.

    ``R → 1`` when the angles are concentrated (the fiber is a single point over this base-arc),
    ``R → 0`` when they are spread around the circle (the fiber is a full circle).
    """
    z = np.mean(np.exp(1j * np.asarray(angles, dtype=float)))
    return float(np.angle(z)), float(np.abs(z))


def circular_factorization(theta: np.ndarray, labels: np.ndarray) -> float:
    """Circular R² ∈ [0,1]: how much of a circular variable ``theta`` is explained by ``labels`` alone.

    Circular variance ``= 1 − R`` (``R`` the resultant length).  Returns ``1 − within-label / total``: → 1
    when the label *determines* the angle (e.g. the month-angle is fixed by the month in a product torus),
    → 0 when the label is irrelevant (the month-angle does not depend on the day-of-week).  The
    **product-torus test** for a joint (month, day) representation: each factor's angle is explained by its
    OWN label and not the other's, and the two recovered planes are orthogonal (`subspace_relation`); a
    high cross-term (month-angle explained by day) means the cycles are entangled, not an independent T².
    """
    theta = np.asarray(theta, dtype=float)
    labels = np.asarray(labels)

    def cvar(a):
        return 1.0 - np.abs(np.mean(np.exp(1j * a))) if len(a) else 0.0

    total = cvar(theta)
    if total < 1e-9:
        return 1.0
    within = sum(np.sum(labels == L) * cvar(theta[labels == L]) for L in np.unique(labels)) / len(theta)
    return float(max(0.0, 1.0 - within / total))


def fiber_dimension(angles: np.ndarray, thresh: float = 0.5) -> int:
    """Fiber dimension over a base-arc: 0 (determined, concentrated) or 1 (free, spread)."""
    _, r = circular_mean_resultant(angles)
    return 0 if r > thresh else 1


def o2_transition(zi: np.ndarray, zj: np.ndarray) -> np.ndarray:
    """Best O(2) map ``R`` with ``zi @ R ≈ zj`` (orthogonal Procrustes), returned in full.

    Generalises 0e's ``procrustes_orientation`` (which kept only ``sign(det R)``): ``det R`` gives
    orientation (+1 rotation, −1 reflection) and ``atan2(R₁₀, R₀₀)`` gives the rotation angle, so
    the same primitive feeds both the twist (sign → sheaf cohomology) and the winding (angle).
    """
    from scipy.linalg import orthogonal_procrustes

    R, _ = orthogonal_procrustes(np.asarray(zi) - np.mean(zi, 0), np.asarray(zj) - np.mean(zj, 0))
    return R


def _wrap(d: np.ndarray) -> np.ndarray:
    """Wrap angle differences to (−π, π]."""
    return (d + np.pi) % (2 * np.pi) - np.pi


def loop_holonomy(rep_angles) -> dict:
    """Accumulate the SO(2) holonomy of per-arc representative phases around a closed base loop.

    ``rep_angles`` are the fiber's representative phase in each of the ``K`` base-arcs, in cyclic
    order (arc ``K-1`` closes onto arc ``0``).  Summing the wrapped arc-to-arc phase steps gives the
    total rotation; ``winding = round(total / 2π)`` is the degree of the fiber-phase map — the
    homology class of a correlated (1,n) data curve.  Faithful provided ``K > 2|n|`` (each step
    ``< π``, the discrete-loop Nyquist limit), which the cover density controls.
    """
    ang = np.asarray(rep_angles, dtype=float)
    steps = _wrap(np.roll(ang, -1) - ang)                   # K cyclic arc-to-arc steps
    total = float(steps.sum())
    return {"winding": int(round(total / (2 * np.pi))), "total_angle": total}


def base_arcs(angles: np.ndarray, K: int) -> np.ndarray:
    """Assign each sample to one of ``K`` equal arcs of the base circle (the cycle-nerve vertices)."""
    a = np.asarray(angles, dtype=float) % (2 * np.pi)
    return np.clip((a / (2 * np.pi / K)).astype(int), 0, K - 1)


def fit_plane_frame(points: np.ndarray) -> np.ndarray:
    """Orthonormal ``(d, 2)`` frame of the best-fit 2-plane through ``points`` (top-2 PCA axes).

    A circle fiber over a base-arc lives in a 2-plane; this recovers that plane.  The frame's
    in-plane orientation is arbitrary (PCA gauge) — ``plane_frame_holonomy`` cancels it.
    """
    P = np.asarray(points, dtype=float)
    P = P - P.mean(0)
    _, _, Vt = np.linalg.svd(P, full_matrices=False)
    return Vt[:2].T


def plane_frame_holonomy(frames) -> float:
    """Orientation holonomy ``w₁ ∈ {+1,−1}`` of a fiber **plane** transported around the base loop.

    ``frames`` = ``K`` orthonormal ``(d, 2)`` frames in cyclic order (arc ``K−1`` closes onto arc 0),
    one per base-arc, with arbitrary per-arc orientation.  Returns ``sign(∏ det(Fᵢᵀ Fᵢ₊₁))``: each
    arc's gauge ``Gᵢ ∈ O(2)`` enters the cyclic product as ``det(Gᵢ)² = +1``, so the result is
    gauge-invariant and equals the bundle's orientation holonomy — ``+1`` trivial (torus), ``−1``
    reflection (Klein bottle).  This is ``frame_holonomy`` (a line direction) lifted to a 2-frame,
    so the twist can be read on a genuine **circle** fiber, not only a segment.
    """
    F = [np.asarray(Fi, dtype=float) for Fi in frames]
    K = len(F)
    prod = 1.0
    for i in range(K):
        prod *= np.sign(np.linalg.det(F[i].T @ F[(i + 1) % K]))
    return float(np.sign(prod))


def coactivation_nerve(X: np.ndarray, Vs, active: np.ndarray, min_count: int = 50):
    """Build the concept nerve from sparse co-firing data (Milestone 2).

    An edge ``(i,j)`` exists when concepts ``i,j`` co-fire on at least ``min_count`` samples; its
    restriction map is the O(2) transport between their recovered frames on those samples
    (``o2_transition`` of the conditional ``θ_i, θ_j``) — i.e. the measured pairwise coupling.
    Per-concept frame gauge cancels in the cyclic product, so the sheaf signature it feeds
    (`connection_sheaf`) is gauge-invariant.  Returns ``(edges, transports)``.
    """
    n_concepts = len(Vs)
    edges, transports = [], []
    for i in range(n_concepts):
        for j in range(i + 1, n_concepts):
            both = active[:, i] & active[:, j]
            if int(both.sum()) < min_count:
                continue
            edges.append((i, j))
            transports.append(o2_transition(factor_coords(X[both], Vs[i]),
                                             factor_coords(X[both], Vs[j])))
    return edges, transports


def base_loop_holonomy(loop_angle: np.ndarray, band_angle: np.ndarray, fiber: np.ndarray,
                       kind: str = "orientation", K: int = 24, band_center: float = 0.0,
                       halfwidth: float = np.pi / 8):
    """Holonomy of a bundle around ONE generator loop of a higher-dimensional base (Milestone 2-geo).

    Fix the other base coordinate ``band_angle`` in a thin band (selecting a genuine coordinate
    circle of the base), cover ``loop_angle`` into ``K`` arcs, and read how the ``fiber`` is
    transported around that loop — ``kind="orientation"`` fits the fiber plane per arc and returns
    ``plane_frame_holonomy`` (``±1``, the w₁ for this base loop); ``kind="winding"`` returns the
    SO(2) ``loop_holonomy`` winding number of the fiber phase.  Different band centers give conjugate
    (same-class) holonomy, so the result is the monodromy of π₁(base)'s generator — the per-loop
    entry of the orientation-(Z/2) / winding-(Z) lattice that makes a T²-base genuinely 3-D.
    """
    sel = np.abs(np.angle(np.exp(1j * (np.asarray(band_angle) - band_center)))) <= halfwidth
    arc = base_arcs(np.asarray(loop_angle)[sel], K)
    fib = np.asarray(fiber)[sel]
    if kind == "orientation":
        return plane_frame_holonomy([fit_plane_frame(fib[arc == i]) for i in range(K)])
    if kind == "winding":
        rep = [circular_mean_resultant(np.arctan2(fib[arc == i][:, 1], fib[arc == i][:, 0]))[0]
               for i in range(K)]
        return loop_holonomy(rep)["winding"]
    raise ValueError(f"unknown kind {kind!r} (use 'orientation' or 'winding')")
