"""Causal flow steering — intervene on the residual stream by walking along a recovered cyclic feature.

The SAAE thesis says a feature is a *flow* — a one-parameter group action — and that it is **causal**: the
model computes with the orbit, not merely correlates with it.  The decisive test of whether a recovered
circle (e.g. the month manifold) is a genuine cyclic feature rather than a coincidentally-round semantic
blob is to *apply its flow* inside the model and see the behaviour advance by the matching number of
steps.  Given the plane basis ``V`` (2×d, orthonormal rows) and the per-step generator ``R`` (a 2×2
rotation by 2π/n), ``rotate_in_plane`` replaces a residual's in-plane component by its ``k``-fold rotation
and leaves the orthogonal complement untouched — the discrete group action lifted into activation space.

Lineage: the one-parameter group action / orbit is the SAAE core; the per-step generator is read with the
same O(2) machinery as ``glue.o2_transition``; causal activation patching of a circular feature follows
Engels et al. 2024 ("Not All Language Model Features Are Linear").
"""

from __future__ import annotations

import numpy as np


def _wrap(d):
    return (np.asarray(d) + np.pi) % (2 * np.pi) - np.pi


def flow_generator(coords2d: np.ndarray, order, n: int | None = None) -> np.ndarray:
    """Clean per-step rotation that advances ONE position along the cyclic ``order`` of plane points.

    The rotation magnitude is the ideal 2π/n; its *sign* is read from the data — whether following
    ``order`` winds counter-clockwise (+) or clockwise (−) in the plane — so applying it walks month i to
    month i+1 rather than i−1.  A clean rotation (not the noisy empirical step) gives a controlled k-step
    steer.
    """
    P = np.asarray(coords2d, dtype=float)
    order = np.asarray(order)
    n = n or len(P)
    ang = np.arctan2(P[order, 1], P[order, 0])
    winding = float(np.sum(_wrap(np.diff(np.concatenate([ang, ang[:1]])))))   # net signed turn around the loop
    th = np.sign(winding) * 2 * np.pi / n
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def read_plane_angle(h: np.ndarray, V: np.ndarray) -> float:
    """In-plane angle of residual ``h`` in the 2-plane with orthonormal-row basis ``V`` (2, d)."""
    p = np.asarray(V) @ np.asarray(h)
    return float(np.arctan2(p[1], p[0]))


def rotate_in_plane(h: np.ndarray, V: np.ndarray, R: np.ndarray, k: int) -> np.ndarray:
    """Advance ``h``'s component in plane ``V`` (2×d, orthonormal rows) by ``k`` applications of ``R``.

    ``h' = h + Vᵀ(R^k − I)·Vh``: the in-plane coordinate ``p = Vh`` becomes ``R^k p`` (angle += k·step,
    magnitude preserved), while ``h − Vᵀp`` (everything orthogonal to the plane) is left exactly as it was.
    This is the cyclic group action applied surgically to one residual vector.
    """
    V = np.asarray(V, dtype=float)
    h = np.asarray(h, dtype=float)
    Rk = np.linalg.matrix_power(np.asarray(R, dtype=float), k)
    p = V @ h
    return h + V.T @ (Rk @ p - p)
