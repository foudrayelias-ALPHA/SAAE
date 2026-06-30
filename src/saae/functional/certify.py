"""Functional-geometry certifier for a discovered ring — does the model *compute* the cycle?

The Phase-3 precision wall: a tight semantic blob (metals, kinship, rhymes) is as planar / round / hollow
/ stably-ordered as the genuine month circle, so geometry alone certifies 245 "rings".  Causality is the
discriminator — but Phase 3 needed three hand-built filters plus a full behavioural steering sweep per
candidate.  This module replaces that with **one geometric criterion in the functional (Fisher) metric**:

  1. `functional_winding` — push the ring's points forward to the model's **output distribution**, embed
     the trajectory by `hellinger_embed` (Fisher-Rao geometry of the simplex), and measure the **winding
     number** of that closed output curve.  A genuine cyclic feature makes the model's *prediction* cycle
     once per loop (winding ≈ 1); a blob moves the output but does **not** cycle it (winding ≈ 0).  This is
     the load-bearing certifier — both months and metals move the output, only months winds.

  2. `tangent_fisher_energy` — the pullback-Fisher length² along the ring's cyclic tangent at each point
     (`metric.fisher_quadratic` of a finite-difference jvp).  "How much does stepping along the manifold
     move the output distribution."  A Fisher-flat ring (a direction the readout ignores) scores ≈ 0.

`certify_ring` combines them exactly as `discover.cycle.cycle_score` combines flow + stability: winding
separates the *non-cyclic* blob, the energy floor separates the *inert* blob; together they are the honest
discriminator.  The caller passes a ``logits_fn: (m, d) -> (m, V)`` — a real model tail (Kaggle, Phase 6)
or a synthetic readout (the unit tests).

Lineage: pullback-Fisher metric = FishBack (arXiv:2605.18537 is the probe; the metric is 2605.17231), used
here as a *certifier* not a steering objective; winding of the output trajectory is the geometric form of
the Phase-3 causal flow-steering test (Engels et al. 2024); cyclic ordering reuses `discover.cycle`.
"""

from __future__ import annotations

import numpy as np

from saae.discover.cycle import project_top2, flow_map
from .metric import softmax, fisher_quadratic, hellinger_embed


def _wrap(d: np.ndarray) -> np.ndarray:
    return (np.asarray(d) + np.pi) % (2 * np.pi) - np.pi


def _net_winding(P2: np.ndarray) -> float:
    """Signed winding number of a closed polyline ``P2`` (n, 2) about its own centroid, in units of 2π."""
    c = P2.mean(0)
    a = np.arctan2(P2[:, 1] - c[1], P2[:, 0] - c[0])
    da = _wrap(np.diff(np.concatenate([a, a[:1]])))     # close the loop: last → first
    return float(np.sum(da) / (2 * np.pi))


def _cyclic_order(X: np.ndarray) -> np.ndarray:
    """Candidate cyclic order of ring points (angle-sorted in their top-2 plane) — the loop traversal."""
    return flow_map(project_top2(np.asarray(X, dtype=float)))["order"]


def functional_winding(X, logits_fn, order=None, spread_tol: float = 1e-3) -> float:
    """|winding| of the model's output-distribution trajectory as it walks the ring once.

    ``X`` (n, d) ring points (residuals); ``logits_fn`` maps (m, d)→(m, V).  Returns ``|winding|`` of the
    Hellinger-embedded output trajectory taken in cyclic ``order``: ≈ 1 for a feature whose *prediction*
    cycles, ≈ 0 for one whose prediction merely wanders or is flat.  If the outputs barely vary
    (max pairwise Hellinger spread < ``spread_tol``) there is no trajectory ⇒ winding 0 (a Fisher-flat ring).
    """
    X = np.asarray(X, dtype=float)
    if order is None:
        order = _cyclic_order(X)
    P = softmax(logits_fn(X[order]))                    # (n, V) output dists in loop order
    H = hellinger_embed(P)                               # Fisher-Rao embedding of the trajectory
    Hc = H - H.mean(0)
    if np.linalg.norm(Hc, axis=1).max() < spread_tol:    # outputs essentially constant → no cycle
        return 0.0
    _, _, Vt = np.linalg.svd(Hc, full_matrices=False)
    return abs(_net_winding(Hc @ Vt[:2].T))


def cyclic_closure(X, order=None) -> float:
    """Closure defect ‖Rⁿ − I‖ of a ring's recovered successor-rotation R — the cyclicity certifier.

    Fit the single O(2) map ``R`` that advances each angle-sorted point of ``X`` (n, d) to its cyclic
    successor (via `discover.cycle.flow_map`), then measure how far ``Rⁿ`` is from the identity.  This is
    the **defining property of a ℤ/n cyclic group action** (``Rⁿ = I``): a genuine cycle closes (≈0); a
    **line / arc / blob does not** — even when it is perfectly *planar*.  That is exactly what the Phase-3
    precision wall lacked: planarity/roundness cannot tell a circle from a planar line (numbers are *more*
    planar than months), but closure can, because the n-fold periodicity amplifies any step error by n.

    Static and model-free — no forward pass, no steering.  It is the residual-side realisation of "cyclicity
    lives in the transition operator": you recover the transition operator from the point positions and test
    whether it closes, instead of intervening.  Lower = more cyclic.  On Llama-2-7b word-reps it isolates
    months (p≈0.03 vs matched-n nulls) from tight clusters, lines, and spread blobs alike.
    """
    P2 = project_top2(np.asarray(X, dtype=float))
    if order is None:
        order = np.argsort(np.arctan2(P2[:, 1], P2[:, 0]))
    R = flow_map(P2[order])["R"]
    return float(np.linalg.norm(np.linalg.matrix_power(R, len(P2)) - np.eye(2)))


def winding_of_distributions(P: np.ndarray, spread_tol: float = 1e-9) -> float:
    """|winding| of an output-distribution trajectory ``P`` (n, V) already in loop order (offline use).

    The model-free half of `functional_winding`: when the output dists at the ring points are already
    saved (e.g. from a Kaggle run), read the winding without re-invoking the model.  Used by the Phase-6
    analysis driver to render the months-loops-but-metals-doesn't figure.
    """
    H = hellinger_embed(np.asarray(P, dtype=float))
    Hc = H - H.mean(0)
    if np.linalg.norm(Hc, axis=1).max() < spread_tol:
        return 0.0
    _, _, Vt = np.linalg.svd(Hc, full_matrices=False)
    return abs(_net_winding(Hc @ Vt[:2].T))


def tangent_fisher_energy(X, logits_fn, order=None, eps: float = 1e-2) -> np.ndarray:
    """Per-point pullback-Fisher length² along the ring's cyclic tangent (output-sensitivity of stepping).

    The tangent at each point is the central difference of its cyclic neighbours (the discrete "step along
    the manifold"); its logit image ``u = J v`` is a central finite-difference jvp through ``logits_fn``
    (robust, no autograd graph — exactly what the Kaggle tail does).  Returns ``Var_{∼p}(u)`` per point.
    """
    X = np.asarray(X, dtype=float)
    if order is None:
        order = _cyclic_order(X)
    Xo = X[order]
    P = softmax(logits_fn(Xo))
    T = (np.roll(Xo, -1, 0) - np.roll(Xo, 1, 0)) / 2.0         # cyclic tangent in residual space
    T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)
    U = (logits_fn(Xo + eps * T) - logits_fn(Xo - eps * T)) / (2 * eps)   # jvp J·v, central difference
    return fisher_quadratic(U, P)


def flow_isometry_defect(X, logits_fn, order=None, eps: float = 1e-2) -> float:
    """Does the recovered rotation preserve the pullback-Fisher metric? — §2, closure's *functional* twin.

    A genuine cyclic feature has a rotational **symmetry**: the local functional geometry at each point is the
    *rotated* copy of its neighbour's, so the model treats every value equivalently up to rotation (a U(1)).
    We measure the 2×2 Fisher metric ``g_i`` on the ring's plane at each point (Fisher covariance of the
    jvps along the two plane axes), **un-rotate** it by the point's own in-plane angle (handling irregular
    spacing — months bunch), and score how far the co-rotating ``g̃_i`` varies around the loop:

        defect = mean_i ‖g̃_i − ḡ‖ / ‖ḡ‖,   g̃_i = R(−θ_i)ᵀ g_i R(−θ_i).

    Low ⇒ the metric's orientation rotates *with* the loop (a true rotational symmetry / cycle); high ⇒ the
    anisotropy is fixed in space (a line/arc — the readout has a preferred direction, not a rotating one).
    Unlike a naive uniformity of tangent-energy *magnitude* (which months' irregular spacing breaks), this
    reads the *orientation* of the metric, which a genuine symmetry preserves even when spacing is uneven.
    """
    X = np.asarray(X, dtype=float)
    n = len(X)
    if order is None:
        order = _cyclic_order(X)
    Xo = X[order]
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    e = Vt[:2]                                            # (2, d) plane basis rows e1, e2
    P = softmax(logits_fn(Xo))
    u1 = (logits_fn(Xo + eps * e[0]) - logits_fn(Xo - eps * e[0])) / (2 * eps)    # jvp J e1  (n, V)
    u2 = (logits_fn(Xo + eps * e[1]) - logits_fn(Xo - eps * e[1])) / (2 * eps)

    def cov(ua, ub):                                     # per-point Fisher covariance E_p[uaub]−E_p[ua]E_p[ub]
        return (P * ua * ub).sum(1) - (P * ua).sum(1) * (P * ub).sum(1)

    g = np.empty((n, 2, 2))
    g[:, 0, 0] = cov(u1, u1); g[:, 1, 1] = cov(u2, u2); g[:, 0, 1] = g[:, 1, 0] = cov(u1, u2)
    co = (Xo - Xo.mean(0)) @ e.T                         # (n, 2) plane coords
    ang = np.arctan2(co[:, 1], co[:, 0])
    gt = np.empty_like(g)
    for i in range(n):
        c, s = np.cos(ang[i]), np.sin(ang[i]); Ri = np.array([[c, -s], [s, c]])
        gt[i] = Ri.T @ g[i] @ Ri                         # un-rotate to the co-rotating frame
    gbar = gt.mean(0)
    return float(np.mean([np.linalg.norm(gt[i] - gbar) for i in range(n)]) / (np.linalg.norm(gbar) + 1e-12))


def certify_ring(X, logits_fn, *, eps: float = 1e-2, winding_thresh: float = 0.7,
                 energy_floor: float | None = None, rng=None, n_random: int = 8) -> dict:
    """Functional verdict for a candidate ring: does the model compute its cycle?

    ``functional`` is True iff the output **winds** once around the loop (``|winding| ≥ winding_thresh``)
    AND stepping along the ring is **Fisher-active** (mean tangent energy ≥ ``energy_floor``).  The default
    floor is data-driven: a fraction of the Fisher energy along random in-plane directions, so an inert
    ring (one the readout ignores) fails even if it accidentally winds.  Mirrors `cycle_score`'s
    flow-AND-stability gate, but in the functional metric.

    Returns ``winding``, ``tangent_energy`` (mean), ``salience`` (tangent vs random in-plane energy),
    ``energy_uniformity`` (1 − CV; an S¹ symmetry ⇒ uniform energy around the loop), and ``functional``.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(0) if rng is None else rng
    order = _cyclic_order(X)

    w = functional_winding(X, logits_fn, order)
    E = tangent_fisher_energy(X, logits_fn, order, eps)
    e_mean = float(np.mean(E))

    # baseline: Fisher energy along random unit directions inside the recovered 2-plane
    Xo = X[order]
    P = softmax(logits_fn(Xo))
    B = project_top2(X)                                   # plane coords (n, 2); recover plane basis below
    # orthonormal plane basis (d, 2) so random in-plane directions live in residual space
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    plane = Vt[:2].T                                      # (d, 2)
    rand_E = []
    for _ in range(n_random):
        a = rng.standard_normal(2)
        v = plane @ (a / (np.linalg.norm(a) + 1e-12))     # unit direction in the plane, broadcast to all pts
        v = np.tile(v, (len(Xo), 1))
        u = (logits_fn(Xo + eps * v) - logits_fn(Xo - eps * v)) / (2 * eps)
        rand_E.append(float(np.mean(fisher_quadratic(u, P))))
    base = float(np.mean(rand_E)) + 1e-12
    salience = e_mean / base
    if energy_floor is None:
        energy_floor = 0.25 * base                        # readout must use the ring more than a token shift

    uniformity = float(1.0 - np.std(E) / (e_mean + 1e-12))
    functional = bool(w >= winding_thresh and e_mean >= energy_floor)
    return {"winding": float(w), "tangent_energy": e_mean, "salience": float(salience),
            "energy_uniformity": uniformity, "energy_floor": float(energy_floor),
            "functional": functional}
