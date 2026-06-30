"""Flow + order-stability — the SAAE-thesis-true test for a genuine cyclic feature (vs a semantic blob).

The geometric certifier (``ring_score``) cannot separate a real cycle from a tight cluster: with 7–12
points a kinship/colour/shape *blob* is as planar, round and hollow as a circle, and on real single-word
activations the genuine month circle is actually *less* planar (≈0.40) than those blobs (0.6–0.8).  What
truly distinguishes the month circle is not its shape but its **flow** — the one-parameter group action
the SAAE thesis is built on — and the **stability of its cyclic order across layers**:

  * ``flow_consistency`` — project the group to its top-2 plane, sort by angle (the candidate cyclic
    order), and fit the single O(2) map that sends each point to its cyclic successor.  A genuine cycle
    is advanced by ONE rotation by ≈2π/n with small residual (the discrete generator of the circle
    action); a blob has no such consistent successor rotation.

  * ``order_stability`` — a real cycle keeps the SAME cyclic order across layers (the months hold
    calendar order from layer 4 through 11), whereas a blob's angular order is a per-layer coincidence
    that reshuffles.  ``cyclic_agreement`` compares two cyclic orders up to rotation+reflection (the
    gauge of a circle), so "Jan→…→Dec" and "Dec→…→Jan" count as the same cycle.

A group is certified a cycle only if it flows like one at several layers AND those layers agree on the
order — flow alone passes a coincidentally-round blob, stability alone passes a stable non-cyclic
cluster; together they are the honest discriminator.

Lineage: the one-parameter group action / flow is the SAAE core (orbits as features); reading the
generator as the per-step O(2) transition reuses ``glue.o2_transition`` (Hansen–Gebhart restriction
maps).  Order-stability is the across-layer analogue of the persistence test from the weekday work.
"""

from __future__ import annotations

import numpy as np

from .ring import _fit_circle_center, max_angular_gap


def project_top2(X: np.ndarray) -> np.ndarray:
    """Mean-center ``X`` (n, d) and return its top-2 PCA coordinates (n, 2) — the candidate circle plane."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T


def flow_map(P2: np.ndarray) -> dict:
    """Best O(2) map sending each angle-sorted point to its cyclic successor (the circle's generator).

    Returns ``order`` (element indices in angular order), ``rotation`` (det > 0 — a true cycle advances
    by a rotation, not a reflection), ``step_angle`` (the per-step rotation; ≈2π/n for a uniform cycle),
    and the relative ``residual`` ‖P·R − successor‖ / ‖successor‖ (small ⇔ a single rotation really does
    walk the points around the loop).
    """
    from scipy.linalg import orthogonal_procrustes

    P2 = np.asarray(P2, dtype=float)
    ang = np.arctan2(P2[:, 1], P2[:, 0])
    order = np.argsort(ang)
    P = P2[order]
    Pn = P2[np.roll(order, -1)]                              # cyclic successor of each angle-sorted point
    Pc, Pnc = P - P.mean(0), Pn - Pn.mean(0)
    R, _ = orthogonal_procrustes(Pc, Pnc)
    resid = float(np.linalg.norm(Pc @ R - Pnc) / (np.linalg.norm(Pnc) + 1e-12))
    return {"order": order, "rotation": bool(np.linalg.det(R) > 0),
            "step_angle": float(np.arctan2(R[1, 0], R[0, 0])), "residual": resid, "R": R}


def flow_consistency(P2: np.ndarray) -> float:
    """Scalar in [0,1]: how cleanly a single rotation by ≈2π/n flows the points around the loop.

    ``rotation`` (else 0) · step-near-2π/n · (1 − residual).  ≈1 for a uniform circle, high for a noisy
    real cycle, ≈0 for a blob whose successor map is neither a clean rotation nor low-residual.
    """
    n = len(P2)
    if n < 4:
        return 0.0
    f = flow_map(P2)
    ideal = 2 * np.pi / n
    step_ok = max(0.0, 1.0 - abs(abs(f["step_angle"]) - ideal) / ideal)
    resid_ok = max(0.0, 1.0 - f["residual"])
    return float((1.0 if f["rotation"] else 0.0) * step_ok * resid_ok)


def _successors(order: np.ndarray) -> dict:
    """Map each element to the one after it in the cyclic sequence ``order``."""
    o = np.asarray(order)
    return {int(o[i]): int(o[(i + 1) % len(o)]) for i in range(len(o))}


def cyclic_agreement(order_a, order_b) -> float:
    """Agreement of two cyclic orders in [0,1], up to rotation AND reflection (the gauge of a circle).

    Rotation never changes the successor relation; reflection swaps successor↔predecessor.  So we compare
    a's successors to b's successors (forward) and to b's predecessors (reflected), and take the better —
    "Jan→…→Dec" and "Dec→…→Jan" are the same cycle.  Random orders score ≈ 1/(n−1).
    """
    sa, sb = _successors(order_a), _successors(order_b)
    pb = {v: k for k, v in sb.items()}                       # predecessor in b (= successor of reversed b)
    fwd = np.mean([sa[e] == sb[e] for e in sa])
    bwd = np.mean([sa[e] == pb[e] for e in sa])
    return float(max(fwd, bwd))


def order_stability(orders) -> float:
    """Mean pairwise ``cyclic_agreement`` across a list of per-layer cyclic orders ∈ [0,1].

    High ⇔ the same cycle recurs layer after layer (a real concept); ≈chance ⇔ the order is a per-layer
    coincidence (a blob).  Needs ≥2 orders; returns 0 otherwise.
    """
    orders = [np.asarray(o) for o in orders]
    if len(orders) < 2:
        return 0.0
    ags = [cyclic_agreement(orders[i], orders[j])
           for i in range(len(orders)) for j in range(i + 1, len(orders))]
    return float(np.mean(ags))


def _encircles(P2: np.ndarray) -> bool:
    """b₁ ≠ 0: the points loop around their circle center (no empty semicircle) — a cycle, not a line/arc.

    Read about the least-squares circle center (an ordinal sequence's centroid sits on the line, but its
    fitted center is off to one side, so the points span < π about it ⇒ rejected)."""
    rel = P2 - _fit_circle_center(P2)
    return max_angular_gap(np.arctan2(rel[:, 1], rel[:, 0])) < np.pi


def cycle_score(acts: np.ndarray, idx, layers, flow_min: float = 0.35,
                stability_min: float = 0.6, min_active: int = 3) -> dict:
    """Certify the word-set ``idx`` as a genuine cycle across ``layers`` of ``acts`` (n_words, L, d).

    Per layer: project the group to its plane, measure ``flow_consistency`` and record the cyclic order.
    A layer is *active* when the group both **encircles** (b₁ ≠ 0 — rules out ordinal lines like number
    magnitudes) and **flows** like a cycle (``flow_consistency ≥ flow_min``).  The group is a cycle iff it
    is active at ≥ ``min_active`` layers AND those layers agree on the order (``order_stability ≥
    stability_min``): encircling says "it loops", flow says "one rotation walks it", stability says "it is
    the same loop layer after layer" — the three conditions of a one-parameter cyclic feature.
    """
    idx = np.asarray(idx)
    flows, orders, enc = [], [], []
    for ell in layers:
        P = project_top2(acts[idx, ell, :].astype(np.float64))
        flows.append(flow_consistency(P))
        orders.append(flow_map(P)["order"])
        enc.append(_encircles(P))
    flows = np.array(flows)
    active = [i for i in range(len(layers)) if flows[i] >= flow_min and enc[i]]
    stability = order_stability([orders[i] for i in active]) if len(active) >= 2 else 0.0
    is_cycle = bool(len(active) >= min_active and stability >= stability_min)
    best = max(active, key=lambda i: flows[i]) if active else int(np.argmax(flows))
    return {"is_cycle": is_cycle, "stability": stability, "n_active": len(active),
            "flow_best": float(flows[best]), "flow_median_active": float(np.median(flows[active])) if active else 0.0,
            "best_layer": int(layers[best]), "active_layers": [int(layers[i]) for i in active],
            "order_best": orders[best].tolist()}
