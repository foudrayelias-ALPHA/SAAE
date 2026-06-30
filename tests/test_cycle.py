"""Test-first coverage for the flow + order-stability cycle test (the real cycle/blob discriminator).

The geometric ``ring_score`` can't tell a genuine cycle from a tight semantic blob; these pin the two
signals that can.  ``flow_consistency`` must be high for a circle (a single rotation walks the points
around) and low for a blob; ``cyclic_agreement`` must treat rotated/reflected orders as the same cycle
and random orders as disagreement; ``order_stability`` must be high when the same loop recurs across
layers and low when the order is a per-layer coincidence; and ``cycle_score`` must certify a circle that
keeps its order across layers while rejecting a per-layer-independent blob — exactly the months-vs-blob
situation on real data.
"""

import numpy as np

from saae.discover.cycle import (
    project_top2, flow_map, flow_consistency, cyclic_agreement, order_stability, cycle_score,
)


def _plane(d, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    return Q


def _circle(n, d, rng, R=3.0, noise=0.0, angles=None, B=None):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) if angles is None else np.asarray(angles)
    xy = R * np.stack([np.cos(a), np.sin(a)], 1)
    B = _plane(d, rng) if B is None else B
    return xy @ B.T + noise * rng.standard_normal((n, d))


# ── flow_map / flow_consistency ───────────────────────────────────────────────
def test_flow_map_on_circle_is_a_rotation_by_2pi_over_n():
    rng = np.random.default_rng(0)
    P = project_top2(_circle(12, 32, rng, noise=0.01))
    f = flow_map(P)
    assert f["rotation"]                                          # advances by a rotation, not a reflection
    assert abs(abs(f["step_angle"]) - 2 * np.pi / 12) < 0.05      # one slot per step
    assert f["residual"] < 0.05                                   # a single rotation really walks the loop


def test_flow_consistency_high_for_circle_low_for_blob():
    rng = np.random.default_rng(1)
    circle = flow_consistency(project_top2(_circle(12, 32, rng, noise=0.02)))
    blob = flow_consistency(project_top2(rng.standard_normal((12, 32))))   # isotropic cluster, no cyclic flow
    assert circle > 0.8 and blob < 0.4 and circle > blob


def test_flow_consistency_survives_irregular_spacing():
    """A real cycle (weekday-like bunching) still flows; the rotation is just noisier."""
    rng = np.random.default_rng(2)
    ang = np.sort(np.linspace(0, 2 * np.pi, 7, endpoint=False) + 0.3 * rng.standard_normal(7))
    assert flow_consistency(project_top2(_circle(7, 32, rng, noise=0.05, angles=ang))) > 0.45


# ── cyclic_agreement: rotation/reflection invariance ──────────────────────────
def test_cyclic_agreement_identity_rotation_reflection_are_one():
    o = np.arange(12)
    assert cyclic_agreement(o, o) == 1.0
    assert cyclic_agreement(o, np.roll(o, 5)) == 1.0             # rotation of the circle → same cycle
    assert cyclic_agreement(o, o[::-1]) == 1.0                   # reflection → same cycle


def test_cyclic_agreement_low_for_random_orders():
    rng = np.random.default_rng(3)
    scores = [cyclic_agreement(rng.permutation(12), rng.permutation(12)) for _ in range(40)]
    assert np.mean(scores) < 0.35                                # ≈ chance 1/(n−1), nowhere near 1


# ── order_stability across layers ─────────────────────────────────────────────
def test_order_stability_high_for_recurring_cycle_low_for_shuffled():
    rng = np.random.default_rng(4)
    base = np.arange(12)
    recurring = [np.roll(base, k) if k % 2 else base[::-1] for k in range(8)]   # same loop, rotated/flipped
    shuffled = [rng.permutation(12) for _ in range(8)]
    assert order_stability(recurring) > 0.95
    assert order_stability(shuffled) < 0.35


# ── cycle_score: the integrated certifier ─────────────────────────────────────
def _stack_layers(groups_per_layer):
    """Assemble a (n_words, n_layers, d) tensor from a list of per-layer (n_words, d) arrays."""
    return np.stack(groups_per_layer, axis=1)


def test_cycle_score_certifies_a_layer_consistent_circle():
    rng = np.random.default_rng(5)
    d, L, n = 48, 8, 12
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)            # FIXED angle per element ⇒ stable order
    layers_data = [_circle(n, d, rng, noise=0.05, angles=a, B=_plane(d, rng)) for _ in range(L)]
    acts = _stack_layers(layers_data)
    res = cycle_score(acts, np.arange(n), list(range(L)))
    assert res["is_cycle"] and res["stability"] > 0.8 and res["n_active"] >= 3


def test_cycle_score_rejects_a_per_layer_blob():
    rng = np.random.default_rng(6)
    d, L, n = 48, 8, 12
    acts = _stack_layers([rng.standard_normal((n, d)) for _ in range(L)])   # independent blob each layer
    res = cycle_score(acts, np.arange(n), list(range(L)))
    assert not res["is_cycle"]                                  # flows incoherently and the order reshuffles
