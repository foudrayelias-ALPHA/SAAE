"""Milestone 2: concept nerve from sparse co-firing → compositional-topology signatures.

End-to-end on sampled, embedded data: build the nerve (detect coupled pairs, estimate O(2)
transports), assemble the connection sheaf, read (H⁰,H¹).  The four signatures —
tree (2,0), consistent cycle (2,2), rotation-frustrated (0,0), reflection-frustrated (1,1) —
are the ≥3-concept lift of M1's cylinder/Möbius.
"""

import numpy as np

from saae.data.superposition import make_coactivation_data
from saae.glue import coactivation_nerve, connection_sheaf


def _signature(couplings, n_concepts=3, seed=0):
    rng = np.random.default_rng(seed)
    out = make_coactivation_data(n_concepts, 64, 30000, rng, couplings)
    edges, transports = coactivation_nerve(out["X"], out["Vs"], out["active"])
    return connection_sheaf(n_concepts, edges, transports).cohomology(rtol=1e-2)


def test_sparse_co_firing_activates_exactly_one_pair():
    rng = np.random.default_rng(0)
    out = make_coactivation_data(3, 64, 5000, rng, [(0, 1, 1, 0.5), (1, 2, 1, -0.8), (2, 0, 1, 0.3)])
    assert (out["active"].sum(1) == 2).all()                    # never globally pinned


def test_nerve_detects_only_the_coupled_pairs():
    rng = np.random.default_rng(1)
    out = make_coactivation_data(3, 64, 9000, rng, [(0, 1, 1, 0.5), (1, 2, 1, -0.8)])
    edges, _ = coactivation_nerve(out["X"], out["Vs"], out["active"])
    assert set(edges) == {(0, 1), (1, 2)}


def test_transport_det_tracks_reflection_coupling():
    rng = np.random.default_rng(2)
    out = make_coactivation_data(2, 64, 9000, rng, [(0, 1, -1, 0.4)])   # s = −1 ⇒ reflection
    _, transports = coactivation_nerve(out["X"], out["Vs"], out["active"])
    assert np.linalg.det(transports[0]) < 0


# ── the four compositional signatures, recovered from data ────────────────────
def test_tree_is_two_zero():
    assert _signature([(0, 1, 1, 0.5), (1, 2, 1, -0.8)]) == (2, 0)


def test_consistent_cycle_is_two_two():
    assert _signature([(0, 1, 1, 0.6), (1, 2, 1, -1.3), (2, 0, 1, 0.7)]) == (2, 2)  # offsets close


def test_rotation_frustrated_is_zero_zero():
    assert _signature([(0, 1, 1, 0.6), (1, 2, 1, -1.3), (2, 0, 1, 2.2)]) == (0, 0)  # defect 1.5


def test_reflection_frustrated_is_one_one():
    assert _signature([(0, 1, -1, 0.6), (1, 2, 1, -1.3), (2, 0, 1, 0.7)]) == (1, 1)  # odd reflection
