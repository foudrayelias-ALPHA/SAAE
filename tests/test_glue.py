"""Test-first coverage for the cellular-sheaf cohomology (the 0d novel math)."""

import numpy as np

from saae.glue.sheaf import (
    constant_sheaf, line_bundle_cycle, cycle_sheaf_from_signs, holonomy,
    procrustes_orientation, frame_holonomy, connection_sheaf,
)


def _rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


_REFL = np.diag([1.0, -1.0])                                  # a reflection (det −1, fixes e₁)


def test_cycle_sheaf_from_signs_tracks_holonomy():
    assert cycle_sheaf_from_signs([1, 1, 1]).cohomology() == (1, 1)     # orientable
    assert cycle_sheaf_from_signs([1, -1, 1]).cohomology() == (0, 0)    # odd flips → twist
    assert cycle_sheaf_from_signs([-1, -1, 1]).cohomology() == (1, 1)   # even flips → orientable


def test_procrustes_orientation_detects_rotation_vs_reflection():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((60, 2))
    rot = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    assert procrustes_orientation(z, z @ rot.T) == 1.0                  # rotation → +1
    assert procrustes_orientation(z, z @ np.diag([1.0, -1.0])) == -1.0  # reflection → −1


def graph_laplacian(n, edges):
    A = np.zeros((n, n))
    for u, v in edges:
        A[u, v] = A[v, u] = 1.0
    return np.diag(A.sum(1)) - A


def test_constant_sheaf_equals_graph_laplacian():
    n, edges = 5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 3)]
    L = constant_sheaf(n, edges, dim=1).laplacian()
    assert np.allclose(L, graph_laplacian(n, edges))


def test_constant_sheaf_dim2_is_block_graph_laplacian():
    n, edges = 4, [(0, 1), (1, 2), (2, 3), (3, 0)]
    L = constant_sheaf(n, edges, dim=2).laplacian()
    assert np.allclose(L, np.kron(graph_laplacian(n, edges), np.eye(2)))


def test_cylinder_cohomology_is_1_1():
    s = line_bundle_cycle(6, twist=False)
    assert s.cohomology() == (1, 1)
    assert abs(s.spectral_gap()) < 1e-9        # zero eigenvalue ⇒ a global section exists
    assert holonomy(s) == 1.0


def test_mobius_cohomology_is_0_0():
    s = line_bundle_cycle(6, twist=True)
    assert s.cohomology() == (0, 0)
    assert s.spectral_gap() > 1e-6             # no global section ⇒ strictly positive spectrum
    assert holonomy(s) == -1.0


def test_mobius_vs_cylinder_separated_for_various_cycle_lengths():
    for n in [3, 4, 5, 8, 13]:
        assert line_bundle_cycle(n, twist=False).cohomology() == (1, 1)
        assert line_bundle_cycle(n, twist=True).cohomology() == (0, 0)


def test_coboundary_shape_and_constant_section_in_kernel():
    s = line_bundle_cycle(5, twist=False)
    d = s.coboundary()
    assert d.shape == (5, 5)                    # 5 edges×1, 5 vertices×1
    assert np.allclose(d @ np.ones(5), 0)       # the constant cochain is a global section


def test_trivial_O2_bundle_on_cycle_has_two_sections():
    edges = [(i, (i + 1) % 6) for i in range(6)]
    assert constant_sheaf(6, edges, dim=2).cohomology() == (2, 2)


def test_frame_holonomy_constant_returns_plus_one():
    assert frame_holonomy(np.tile([1.0, 0.0], (20, 1))) == 1.0


def test_frame_holonomy_half_turn_is_minus_one():
    ang = np.linspace(0.0, np.pi, 20)                    # fiber rotates a half-turn around the loop
    assert frame_holonomy(np.column_stack([np.cos(ang), np.sin(ang)])) == -1.0


def test_frame_holonomy_full_turn_is_plus_one():
    ang = np.linspace(0.0, 2 * np.pi, 40)                # full turn ⇒ orientable
    assert frame_holonomy(np.column_stack([np.cos(ang), np.sin(ang)])) == 1.0


def test_frame_holonomy_robust_to_sign_noise():
    F = np.tile([1.0, 0.0], (20, 1))
    F[5] *= -1; F[12] *= -1                              # spurious sign flips, no net rotation
    assert frame_holonomy(F) == 1.0                      # continuity transport corrects them


# ── connection_sheaf: the ≥3-concept compositional signatures (Milestone 2 core) ─────
_TRI = [(0, 1), (1, 2), (2, 0)]
_I = np.eye(2)


def test_connection_sheaf_tree_has_no_cycle():
    assert connection_sheaf(3, [(0, 1), (1, 2)], [_I, _I]).cohomology() == (2, 0)


def test_connection_sheaf_consistent_cycle_keeps_global_section():
    # rotations whose offsets close (a + b − (a+b) = 0) ⇒ trivial holonomy
    a, b = 0.6, -1.3
    assert connection_sheaf(3, _TRI, [_rot(a), _rot(b), _rot(-(a + b))]).cohomology() == (2, 2)


def test_connection_sheaf_rotation_frustration_kills_section():
    assert connection_sheaf(3, _TRI, [_I, _I, _rot(1.5)]).cohomology() == (0, 0)   # SO(2) defect


def test_connection_sheaf_reflection_frustration_is_one_one():
    assert connection_sheaf(3, _TRI, [_I, _I, _REFL]).cohomology() == (1, 1)        # non-orientable


def test_connection_sheaf_even_reflections_are_orientable():
    assert connection_sheaf(3, _TRI, [_REFL, _REFL, _I]).cohomology() == (2, 2)     # two flips cancel


def test_connection_sheaf_signature_robust_to_measurement_noise():
    rng = np.random.default_rng(0)
    noisy = [_rot(0.6), _rot(-1.3), _rot(0.7)]                                      # 0.6−1.3+0.7 = 0
    noisy = [g @ _rot(1e-4 * rng.standard_normal()) for g in noisy]                # jittered transports
    assert connection_sheaf(3, _TRI, noisy).cohomology(rtol=1e-2) == (2, 2)        # tol recovers it
