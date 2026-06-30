"""Test-first coverage for the base-cover bundle primitives (the joint-topology novel math).

These are the new pieces beyond 0d/0e: recover a factor's coordinate from superposition,
measure a fiber's circular concentration (→ fiber dimension), extract the O(2) transition
between two fiber states, and accumulate the SO(2) holonomy around the base loop into a
winding number.  Together with the (reused) sheaf cohomology they classify the joint topology
of two glued circles: torus (product) vs (1,n) winding vs twisted.
"""

import numpy as np

from saae.glue.bundle import (
    factor_coords, circular_mean_resultant, circular_factorization, fiber_dimension,
    o2_transition, loop_holonomy, base_arcs,
    fit_plane_frame, plane_frame_holonomy,
)


def _orthonormal_block(d, k, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return Q


# ── factor_coords: invert a known orthonormal embedding ───────────────────────
def test_factor_coords_inverts_orthonormal_embedding():
    rng = np.random.default_rng(0)
    V = _orthonormal_block(32, 2, rng)                       # (d, 2) orthonormal columns
    P = rng.standard_normal((50, 2))
    X = P @ V.T                                              # embed
    assert np.allclose(factor_coords(X, V), P, atol=1e-10)   # X @ V recovers P exactly


def test_factor_coords_ignores_orthogonal_other_factor():
    rng = np.random.default_rng(1)
    Q = _orthonormal_block(64, 4, rng)
    Va, Vb = Q[:, :2], Q[:, 2:]                              # mutually orthogonal blocks
    Pa, Pb = rng.standard_normal((40, 2)), rng.standard_normal((40, 2))
    X = Pa @ Va.T + Pb @ Vb.T                                # superposition
    assert np.allclose(factor_coords(X, Va), Pa, atol=1e-10)  # the other factor is invisible


# ── circular_mean_resultant / fiber_dimension ─────────────────────────────────
def test_resultant_high_for_concentrated_low_for_uniform():
    rng = np.random.default_rng(2)
    concentrated = 0.05 * rng.standard_normal(500) + 1.0
    _, r_hi = circular_mean_resultant(concentrated)
    uniform = rng.uniform(0, 2 * np.pi, 5000)
    _, r_lo = circular_mean_resultant(uniform)
    assert r_hi > 0.9 and r_lo < 0.1


def test_mean_angle_recovered_for_concentrated():
    rng = np.random.default_rng(3)
    ang = 0.02 * rng.standard_normal(2000) + 2.0
    mean, _ = circular_mean_resultant(ang)
    assert abs(mean - 2.0) < 0.05


def test_fiber_dimension_zero_for_point_one_for_circle():
    rng = np.random.default_rng(4)
    assert fiber_dimension(0.05 * rng.standard_normal(500) + 1.0) == 0   # determined → 0-dim
    assert fiber_dimension(rng.uniform(0, 2 * np.pi, 5000)) == 1         # free → 1-dim


# ── circular_factorization: the product-torus test ────────────────────────────
def test_factorization_one_when_label_determines_angle_zero_when_irrelevant():
    rng = np.random.default_rng(20)
    m = np.repeat(np.arange(12), 7)                          # month label of each of the 84 (m,d) cells
    d = np.tile(np.arange(7), 12)                            # day label
    theta_M = (2 * np.pi * m / 12) + 0.03 * rng.standard_normal(84)   # month-angle: set by month, not day
    assert circular_factorization(theta_M, m) > 0.95         # month explains the month-angle
    assert circular_factorization(theta_M, d) < 0.15         # day is irrelevant to it (product torus)


def test_factorization_detects_entanglement():
    rng = np.random.default_rng(21)
    m = np.repeat(np.arange(12), 7); d = np.tile(np.arange(7), 12)
    theta = (2 * np.pi * m / 12) + (2 * np.pi * d / 7) + 0.03 * rng.standard_normal(84)   # depends on BOTH
    assert circular_factorization(theta, m) < 0.9            # neither label alone determines it …
    assert circular_factorization(theta, d) < 0.9            # … the cycles are entangled, not a clean T²


# ── o2_transition: rotation (det +1) vs reflection (det −1) + angle ────────────
def test_o2_transition_recovers_rotation_angle_and_orientation():
    rng = np.random.default_rng(5)
    z = rng.standard_normal((80, 2))
    th = 0.7
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    R = o2_transition(z, z @ rot.T)
    assert np.linalg.det(R) > 0                                          # rotation → +1
    assert abs(abs(np.arctan2(R[1, 0], R[0, 0])) - th) < 1e-6            # angle magnitude recovered


def test_o2_transition_detects_reflection():
    rng = np.random.default_rng(6)
    z = rng.standard_normal((80, 2))
    R = o2_transition(z, z @ np.diag([1.0, -1.0]))
    assert np.linalg.det(R) < 0                                          # reflection → −1


# ── loop_holonomy: winding number from per-arc representative phases ───────────
def test_loop_holonomy_recovers_winding_number():
    K = 16
    for n in (0, 1, 2, 3, -1, -2):                                       # K = 16 > 2|n| (Nyquist)
        ang = [(2 * np.pi * n * i / K) % (2 * np.pi) for i in range(K)]
        assert loop_holonomy(ang)["winding"] == n


def test_loop_holonomy_total_angle_is_2pi_times_winding():
    K = 24
    ang = [(2 * np.pi * 2 * i / K) % (2 * np.pi) for i in range(K)]
    assert abs(loop_holonomy(ang)["total_angle"] - 2 * 2 * np.pi) < 1e-9


# ── base_arcs: cyclic cover of the base circle ────────────────────────────────
def test_base_arcs_partitions_all_samples_into_K_arcs():
    rng = np.random.default_rng(7)
    ang = rng.uniform(0, 2 * np.pi, 4000)
    K = 12
    idx = base_arcs(ang, K)
    assert idx.shape == ang.shape
    assert idx.min() >= 0 and idx.max() < K
    assert len(set(idx.tolist())) == K                                  # every arc populated


# ── fit_plane_frame / plane_frame_holonomy: the circle-fiber twist (Klein bottle) ─────
def test_fit_plane_frame_recovers_the_plane():
    rng = np.random.default_rng(8)
    B = _orthonormal_block(10, 2, rng)                                   # true plane basis (d, 2)
    pts = rng.standard_normal((200, 2)) @ B.T                            # points in that plane
    F = fit_plane_frame(pts)
    assert np.allclose(F @ F.T, B @ B.T, atol=1e-8)                      # same plane (projector), gauge aside


def _klein_frames(K):
    """Analytic per-arc fiber frames of the Klein bottle: the 2nd axis half-turns around the loop."""
    frames = []
    for i in range(K):
        h = np.pi * i / K                                               # φ/2 for φ = 2πi/K
        u1, u2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, np.cos(h), np.sin(h)])
        frames.append(np.stack([u1, u2], axis=1))                       # (3, 2)
    return frames


def test_plane_frame_holonomy_torus_plus_one_klein_minus_one():
    K = 12
    torus = [np.eye(3)[:, :2] for _ in range(K)]                        # constant fiber plane
    assert plane_frame_holonomy(torus) == 1.0
    assert plane_frame_holonomy(_klein_frames(K)) == -1.0              # reflection monodromy


def test_plane_frame_holonomy_invariant_to_per_arc_gauge():
    rng = np.random.default_rng(9)
    gauged = []
    for F in _klein_frames(16):
        th, flip = rng.uniform(0, 2 * np.pi), rng.choice([1.0, -1.0])
        G = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([1.0, flip])
        gauged.append(F @ G)                                           # arbitrary per-arc O(2) gauge
    assert plane_frame_holonomy(gauged) == -1.0                        # product is unchanged
