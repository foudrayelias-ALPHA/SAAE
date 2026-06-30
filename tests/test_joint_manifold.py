"""Milestone 2-geometric: three concepts as one joint manifold over a T² base.

Strictly union-of-manifolds (dense sampling, no atoms).  Checks recovery of the three concept
coordinates, the compositional winding relation, and the per-base-loop holonomy lattice that
classifies the joint manifold (T³ / sub-torus / mixed-orientability 3-manifolds).
"""

import numpy as np

from saae.data.superposition import make_joint_manifold
from saae.glue import factor_coords, fiber_dimension, base_loop_holonomy


def _angle(P):
    return np.arctan2(P[:, 1], P[:, 0]) % (2 * np.pi)


def _lock(a, b):
    return float(np.abs(np.mean(np.exp(1j * (a - b)))))


def _angles(out):
    return (_angle(factor_coords(out["X"], out["VA"])),
            _angle(factor_coords(out["X"], out["VB"])),
            factor_coords(out["X"], out["VC"]))


def _read(out, hw=np.pi / 8):
    """(fiber-dim of C, holonomy around loop A, holonomy around loop B) — kind picked by fiber-dim."""
    tA, tB, C = _angles(out)
    cell = (np.abs(np.angle(np.exp(1j * tA))) <= hw) & (np.abs(np.angle(np.exp(1j * tB))) <= hw)
    thetaC = np.arctan2(C[:, 1], C[:, 0])
    fdim = fiber_dimension(thetaC[cell])
    kind = "winding" if fdim == 0 else "orientation"
    holA = base_loop_holonomy(tA, tB, C, kind=kind)
    holB = base_loop_holonomy(tB, tA, C, kind=kind)
    return fdim, holA, holB


# ── recovery + the compositional relation ─────────────────────────────────────
def test_recovers_three_concept_angles():
    rng = np.random.default_rng(0)
    out = make_joint_manifold(64, 8000, rng, "independent")
    tA, tB, C = _angles(out)
    assert _lock(tA, out["thetaA"]) > 0.99 and _lock(tB, out["thetaB"]) > 0.99
    assert _lock(np.arctan2(C[:, 1], C[:, 0]), out["thetaC"]) > 0.99


def test_independent_fiber_is_free():
    rng = np.random.default_rng(1)
    out = make_joint_manifold(64, 8000, rng, "independent")
    assert _lock(out["thetaC"], out["thetaA"]) < 0.1 and _lock(out["thetaC"], out["thetaB"]) < 0.1


def test_winding_locks_C_to_A_plus_B():
    rng = np.random.default_rng(2)
    out = make_joint_manifold(64, 8000, rng, "winding", winding=(1, 1))
    assert _lock(out["thetaC"], out["thetaA"] + out["thetaB"]) > 0.99


# ── the per-base-loop holonomy lattice ────────────────────────────────────────
def test_independent_is_T3():
    assert _read(make_joint_manifold(64, 48000, np.random.default_rng(3), "independent")) == (1, 1.0, 1.0)


def test_winding_reads_compositional_class():
    out = make_joint_manifold(64, 48000, np.random.default_rng(4), "winding", winding=(1, 1))
    assert _read(out) == (0, 1, 1)                                   # C = A + B → winding (1,1)


def test_twist_around_A_only_is_mixed_orientability():
    out = make_joint_manifold(64, 48000, np.random.default_rng(5), "bundle", twist=(1, 0))
    assert _read(out) == (1, -1.0, 1.0)                              # Klein around A, cylinder around B


def test_twist_around_both_loops():
    out = make_joint_manifold(64, 48000, np.random.default_rng(6), "bundle", twist=(1, 1))
    assert _read(out) == (1, -1.0, -1.0)
