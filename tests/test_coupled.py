"""Coverage for the coupled-circles data (reframed milestone): orthogonal factors + the regimes."""

import numpy as np

from saae.data.superposition import make_coupled_circles
from saae.glue.bundle import factor_coords


def _circular_lock(a, b):
    """Resultant length of (a−b): 1 if phase-locked, 0 if unrelated."""
    return float(np.abs(np.mean(np.exp(1j * (a - b)))))


def test_factor_subspaces_are_orthonormal_and_mutually_orthogonal():
    rng = np.random.default_rng(0)
    out = make_coupled_circles(64, 2000, rng, "independent")
    Va, Vb = out["Va"], out["Vb"]
    assert np.allclose(Va.T @ Va, np.eye(2), atol=1e-10)
    assert np.allclose(Vb.T @ Vb, np.eye(2), atol=1e-10)
    assert np.allclose(Va.T @ Vb, 0.0, atol=1e-10)           # no cross-talk by construction


def test_independent_recovers_angle_without_phase_lock():
    rng = np.random.default_rng(1)
    out = make_coupled_circles(64, 4000, rng, "independent")
    Pa = factor_coords(out["X"], out["Va"])                  # blind to B
    thetaA_rec = np.arctan2(Pa[:, 1], Pa[:, 0]) % (2 * np.pi)
    assert _circular_lock(thetaA_rec, out["thetaA"]) > 0.99  # A recovered cleanly
    assert _circular_lock(out["thetaA"], out["thetaB"]) < 0.1  # A, B independent


def test_winding_locks_thetaB_to_n_thetaA():
    rng = np.random.default_rng(2)
    for n in (1, 2, 3):
        out = make_coupled_circles(64, 4000, rng, "winding", winding=n)
        Pb = factor_coords(out["X"], out["Vb"])
        thetaB_rec = np.arctan2(Pb[:, 1], Pb[:, 0])
        assert _circular_lock(thetaB_rec, n * out["thetaA"]) > 0.99   # θ_B = n·θ_A
