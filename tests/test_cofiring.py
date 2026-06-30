"""Test-first coverage for co-firing — gluing manifolds where they overlap in activation space.

`projection_strength` must report how strongly a token lands in a manifold's subspace; `cofiring_matrix`
and `cofiring_significance` must flag manifolds that fire *together* across a corpus (above a token-shuffle
null) while leaving independently-firing manifolds at ~0 — so the glue edges come from genuine activation
overlap, not chance.
"""

import numpy as np

from saae.glue.cofiring import (
    projection_strength, manifold_firing, cofiring_matrix, cofiring_significance,
)


def _ortho_rows(d, k, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return Q[:, :k].T                                            # (k, d) orthonormal rows


def test_projection_strength_recovers_in_subspace_magnitude():
    rng = np.random.default_rng(0)
    V = _ortho_rows(32, 2, rng)
    P = rng.standard_normal((50, 2))
    H = P @ V                                                    # lives entirely in the subspace, zero-mean-ish
    s = projection_strength(H, V, center=np.zeros(32))
    assert np.allclose(s, np.linalg.norm(P, axis=1), atol=1e-9)  # strength = magnitude of the in-plane part


def test_projection_strength_ignores_orthogonal_component():
    rng = np.random.default_rng(1)
    Q = _ortho_rows(64, 4, rng)
    Va, Vb = Q[:2], Q[2:]                                        # orthogonal subspaces
    Pa = rng.standard_normal((40, 2))
    H = Pa @ Va + rng.standard_normal((40, 2)) @ Vb             # add an orthogonal-subspace component
    s = projection_strength(H, Va, center=np.zeros(64))
    assert np.allclose(s, np.linalg.norm(Pa, axis=1), atol=1e-9)  # the other manifold doesn't leak in


def test_manifold_firing_is_zscored():
    rng = np.random.default_rng(2)
    V = _ortho_rows(16, 2, rng)
    f = manifold_firing(rng.standard_normal((200, 16)), V)
    assert abs(f.mean()) < 1e-9 and abs(f.std() - 1) < 1e-6


def test_firing_is_norm_invariant_not_confounded_by_token_magnitude():
    """The fix for the universal-co-firing artifact: scaling a token's magnitude must NOT change its firing
    (raw projection magnitude WOULD — a big token projects onto every subspace)."""
    rng = np.random.default_rng(20)
    V = _ortho_rows(32, 2, rng)
    h = V.T @ np.array([1.0, 0.5]) + 0.3 * rng.standard_normal(32)
    frac = lambda x: projection_strength(x[None], V, np.zeros(32))[0] / np.linalg.norm(x)
    assert abs(frac(h) - frac(5.0 * h)) < 1e-9                   # firing fraction is invariant to token norm


def _firing_corpus(rng, n=600):
    """K=3 manifolds: A and B co-fire on a shared subset of tokens; C fires independently."""
    fA = rng.standard_normal(n)
    fB = np.zeros(n)
    shared = rng.random(n) < 0.4                                 # tokens where A and B fire together
    fB[shared] = fA[shared] + 0.3 * rng.standard_normal(shared.sum())
    fB[~shared] = rng.standard_normal((~shared).sum())
    fC = rng.standard_normal(n)                                  # independent
    return np.stack([fA, fB, fC], axis=1)


def test_cofiring_matrix_high_for_cofiring_zero_for_independent():
    rng = np.random.default_rng(3)
    C = cofiring_matrix(_firing_corpus(rng))
    assert C[0, 1] > 0.3                                         # A,B co-fire
    assert abs(C[0, 2]) < 0.15 and abs(C[1, 2]) < 0.15          # C independent of both


def test_cofiring_significance_separates_real_from_chance():
    rng = np.random.default_rng(4)
    obs, z = cofiring_significance(_firing_corpus(rng), np.random.default_rng(5), n_shuffle=200)
    assert z[0, 1] > 4                                           # the genuine co-firing pair is many sigma up
    assert abs(z[0, 2]) < 3 and abs(z[1, 2]) < 3                # independent pairs sit in the null
