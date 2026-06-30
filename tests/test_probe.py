"""Modell's Manifold Probe — validated against ground truth on a synthetic circle in superposition.

Before trusting the probe on real Llama-2-7b activations, it must recover a manifold we control: a
labelled circle additively superposed with distractor circles in a high-dim space.  Success = the two
circle features are recovered (high test R²), the read-out angle locks to the true label, and the
recovered manifold is a closed circle (not collapsed).
"""

import numpy as np

from saae.data.generators import random_orthonormal
from saae.probe import ManifoldProbe, fourier_basis


def _circle_in_superposition(n, p, rng, n_distractors=2, noise=0.05):
    """A labelled circle (angle z) plus independent distractor circles, in orthogonal subspaces of R^p."""
    Q = random_orthonormal(2 * (1 + n_distractors), p, rng)        # mutually orthogonal 2-blocks
    z = rng.uniform(0, 2 * np.pi, n)
    X = np.stack([np.cos(z), np.sin(z)], 1) @ Q[:, :2].T
    for j in range(n_distractors):
        zj = rng.uniform(0, 2 * np.pi, n)
        X += np.stack([np.cos(zj), np.sin(zj)], 1) @ Q[:, 2 * (j + 1):2 * (j + 2)].T
    return X + noise * rng.standard_normal((n, p)), z


def _circular_lock(a, b):
    return max(abs(np.mean(np.exp(1j * (a - b)))), abs(np.mean(np.exp(1j * (a + b)))))  # up to rot/reflection


def test_probe_recovers_circle_in_superposition():
    rng = np.random.default_rng(0)
    X, z = _circle_in_superposition(6000, 64, rng, n_distractors=2)
    ntr = 4000
    H, S = fourier_basis(z, n_harmonics=4)
    probe = ManifoldProbe(d=2, lam_w=1.0, lam_f=1e-2).fit(X[:ntr], H[:ntr], S)

    r2 = probe.feature_r2(X[ntr:], H[ntr:])
    assert r2[0] > 0.9 and r2[1] > 0.9                             # both circle features linearly represented

    g = probe.readout(X[ntr:])                                     # recovered manifold coords from activations
    ang = np.arctan2(g[:, 1], g[:, 0])
    assert _circular_lock(ang, z[ntr:]) > 0.9                      # read-out angle = true label (up to gauge)
    r = np.linalg.norm(g, axis=1)
    assert r.std() / r.mean() < 0.2                                # a circle, not a collapsed/degenerate blob


def test_probe_picks_smooth_circle_over_higher_harmonics():
    # the two recovered features should be the k=1 (smoothest) harmonics, not higher-frequency ones
    rng = np.random.default_rng(1)
    X, z = _circle_in_superposition(6000, 64, rng, n_distractors=1, noise=0.03)
    H, S = fourier_basis(z, n_harmonics=5)
    probe = ManifoldProbe(d=2, lam_w=1.0, lam_f=1e-2).fit(X, H, S)
    feats = probe.features(H)                                      # (n, 2)
    # each recovered feature, as a function of z, should complete exactly one period (winding ±1)
    for k in range(2):
        order = np.argsort(z)
        phase = np.unwrap(np.arctan2(feats[order, 1 - k], feats[order, k]))
        assert abs(abs(phase[-1] - phase[0]) - 2 * np.pi) < 1.0    # one cycle ⇒ fundamental harmonic
