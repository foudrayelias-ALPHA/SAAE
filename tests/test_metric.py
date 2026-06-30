"""Test-first coverage for the dilution / capture metrics."""

import numpy as np

from saae.data.generators import build_zoo, sample_manifold
from saae.metric.dilution import effective_rank, support_size, greedy_variance_codes, detect_elbow


def test_detect_elbow_on_concave_curve():
    curve = np.array([0.55, 0.84, 0.93, 0.96, 0.975, 0.985, 0.99])
    k = detect_elbow(curve)
    assert 0 <= k < len(curve)         # exercises the >2-length elbow path (numpy-2 cross fix)


def test_effective_rank_circle_is_two():
    out = sample_manifold(build_zoo()["circle"], 4000, 32, np.random.default_rng(0), noise_std=0.0)
    assert abs(effective_rank(out["X"]) - 2.0) < 0.1


def test_effective_rank_isotropic_is_near_full():
    X = np.random.default_rng(1).standard_normal((4000, 8))
    assert effective_rank(X) > 7.0


def test_support_size_counts_broadly_active_latents():
    Z = np.zeros((1000, 5))
    Z[:, 0] = 1.0          # fires everywhere
    Z[:600, 1] = 0.5       # fires on 60%
    Z[:50, 2] = 1.0        # fires on 5% -> below 10% threshold
    assert support_size(Z, min_frac=0.10) == 2


def test_greedy_codes_captures_2d_circle_in_two_atoms():
    rng = np.random.default_rng(2)
    th = rng.uniform(0, 2 * np.pi, 3000)
    u = np.stack([np.cos(th), np.sin(th)], axis=1)             # (n, 2) "codes"
    V = np.linalg.qr(rng.standard_normal((16, 2)))[0]          # (16, 2) orthonormal
    X = u @ V.T
    _, curve, elbow = greedy_variance_codes(X, u, V.T)
    assert curve[-1] > 0.99 and elbow == 2
