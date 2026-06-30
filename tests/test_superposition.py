"""Tests for the additive-superposition data generator."""

import numpy as np

from saae.data.superposition import make_bank, make_superposition_pairs


def test_superposition_shapes_and_active_count():
    rng = np.random.default_rng(0)
    bank = make_bank(["circle"] * 4, 32, rng)
    p = make_superposition_pairs(bank, 200, rng, n_active=2, noise_std=0.0)
    assert p["X"].shape == (200, 32) and p["Xp"].shape == (200, 32)
    assert p["active"].sum(1).tolist() == [2] * 200            # exactly n_active per sample
    assert all(p["active"][i, p["c"][i]] for i in range(200))  # the driven chart is active


def test_superposition_pair_differs_only_by_driven_chart():
    rng = np.random.default_rng(1)
    bank = make_bank(["circle"] * 3, 32, rng)
    p = make_superposition_pairs(bank, 100, rng, n_active=2, a_max=0.4, noise_std=0.0)
    assert not np.allclose(p["X"], p["Xp"])                    # transport moved something
    # a sample whose driven chart sat at a=0 region still changes a little, but globally x≠x'
    assert (np.linalg.norm(p["X"] - p["Xp"], axis=1) > 0).mean() > 0.95
