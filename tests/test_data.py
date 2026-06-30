"""Test-first coverage for the 0a synthetic-zoo math (flows, embedding, topology)."""

import numpy as np
import pytest

from saae.data.generators import (
    build_zoo,
    sample_manifold,
    rms_normalize,
    random_orthonormal,
)
from saae.data.transport import make_sweep_pairs, fiber_orientation_holonomy

ZOO = build_zoo()


def rng(seed=0):
    return np.random.default_rng(seed)


# ── the generator/flow identity: advancing θ == applying exp(a·G)·z + a·b ──────
@pytest.mark.parametrize("name", ["segment", "circle", "helix", "torus", "sphere", "paraboloid"])
def test_flow_equivariance_identity(name):
    m = ZOO[name]
    r = rng(1)
    theta = m.sample_theta(200, r)
    a = r.uniform(-0.7, 0.7, size=200)
    theta2 = theta.copy()
    theta2[:, m.drive_coord] += a
    lhs = m.immerse(theta2)
    rhs = m.flow(m.immerse(theta), a)
    assert np.allclose(lhs, rhs, atol=1e-10)


def test_flow_scalar_fast_path_matches_loop():
    m = ZOO["circle"]
    z = m.immerse(m.sample_theta(64, rng(7)))
    a = 0.3
    fast = m.flow(z, a)
    loop = m.flow(z, np.full(z.shape[0], a))
    assert np.allclose(fast, loop, atol=1e-12)


def test_rotation_generators_are_skew():
    for name in ["circle", "helix", "torus", "sphere"]:
        G = ZOO[name].G
        assert np.allclose(G, -G.T)        # skew-symmetric ⇒ exp(aG) ∈ SO(embed)


def test_no_flow_charts_raise():
    for name in ["swiss_roll", "mobius", "cylinder"]:
        assert not ZOO[name].has_flow
        with pytest.raises(ValueError):
            ZOO[name].flow(np.zeros((2, 3)), 0.1)


# ── embedding pipeline ────────────────────────────────────────────────────────
def test_orthonormal_embedding_preserves_norm():
    r = rng(2)
    V = random_orthonormal(3, 64, r)
    assert np.allclose(V.T @ V, np.eye(3), atol=1e-10)     # orthonormal columns
    p = r.standard_normal((50, 3))
    assert np.allclose(np.linalg.norm(p @ V.T, axis=1),
                       np.linalg.norm(p, axis=1), atol=1e-10)


def test_rms_normalize_unit_scale_zero_mean():
    P = rng(3).standard_normal((1000, 4)) * 5.0 + 7.0
    Pn, mu, sigma = rms_normalize(P)
    assert np.allclose(Pn.mean(axis=0), 0.0, atol=1e-10)
    rms = np.sqrt((Pn ** 2).sum(axis=1).mean())
    assert abs(rms - 1.0) < 1e-6


@pytest.mark.parametrize("name", list(ZOO))
def test_sample_manifold_shapes(name):
    d = 64
    out = sample_manifold(ZOO[name], 128, d, rng(4))
    assert out["X"].shape == (128, d)
    assert out["theta"].shape[0] == 128
    assert out["clean"].shape == (128, ZOO[name].embed_dim)


# ── transport sweeps ──────────────────────────────────────────────────────────
def test_sweep_pair_flow_consistency():
    m = ZOO["circle"]
    out = make_sweep_pairs(m, 256, 64, rng(5), a_max=0.5, noise_std=0.0)
    assert out["X"].shape == out["Xp"].shape == (256, 64)
    assert np.allclose(out["clean_p"], m.flow(out["clean"], out["a"]), atol=1e-10)


def test_sweep_requires_flow():
    with pytest.raises(ValueError):
        make_sweep_pairs(ZOO["mobius"], 8, 64, rng(0))


# ── topology: Möbius vs cylinder fiber holonomy ───────────────────────────────
def test_mobius_vs_cylinder_holonomy():
    assert fiber_orientation_holonomy(twist=True) == -1.0     # Möbius: fiber flips
    assert fiber_orientation_holonomy(twist=False) == +1.0    # cylinder: fiber returns
