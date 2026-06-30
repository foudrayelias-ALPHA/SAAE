"""Test-first coverage for the 0b model + transport loss (novel math)."""

import numpy as np
import torch

from saae.data.generators import build_zoo
from saae.model import SparseAtlasAE, TypedCircleChart
from saae.loss import transport_loss, LossWeights


def test_circle_flow_matches_numpy_generator():
    """The chart's torch flow == the data generator's numpy flow (cross-implementation check)."""
    m = build_zoo()["circle"]
    ch = TypedCircleChart(64)
    rng = np.random.default_rng(0)
    z = rng.standard_normal((32, 2))
    a = rng.uniform(-1.0, 1.0, size=32)
    with torch.no_grad():
        torch_out = ch.flow(torch.tensor(z), torch.tensor(a)).numpy()   # flow_scale=1 at init
    np_out = m.flow(z, a)
    assert np.allclose(torch_out, np_out, atol=1e-6)


def test_subspace_is_orthonormal():
    ch = TypedCircleChart(16)
    assert torch.allclose(ch.V.T @ ch.V, torch.eye(2), atol=1e-5)   # Vᵀ V = I_k


def test_projection_then_decode_is_orthogonal_projection():
    """With Q=0, b=0: decode(project(x)) = V Vᵀ x (orthogonal projection onto the chart subspace)."""
    ch = TypedCircleChart(16)
    with torch.no_grad():
        ch.Q.zero_(); ch.b.zero_()
    x = torch.randn(10, 16)
    z = ch.project(x)
    assert z.shape == (10, 2)
    assert torch.allclose(ch.decode(z), x @ ch.V @ ch.V.T, atol=1e-5)


def test_decoder_uses_only_symmetric_part_of_Q():
    ch = TypedCircleChart(4)
    with torch.no_grad():
        ch.Q.copy_(torch.randn(4, 2, 2)); ch.b.zero_()
    z = torch.randn(7, 2)
    Qs = 0.5 * (ch.Q + ch.Q.transpose(-1, -2))
    expected = z @ ch.V.T + torch.einsum("nk,dkj,nj->nd", z, Qs, z)
    assert torch.allclose(ch.decode(z), expected, atol=1e-5)


def test_atlas_forward_single_chart():
    model = SparseAtlasAE(64, [TypedCircleChart(64)], topk=1)
    x = torch.randn(16, 64)
    x_hat, zs, gates = model(x)
    assert x_hat.shape == (16, 64)
    assert zs[0].shape == (16, 2)
    assert gates.shape == (16, 1)
    assert (gates >= 0).all() and (gates <= 1).all()


def test_transport_loss_is_scalar_and_backprops():
    model = SparseAtlasAE(64, [TypedCircleChart(64)], topk=1)
    x, xp = torch.randn(8, 64), torch.randn(8, 64)
    a = torch.randn(8)
    c = torch.zeros(8, dtype=torch.long)
    total, parts = transport_loss(model, x, xp, a, c, LossWeights())
    assert total.ndim == 0
    total.backward()
    grad_seen = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert grad_seen


def test_loss_terms_vanish_for_identical_pair_zero_action():
    """x'==x and a==0 ⇒ equivariance, binding, isometry, factoriality all zero."""
    model = SparseAtlasAE(64, [TypedCircleChart(64)], topk=1)
    x = torch.randn(8, 64)
    a = torch.zeros(8)
    c = torch.zeros(8, dtype=torch.long)
    _, parts = transport_loss(model, x, x, a, c, LossWeights())
    assert parts["equiv"].item() < 1e-10
    assert parts["binding"].item() < 1e-10
    assert parts["iso"].item() < 1e-10
    assert parts["fact"].item() < 1e-10     # single chart: no "other" charts
