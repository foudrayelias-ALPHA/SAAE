"""Test-first coverage for the generic (learned-generator) chart."""

import torch

from saae.model import SparseAtlasAE, GenericChart
from saae.loss import transport_loss, LossWeights


def test_generic_encode_and_flow_shapes():
    ch = GenericChart(32, k=3)
    x = torch.randn(10, 32)
    z = ch.encode(x)
    assert z.shape == (10, 3)
    out = ch.flow(z, torch.randn(10))
    assert out.shape == (10, 3)


def test_generator_penalty_zero_for_skew_positive_for_symmetric():
    ch = GenericChart(16, k=2)
    with torch.no_grad():
        ch.G.copy_(torch.tensor([[0.0, -1.0], [1.0, 0.0]]))   # pure rotation (skew)
    assert ch.generator_penalty().item() < 1e-8
    with torch.no_grad():
        ch.G.copy_(torch.tensor([[1.0, 0.0], [0.0, 2.0]]))    # symmetric (unstable)
    assert ch.generator_penalty().item() > 1.0


def test_generic_flow_with_skew_G_preserves_norm():
    ch = GenericChart(8, k=2)
    with torch.no_grad():
        ch.G.copy_(torch.tensor([[0.0, -1.0], [1.0, 0.0]]))
    z = torch.randn(20, 2)
    out = ch.flow(z, torch.full((20,), 0.5))                  # exp(a·skew) is a rotation
    assert torch.allclose(out.norm(dim=1), z.norm(dim=1), atol=1e-5)


def test_atlas_with_generic_chart_backprops_to_G():
    model = SparseAtlasAE(64, [GenericChart(64, 2)], topk=1)
    x, xp = torch.randn(8, 64), torch.randn(8, 64)
    a = torch.randn(8)
    c = torch.zeros(8, dtype=torch.long)
    total, parts = transport_loss(model, x, xp, a, c, LossWeights())
    total.backward()
    assert model.charts[0].G.grad is not None and model.charts[0].G.grad.abs().sum() > 0
    assert "gen" in parts
