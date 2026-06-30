"""SparseAtlasAE: per-chart projection encoders + a gate router over the chart bank."""

from __future__ import annotations

import torch
import torch.nn as nn


def batchtopk_gates(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Per-sample top-k charts; gate = sigmoid(logit) for the selected charts, 0 otherwise.

    (BatchTopK-over-charts; for a single-chart bank this is just sigmoid(logit).)
    """
    vals = torch.sigmoid(logits)
    if logits.shape[1] <= k:
        return vals
    _, idx = vals.topk(k, dim=1)
    mask = torch.zeros_like(vals).scatter(1, idx, 1.0)
    return vals * mask


class SparseAtlasAE(nn.Module):
    """Encoder = each chart's orthogonal projection; router = a gate head over the bank."""

    def __init__(self, d: int, charts: list, topk: int = 1):
        super().__init__()
        self.d = d
        self.topk = topk
        self.charts = nn.ModuleList(charts)
        # Router tied to each chart's OWN activation magnitude ‖z_i‖ — a chart fires when the
        # input has energy in its subspace — with a learnable per-chart scale + bias.  (A free
        # gate head over x has nothing to anchor to and lets charts collapse/duplicate.)
        self.gate_scale = nn.Parameter(torch.ones(len(charts)))
        self.gate_bias = nn.Parameter(torch.zeros(len(charts)))

    def encode(self, x: torch.Tensor):
        zs = [chart.encode(x) for chart in self.charts]      # typed → projection; generic → MLP
        z_norm = torch.stack([z.norm(dim=1) for z in zs], dim=1)        # (n, M)
        gates = batchtopk_gates(self.gate_scale * z_norm + self.gate_bias, self.topk)
        return zs, gates

    def decode(self, zs, gates: torch.Tensor) -> torch.Tensor:
        # Selected charts contribute at FULL strength (binary selection); the soft gate
        # carries the routing gradient via a straight-through estimator (BatchTopK-style),
        # so the chart's magnitude lives in its coordinate z_i, not in the gate scalar.
        mask = (gates > 0).to(gates.dtype)
        sel = gates + (mask - gates).detach()
        x_hat = zs[0].new_zeros(zs[0].shape[0], self.d)
        for i, chart in enumerate(self.charts):
            x_hat = x_hat + sel[:, i : i + 1] * chart.decode(zs[i])
        return x_hat

    def forward(self, x: torch.Tensor):
        zs, gates = self.encode(x)
        return self.decode(zs, gates), zs, gates
