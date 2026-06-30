"""Encoder / router: a shared trunk feeding per-chart coordinate heads + gate logits."""

from __future__ import annotations

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, d: int, chart_dims: list[int], hidden: int | None = None):
        super().__init__()
        # hidden=None → linear readout z_i = W_i x (the right "project onto the chart
        # subspace" map for typed charts, where the coordinate is linear in x).
        # hidden=int → GELU MLP trunk, for generic charts (0c+) with nonlinear coords.
        if hidden is None:
            self.trunk: nn.Module = nn.Identity()
            feat = d
        else:
            self.trunk = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
            feat = hidden
        self.coord_heads = nn.ModuleList(nn.Linear(feat, k) for k in chart_dims)
        self.gate_head = nn.Linear(feat, len(chart_dims))

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        zs = [head(h) for head in self.coord_heads]      # list of (n, k_i)
        gate_logits = self.gate_head(h)                  # (n, n_charts)
        return zs, gate_logits
