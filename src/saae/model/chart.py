"""Charts: a weight-tied immersion g_i: R^k → R^d plus a one-parameter flow.

The encoder is the orthogonal **projection onto the chart subspace** (brief §3:
"project x onto the chart's subspace"): ``z = Vᵀ(x − b)`` with ``V`` having
orthonormal columns (a point on the Stiefel manifold).  Because the projection is
norm-preserving, the recovered coordinate sits at the data's own scale — there is
no free encoder matrix to shear the circle into an ellipse, and no z/V scale gauge
to traverse.  The decoder is the bilinear (≥quadratic) immersion

    g(z) = b + V z + ( zᵀ Q⁽ˡ⁾ z )_l            (Dooms & Gauderis 2026, arXiv:2605.08891)

with orthogonal init of V.  For k ≤ 3 the quadratic block is tiny; low-rank Q is
reserved for generic / larger-k charts (0c+).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import orthogonal


class Chart(nn.Module):
    def __init__(self, d: int, k: int, name: str):
        super().__init__()
        self.d, self.k, self.name = d, k, name
        self._V = orthogonal(nn.Linear(k, d, bias=False))    # weight (d, k), orthonormal columns
        self.b = nn.Parameter(torch.zeros(d))
        self.Q = nn.Parameter(torch.zeros(d, k, k))          # quadratic immersion (symmetrized)

    @property
    def V(self) -> torch.Tensor:
        return self._V.weight                                # (d, k), Vᵀ V = I_k

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Encoder: z = Vᵀ(x − b)  →  (n, k)."""
        return (x - self.b) @ self.V

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decoder: g(z) = b + V z + (zᵀ Q⁽ˡ⁾ z)_l  →  (n, d)."""
        lin = z @ self.V.T + self.b
        Qs = 0.5 * (self.Q + self.Q.transpose(-1, -2))       # only symmetric part matters
        quad = torch.einsum("nk,dkj,nj->nd", z, Qs, z)
        return lin + quad

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Default encoder: the tied orthogonal projection (typed charts)."""
        return self.project(x)

    def generator_penalty(self):
        """Stability penalty on a learnable generator (0 for fixed/typed generators)."""
        return 0.0

    def flow(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TypedCircleChart(Chart):
    """Typed circle: fixed rotation generator G = [[0,-1],[1,0]], k=2 orbit coordinate.

    A learnable scalar ``flow_scale`` (init 1) carries the orientation/rate gauge: the
    sweep direction and the coordinate's handedness are arbitrary, so the chart learns
    whether its coordinate rotates as exp(+a·G) or exp(−a·G) (flow_scale → ±1).
    """

    def __init__(self, d: int, name: str = "circle"):
        super().__init__(d, k=2, name=name)
        self.register_buffer("G", torch.tensor([[0.0, -1.0], [1.0, 0.0]]))
        self.flow_scale = nn.Parameter(torch.tensor(1.0))

    def flow(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Apply exp(a·s·G) to each row of ``z`` (n, 2), with s = flow_scale."""
        a = torch.as_tensor(a, dtype=z.dtype, device=z.device).reshape(-1)
        M = torch.matrix_exp((a * self.flow_scale).view(-1, 1, 1) * self.G)   # (n, 2, 2)
        return torch.einsum("nij,nj->ni", M, z)


class GenericChart(Chart):
    """Generic chart with a LEARNED free generator and an untied MLP encoder.

    The generator ``G`` is an unconstrained k×k matrix (flow = exp(a·G)·z + a·drift); a
    mild penalty on its *symmetric* part keeps exp(a·G) from blowing up while leaving the
    rotational (skew) part free, so the generator is genuinely discovered, not assumed.
    The encoder is a small MLP — untied from the decoder so a curved/quadratic immersion
    can be inverted.  ``drift`` ≈ 0 for rotational charts (circle/paraboloid); it carries
    the helix's axial screw.
    """

    def __init__(self, d: int, k: int, name: str = "generic", hidden: int = 128):
        super().__init__(d, k, name)
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, k))
        self.G = nn.Parameter(0.01 * torch.randn(k, k))      # free generator (small init)
        self.drift = nn.Parameter(torch.zeros(k))            # affine drift (axial screw)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def flow(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        a = torch.as_tensor(a, dtype=z.dtype, device=z.device).reshape(-1)
        M = torch.matrix_exp(a.view(-1, 1, 1) * self.G)      # (n, k, k)
        return torch.einsum("nij,nj->ni", M, z) + a.view(-1, 1) * self.drift

    def generator_penalty(self) -> torch.Tensor:
        sym = 0.5 * (self.G + self.G.T)                      # unstable (non-rotational) part
        return (sym ** 2).sum()
