"""Transport loss for the Sparse Atlas Autoencoder (brief §4).

    L = recon + λ_s·sparsity(gates) + λ_t·( α·binding + γ·equivariance
                                            + β·factoriality + δ·isometry )

For a single chart, ``binding`` and ``factoriality`` are near-no-ops (no other
charts / shared gates), but they are wired here so 0c (superposition) needs no
change.  ``isometry`` fixes the unit-speed gauge (η); together with the
centroid-origin init it pins the reparametrization freedom (brief §2.6).
"""

from __future__ import annotations

import dataclasses

import torch


@dataclasses.dataclass
class LossWeights:
    sparsity: float = 1e-3     # λ_s
    transport: float = 1.0     # λ_t (annealed up after recon stabilizes)
    alpha: float = 1.0         # (1) binding
    gamma: float = 1.0         # (2) equivariance (flow)
    beta: float = 1.0          # (3) factoriality
    delta: float = 1.0         # (4) isometry
    quad: float = 1e-2         # ‖Q‖² penalty: keep linear charts linear (curvature only when needed)
    gen_sym: float = 1e-2      # penalty on the symmetric (unstable) part of learned generators
    distinct: float = 0.0      # penalize chart-subspace overlap → charts specialize (incoherence)
    eta: float = 1.0           # unit-speed gauge constant


def _mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a - b) ** 2).sum(dim=1).mean()


def transport_loss(model, x, xp, a, c, w: LossWeights):
    """Loss on a batch of transport pairs (x, x', action a, driven-chart index c)."""
    zs_x, g_x = model.encode(x)
    zs_p, g_p = model.encode(xp)
    x_hat = model.decode(zs_x, g_x)
    xp_hat = model.decode(zs_p, g_p)

    recon = _mse(x_hat, x) + _mse(xp_hat, xp)
    sparsity = g_x.abs().mean() + g_p.abs().mean()
    binding = (g_x - g_p).abs().sum(dim=1).mean()           # (1)

    equiv = x.new_zeros(())                                  # (2)
    fact = x.new_zeros(())                                   # (3)
    iso = x.new_zeros(())                                    # (4)
    for i, chart in enumerate(model.charts):
        zi_x, zi_p = zs_x[i], zs_p[i]
        driven = c == i
        if driven.any():
            flowed = chart.flow(zi_x[driven], a[driven])
            equiv = equiv + ((zi_p[driven] - flowed) ** 2).sum(dim=1).mean()
            dz = (zi_p[driven] - zi_x[driven]).norm(dim=1)
            iso = iso + ((dz - w.eta * a[driven].abs()) ** 2).mean()
        other = ~driven
        if other.any():
            fact = fact + ((zi_p[other] - zi_x[other]) ** 2).sum(dim=1).mean()

    quad_pen = sum((chart.Q ** 2).sum() for chart in model.charts)
    gen_pen = sum(chart.generator_penalty() for chart in model.charts)
    distinct = x.new_zeros(())                               # pairwise chart-subspace overlap
    if w.distinct:
        Vs = [c.V for c in model.charts]
        for ii in range(len(Vs)):
            for jj in range(ii + 1, len(Vs)):
                distinct = distinct + (Vs[ii].T @ Vs[jj]).pow(2).sum()
    transport = w.alpha * binding + w.gamma * equiv + w.beta * fact + w.delta * iso
    total = (recon + w.sparsity * sparsity + w.transport * transport
             + w.quad * quad_pen + w.gen_sym * gen_pen + w.distinct * distinct)
    parts = {"total": total, "recon": recon, "equiv": equiv, "iso": iso,
             "binding": binding, "fact": fact, "sparsity": sparsity,
             "quad": quad_pen, "gen": gen_pen, "distinct": distinct}
    return total, parts
