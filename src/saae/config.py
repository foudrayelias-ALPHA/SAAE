"""Phase 0 configuration defaults (see PHASE0_PLAN.md §8)."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class ZooConfig:
    """Synthetic-zoo generation defaults."""

    ambient_dim: int = 64      # d: target of the random-orthonormal embedding
    noise_std: float = 1e-3    # σ of additive Gaussian ambient noise
    seed: int = 0
    n_samples: int = 4000      # points per manifold
    a_max: float = 0.5         # max |action| for supervised-action sweeps
