"""Synthetic manifold zoo, embedding pipeline, and transport-pair generation."""

from .generators import (
    Manifold,
    build_zoo,
    sample_manifold,
    rms_normalize,
    random_orthonormal,
    rot_generator,
)
from .transport import make_sweep_pairs, fiber_orientation_holonomy
from .superposition import make_bank, make_superposition_pairs

__all__ = [
    "Manifold",
    "build_zoo",
    "sample_manifold",
    "rms_normalize",
    "random_orthonormal",
    "rot_generator",
    "make_sweep_pairs",
    "fiber_orientation_holonomy",
    "make_bank",
    "make_superposition_pairs",
]
