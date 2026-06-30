"""Transport-pair (sweep) generation and the line-bundle topology data.

A *transport pair* ``(x, x', a, c)`` is produced by drawing a point on chart
``c``, advancing its driving intrinsic coordinate by a known action ``a``, and
embedding both endpoints in the same frame.  These pairs feed the equivariance
term of the transport loss (milestone 0b+).

``fiber_orientation_holonomy`` pre-stages the §4.4 cohomology test: it
parallel-transports the fiber direction of a line bundle once around the base
circle and returns the O(1) holonomy (+1 cylinder / −1 Möbius).
"""

from __future__ import annotations

import numpy as np

from .generators import Manifold, rms_normalize, random_orthonormal, embed_clean


def make_sweep_pairs(mani: Manifold, n: int, d: int, rng: np.random.Generator,
                     a_max: float = 0.5, noise_std: float = 1e-3) -> dict:
    """Supervised-action sweeps for a chart with a one-parameter flow.

    ``θ' = θ`` with the driving coordinate advanced by ``a ~ U(-a_max, a_max)``.
    ``x`` and ``x'`` share one RMS normalisation and one embedding matrix so they
    live in a common frame.  Clean (un-normalised) endpoints are returned too, so
    the equivariance identity ``clean' == flow(clean, a)`` can be checked exactly.
    """
    if not mani.has_flow:
        raise ValueError(f"{mani.name!r} has no flow to sweep")
    theta = mani.sample_theta(n, rng)
    a = rng.uniform(-a_max, a_max, size=n)
    theta2 = theta.copy()
    theta2[:, mani.drive_coord] += a
    P = mani.immerse(theta)
    P2 = mani.immerse(theta2)
    # Shared normalisation (over both endpoints) and a single embedding matrix.
    _, mu, sigma = rms_normalize(np.concatenate([P, P2], axis=0))
    V = random_orthonormal(mani.embed_dim, d, rng)
    X = embed_clean((P - mu) / sigma, V, noise_std, rng)
    X2 = embed_clean((P2 - mu) / sigma, V, noise_std, rng)
    return {"name": mani.name, "chart": mani.name, "a": a,
            "X": X, "Xp": X2, "theta": theta, "clean": P, "clean_p": P2,
            "V": V, "mu": mu, "sigma": sigma}


def _mobius_fiber(phis: np.ndarray) -> np.ndarray:
    """∂γ/∂s of the Möbius immersion (the fiber/width direction) along the base angle."""
    c = np.cos(phis / 2.0)
    return np.stack([0.5 * c * np.cos(phis), 0.5 * c * np.sin(phis), 0.5 * np.sin(phis / 2.0)], axis=1)


def fiber_orientation_holonomy(twist: bool, n_steps: int = 64) -> float:
    """Parallel-transport the fiber direction once around the base circle.

    Returns the O(1)-bundle holonomy: ``+1`` if the fiber returns to itself
    (cylinder), ``-1`` if it flips (Möbius).  This is exactly the obstruction the
    sheaf-cohomology test in §4.4 will read off the nerve.
    """
    phis = np.linspace(0.0, 2 * np.pi, n_steps + 1)        # include the closing point 2π
    if twist:
        F = _mobius_fiber(phis)
    else:
        F = np.tile(np.array([0.0, 0.0, 1.0]), (n_steps + 1, 1))
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    # Transport an orientation by continuity (flip each frame to agree with the last).
    for i in range(1, len(F)):
        if np.dot(F[i], F[i - 1]) < 0:
            F[i] = -F[i]
    # At closure the φ=2π fiber line equals the φ=0 line; the sign is the holonomy.
    return float(np.sign(np.dot(F[-1], F[0])))
