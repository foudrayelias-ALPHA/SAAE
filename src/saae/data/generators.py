"""Synthetic manifold zoo for SAAE Phase 0.

Each manifold is a parametric immersion ``γ: Θ → R^embed`` into a small "clean"
ambient space.  Where a one-parameter group flow exists, we record its
infinitesimal generator so that advancing the chosen intrinsic coordinate by
``a`` equals applying the affine flow

    flow(z, a) = expm(a · G) @ z + a · b

to the clean immersed point.  ``G`` carries rotation-type generators (circle,
torus, sphere-longitude, helix), ``b`` carries translation-type generators
(segment, helix axis); manifolds with neither (swiss_roll, mobius, cylinder)
have no single one-parameter group flow and serve as curvature / topology
test charts.

Parametrisations follow Bhalla et al. 2026 (arXiv:2604.28119, App. E / Table 4);
the torus uses the Clifford form in R^4 so its generators are clean rotation
blocks (per the brief: "torus = block-diagonal sum of circle generators").
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Optional

import numpy as np
from scipy.linalg import expm


# ── generator helpers ─────────────────────────────────────────────────────────
def rot_generator(dim: int, i: int, j: int) -> np.ndarray:
    """Skew-symmetric generator of rotation in the (i, j) plane of R^dim."""
    G = np.zeros((dim, dim))
    G[i, j] = -1.0
    G[j, i] = 1.0
    return G


@dataclasses.dataclass
class Manifold:
    name: str
    intrinsic_dim: int
    embed_dim: int                                       # k_amb: clean ambient dim
    topology: str
    immerse: Callable[[np.ndarray], np.ndarray]          # (n, intrinsic) -> (n, embed)
    sample_theta: Callable[[int, np.random.Generator], np.ndarray]
    drive_coord: Optional[int] = None                    # intrinsic coord the flow advances
    G: Optional[np.ndarray] = None                       # rotation generator on R^embed
    b: Optional[np.ndarray] = None                       # translation part on R^embed

    @property
    def has_flow(self) -> bool:
        return self.drive_coord is not None

    def flow(self, z: np.ndarray, a) -> np.ndarray:
        """Affine flow ``expm(a·G) z + a·b``, applied row-wise to ``z`` (n, embed).

        ``a`` may be a scalar (fast path: one matrix exponential) or a per-row array.
        """
        if not self.has_flow:
            raise ValueError(f"manifold {self.name!r} has no one-parameter flow")
        z = np.atleast_2d(np.asarray(z, dtype=float))
        a_arr = np.atleast_1d(np.asarray(a, dtype=float))
        if a_arr.size == 1:
            M = expm(float(a_arr[0]) * self.G)
            return z @ M.T + a_arr[0] * self.b
        if a_arr.shape[0] != z.shape[0]:
            raise ValueError("per-row action array must match number of rows in z")
        out = np.empty_like(z)
        for i in range(z.shape[0]):
            out[i] = expm(a_arr[i] * self.G) @ z[i] + a_arr[i] * self.b
        return out


# ── immersions γ: Θ → R^embed ─────────────────────────────────────────────────
_HELIX_PITCH = 0.5
_MOBIUS_WIDTH = 1.0


def _immerse_segment(theta):                       # (n,1) -> (n,1)
    return theta.copy()


def _immerse_circle(theta):                        # (n,1) angle -> (n,2)
    th = theta[:, 0]
    return np.stack([np.cos(th), np.sin(th)], axis=1)


def _immerse_helix(theta):                         # (n,1) angle -> (n,3)
    th = theta[:, 0]
    return np.stack([np.cos(th), np.sin(th), _HELIX_PITCH * th], axis=1)


def _immerse_torus(theta):                         # (n,2) -> (n,4) Clifford torus
    a, b = theta[:, 0], theta[:, 1]
    return np.stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)], axis=1)


def _immerse_sphere(theta):                        # (n,2) (phi,psi) -> (n,3)
    phi, psi = theta[:, 0], theta[:, 1]
    s = np.sin(phi)
    return np.stack([s * np.cos(psi), s * np.sin(psi), np.cos(phi)], axis=1)


def _immerse_swiss(theta):                         # (n,2) (t,h) -> (n,3)
    t, h = theta[:, 0], theta[:, 1]
    return np.stack([t * np.cos(t), h, t * np.sin(t)], axis=1)


def _immerse_mobius(theta):                        # (n,2) (phi,s) -> (n,3)
    phi, s = theta[:, 0], theta[:, 1]
    half = 0.5 * s
    rad = 1.0 + half * np.cos(phi / 2.0)
    return np.stack([rad * np.cos(phi), rad * np.sin(phi), half * np.sin(phi / 2.0)], axis=1)


def _immerse_cylinder(theta):                      # (n,2) (phi,s) -> (n,3)
    phi, s = theta[:, 0], theta[:, 1]
    return np.stack([np.cos(phi), np.sin(phi), s], axis=1)


def _immerse_paraboloid(theta):                    # (n,2) (rho,phi) -> (n,3): z = rho^2 = x^2+y^2
    rho, phi = theta[:, 0], theta[:, 1]
    return np.stack([rho * np.cos(phi), rho * np.sin(phi), rho ** 2], axis=1)


# ── intrinsic-coordinate samplers ─────────────────────────────────────────────
def _u(rng, n, lo, hi):
    return rng.uniform(lo, hi, size=n)


def _sample_segment(n, rng):
    return _u(rng, n, -1.0, 1.0)[:, None]


def _sample_circle(n, rng):
    return _u(rng, n, 0.0, 2 * np.pi)[:, None]


def _sample_helix(n, rng, turns=3):
    return _u(rng, n, 0.0, 2 * np.pi * turns)[:, None]


def _sample_torus(n, rng):
    return np.stack([_u(rng, n, 0.0, 2 * np.pi), _u(rng, n, 0.0, 2 * np.pi)], axis=1)


def _sample_sphere(n, rng):
    psi = _u(rng, n, 0.0, 2 * np.pi)
    phi = np.arccos(_u(rng, n, -1.0, 1.0))          # area-uniform on the sphere
    return np.stack([phi, psi], axis=1)


def _sample_swiss(n, rng, t0=1.5 * np.pi, t1=4.5 * np.pi, height=4.0):
    return np.stack([_u(rng, n, t0, t1), _u(rng, n, 0.0, height)], axis=1)


def _sample_fiber(n, rng, width=_MOBIUS_WIDTH):     # (phi, s) for mobius / cylinder
    return np.stack([_u(rng, n, 0.0, 2 * np.pi), _u(rng, n, -width, width)], axis=1)


def _sample_paraboloid(n, rng, rmax=1.5):           # (rho, phi); rho area-uniform on the disk
    rho = np.sqrt(_u(rng, n, 0.0, rmax ** 2))
    return np.stack([rho, _u(rng, n, 0.0, 2 * np.pi)], axis=1)


# ── zoo registry ──────────────────────────────────────────────────────────────
def build_zoo() -> dict[str, Manifold]:
    """The Phase 0 synthetic manifold zoo (plan defaults)."""
    z: dict[str, Manifold] = {}
    z["segment"] = Manifold("segment", 1, 1, "segment", _immerse_segment, _sample_segment,
                            drive_coord=0, G=np.zeros((1, 1)), b=np.array([1.0]))
    z["circle"] = Manifold("circle", 1, 2, "circle", _immerse_circle, _sample_circle,
                           drive_coord=0, G=rot_generator(2, 0, 1), b=np.zeros(2))
    z["helix"] = Manifold("helix", 1, 3, "helix", _immerse_helix, _sample_helix,
                          drive_coord=0, G=rot_generator(3, 0, 1), b=np.array([0.0, 0.0, _HELIX_PITCH]))
    z["torus"] = Manifold("torus", 2, 4, "torus", _immerse_torus, _sample_torus,
                          drive_coord=0, G=rot_generator(4, 0, 1), b=np.zeros(4))
    z["sphere"] = Manifold("sphere", 2, 3, "sphere", _immerse_sphere, _sample_sphere,
                           drive_coord=1, G=rot_generator(3, 0, 1), b=np.zeros(3))
    z["swiss_roll"] = Manifold("swiss_roll", 2, 3, "plane", _immerse_swiss, _sample_swiss)
    z["mobius"] = Manifold("mobius", 2, 3, "mobius", _immerse_mobius, _sample_fiber)
    z["cylinder"] = Manifold("cylinder", 2, 3, "cylinder", _immerse_cylinder, _sample_fiber)
    z["paraboloid"] = Manifold("paraboloid", 2, 3, "paraboloid", _immerse_paraboloid,
                               _sample_paraboloid, drive_coord=1, G=rot_generator(3, 0, 1),
                               b=np.zeros(3))
    return z


# ── embedding pipeline ────────────────────────────────────────────────────────
def rms_normalize(P: np.ndarray):
    """Center and scale to unit RMS norm (Bhalla Eq. 12). Returns (P_norm, mu, sigma)."""
    mu = P.mean(axis=0)
    Pc = P - mu
    sigma = float(np.sqrt((Pc ** 2).sum(axis=1).mean()))
    sigma = max(sigma, 1e-12)
    return Pc / sigma, mu, sigma


def random_orthonormal(embed_dim: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Random ``(d, embed_dim)`` matrix with orthonormal columns (norm-preserving embed)."""
    Q, _ = np.linalg.qr(rng.standard_normal((d, embed_dim)))
    return Q


def embed_clean(P_norm, V, noise_std, rng):
    X = P_norm @ V.T
    if noise_std:
        X = X + noise_std * rng.standard_normal(X.shape)
    return X


def sample_manifold(mani: Manifold, n: int, d: int, rng: np.random.Generator,
                    noise_std: float = 1e-3) -> dict:
    """Sample ``n`` points of ``mani`` embedded into R^d with ground truth attached."""
    theta = mani.sample_theta(n, rng)
    P = mani.immerse(theta)
    P_norm, mu, sigma = rms_normalize(P)
    V = random_orthonormal(mani.embed_dim, d, rng)
    X = embed_clean(P_norm, V, noise_std, rng)
    return {"name": mani.name, "theta": theta, "clean": P, "clean_norm": P_norm,
            "X": X, "V": V, "mu": mu, "sigma": sigma}
