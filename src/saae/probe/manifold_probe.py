"""Modell's Manifold Probe (arXiv:2605.18537) — supervised recovery of a concept's representation
manifold from residual-stream activations, robust to superposition.

Closed form (Modell, Prop. 4).  Given centered representations ``X`` (n×p) and a centered smooth
feature basis ``H`` (n×m) with a quadratic smoothness penalty ``S`` (m×m), the ``d`` recovered
features are the ``d`` **smallest** generalized eigenvectors of ``M β = ν Σ β`` with

    M = HᵀH − (XᵀH)ᵀ (XᵀX + λ_w I)⁻¹ (XᵀH) + λ_f S,        Σ = (1/n) HᵀH,

and per feature  ``ûₖ = (1/n) XᵀH βₖ`` (manifold direction in representation space),
``ŵₖ = (XᵀX + λ_w I)⁻¹ XᵀH βₖ`` (linear read-out), ``b̂ₖ = −ŵₖᵀ x̄``.  The manifold is
``ϕ̂(z) = Σ ûₖ fₖ(z)`` with ``fₖ(z) = βₖᵀ h(z)``; the linear read-out is ``Ψ(x) = Σ ûₖ (ŵₖᵀx + b̂ₖ)``.
The generalized eigenproblem makes the features Σ-orthonormal (``E[fⱼfₖ]=δⱼₖ``) — that orthogonality
is exactly the deflation that disentangles the concept from the rest of superposition.

Modell parametrizes features with cubic B-splines (280 knots for time in Llama-2-7b, layer 16,
last-token).  The framework is explicitly basis-agnostic; for a **cyclic** concept (e.g. weekday) the
periodic Fourier basis below is the natural smooth periodic analog, with a diagonal ``∫f''² `` penalty.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.linalg import eigh


def fourier_basis(z, n_harmonics: int, period: float = 2 * np.pi):
    """Smooth **periodic** feature basis for a cyclic concept.

    Columns ``[cos kθ, sin kθ]`` for ``k=1..n_harmonics`` with ``θ = 2π z / period`` (the constant is
    dropped so the centered design has full column rank).  Returns ``(H, S)`` where ``S`` is the
    ``∫[f''(z)]² dz`` penalty — diagonal ``(2πk/period)⁴`` — Modell's default smoothness penalty.
    """
    th = 2 * np.pi * np.asarray(z, dtype=float) / period
    cols, pen = [], []
    for k in range(1, n_harmonics + 1):
        cols += [np.cos(k * th), np.sin(k * th)]
        pen += [(2 * np.pi * k / period) ** 4] * 2
    return np.stack(cols, axis=1), np.diag(pen)


@dataclasses.dataclass
class ManifoldProbe:
    """Fit ``d`` manifold features by Modell's closed form; ``λ_w`` ridges the read-out (superposition
    robustness), ``λ_f`` penalizes feature roughness."""

    d: int
    lam_w: float = 1.0
    lam_f: float = 1e-3

    def fit(self, X, H, S):
        X = np.asarray(X, dtype=float)
        H = np.asarray(H, dtype=float)
        n, p = X.shape
        self.xbar, self.hbar = X.mean(0), H.mean(0)
        Xc, Hc = X - self.xbar, H - self.hbar
        K = Xc.T @ Xc + self.lam_w * np.eye(p)               # (XᵀX + λ_w I)
        G = Xc.T @ Hc                                        # XᵀH  (p×m)
        KiG = np.linalg.solve(K, G)                          # (XᵀX+λ_w I)⁻¹ XᵀH
        M = Hc.T @ Hc - G.T @ KiG + self.lam_f * np.asarray(S, dtype=float)
        Sigma = (Hc.T @ Hc) / n
        vals, vecs = eigh(0.5 * (M + M.T), 0.5 * (Sigma + Sigma.T))   # ascending, Σ-orthonormal
        self.beta = vecs[:, :self.d]                         # m×d  (smallest d eigenvectors)
        self.eigvals = vals[:self.d]
        self.U = (G @ self.beta) / n                         # p×d  ûₖ
        self.W = KiG @ self.beta                             # p×d  ŵₖ
        self.b = -self.W.T @ self.xbar                       # d    b̂ₖ
        return self

    def features(self, H):
        """Intrinsic feature coordinates ``fₖ(z)`` from basis evaluations → (n, d)."""
        return (np.asarray(H, dtype=float) - self.hbar) @ self.beta

    def manifold(self, H):
        """Manifold embedding ``ϕ̂(z) = Σ ûₖ fₖ(z)`` in representation space → (n, p)."""
        return self.features(H) @ self.U.T

    def readout(self, X):
        """Linear read-out coordinates ``gₖ(x) = ŵₖᵀx + b̂ₖ`` from representations → (n, d)."""
        return np.asarray(X, dtype=float) @ self.W + self.b

    def feature_r2(self, X, H):
        """Per-feature test R² of the linear read-out ``g(x)`` against the true features ``f(z)``."""
        f, g = self.features(H), self.readout(X)
        ss_res = ((f - g) ** 2).sum(0)
        ss_tot = ((f - f.mean(0)) ** 2).sum(0)
        return 1 - ss_res / ss_tot
