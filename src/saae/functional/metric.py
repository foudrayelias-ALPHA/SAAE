"""The pullback-Fisher metric of a categorical-softmax LLM head, on the residual stream.

For next-token prediction the output is a categorical ``p = softmax(z)`` over the vocabulary, where the
logits ``z = f(x)`` are a function of the residual ``x`` at some layer.  The Fisher information metric of
the categorical, **in logit coordinates**, is ``F_z = diag(p) − p pᵀ`` (the covariance of the one-hot
label under ``p``).  Pulling it back to the residual stream through the tail Jacobian ``J = ∂z/∂x`` gives

    g(x) = Jᵀ (diag(p) − p pᵀ) J            # FishBack, arXiv:2605.17231

a ``d×d`` Riemannian metric measuring **how much each residual direction moves the output distribution**.
The key identity that makes this cheap: for a tangent direction ``v`` with logit-space image ``u = J v``
(a single Jacobian-vector product), the Fisher length is just the **variance of ``u`` under ``p``**:

    vᵀ g v = Σ_k p_k u_k² − (Σ_k p_k u_k)²  = Var_{k∼p}(u_k).

So a direction that shifts every logit equally (Var 0 — softmax is shift-invariant) has zero Fisher length,
while a direction that *redistributes* probability mass has large Fisher length.  This is exactly the
quantity SAAE's precision wall calls for: not "does the activation move" but "does the **output** move".

No model is needed here — these are pure functions of (logit-space directions ``u``, probabilities ``p``)
or (Jacobian ``J``, probabilities ``p``).  The caller supplies ``u``/``J`` from a real model tail (a
finite-difference jvp on Kaggle) or from a synthetic readout (the unit tests).
"""

from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically-stable softmax along ``axis`` (subtract the max before exponentiating)."""
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def fisher_quadratic(u: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Fisher length² ``vᵀ g v`` of a residual direction, given its logit image ``u = J v`` and probs ``p``.

    Equals ``Var_{k∼p}(u_k)`` — the spread, under the predicted next-token distribution, of how the
    direction perturbs each token's logit.  Vectorised over a leading axis: ``u``,``p`` shaped ``(..., V)``
    return ``(...,)``.  Invariant to adding a constant to ``u`` (a uniform logit shift moves no mass).
    """
    u = np.asarray(u, dtype=float)
    p = np.asarray(p, dtype=float)
    p = p / p.sum(axis=-1, keepdims=True)
    mean = (p * u).sum(axis=-1)
    second = (p * u * u).sum(axis=-1)
    return second - mean * mean


def fisher_metric(J: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The full pullback-Fisher metric ``g = Jᵀ(diag p − ppᵀ)J`` (``d×d``) from a tail Jacobian ``J`` (``V×d``).

    Use when you want the whole metric (anisotropy spectrum = "binding hotspot", flow-isometry checks);
    for a single direction prefer `fisher_quadratic` on a jvp, which never forms the ``V×d`` Jacobian.
    """
    J = np.asarray(J, dtype=float)
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    pJ = p[:, None] * J                      # (diag p) J
    m = pJ.sum(axis=0)                        # Jᵀ p
    return J.T @ pJ - np.outer(m, m)


def hellinger_embed(P: np.ndarray) -> np.ndarray:
    """Map distributions ``P`` (n, V) to ``√P`` — the isometric embedding of the simplex into the sphere.

    The round-sphere metric on ``√p`` is the Fisher-Rao metric of the categorical (up to a factor 4), so
    Euclidean geometry of the embedded points is the *information* geometry of the outputs.  Used to read
    the shape (winding) of an output-distribution *trajectory* along a candidate ring.
    """
    P = np.asarray(P, dtype=float)
    P = np.clip(P, 0.0, None)
    P = P / P.sum(axis=-1, keepdims=True)
    return np.sqrt(P)
