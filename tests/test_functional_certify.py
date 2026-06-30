"""Test-first coverage for the §1 functional-geometry certifier (the precision-wall dissolver).

The precision wall in one fixture: build THREE rings with **identical residual geometry** (same circle,
same embedding, same noise) that differ only in what the model's readout does as you walk them —

  * REAL      — the output bump rotates once per loop          (φ(θ)=θ)      → the model computes the cycle
  * NON-CYCLIC— the output moves but sweeps back and forth     (φ(θ)=sin θ)  → active but no cycle (metals)
  * INERT     — the output is flat                             (κ≈0)         → Fisher-flat ring

Geometry (planarity, roundness, order, flow) is the SAME for all three — `discover.ring`/`cycle` cannot
tell them apart.  The certifier must, using only the functional metric: **winding** separates the
non-cyclic blob (output doesn't cycle), the **tangent Fisher energy** separates the inert blob (readout
ignores the ring).  This is exactly months-vs-metals on real activations, in synthetic ground truth.

Also pins the metric identities themselves (the novel math): Fisher length = variance under p, the
quadratic-form/Jacobian agreement, and shift-invariance.
"""

import numpy as np

from saae.functional.metric import softmax, fisher_quadratic, fisher_metric, hellinger_embed
from saae.functional.certify import (functional_winding, tangent_fisher_energy, certify_ring,
                                      cyclic_closure, flow_isometry_defect)


# ── fixtures: identical ring geometry, different readout ───────────────────────
def _plane(d, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    return Q[:, :2]                                              # (d, 2), orthonormal columns


def _ring(n, d, rng, R=3.0, noise=0.02):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xy = R * np.stack([np.cos(a), np.sin(a)], 1)
    B = _plane(d, rng)
    X = xy @ B.T + noise * rng.standard_normal((n, d))
    return X, B


def _readout(B, phi, V=24, kappa=6.0):
    """A synthetic LLM head: recover the latent angle θ(x)=∠(xB), emit a von-Mises logit bump at φ(θ)."""
    psi = np.linspace(0, 2 * np.pi, V, endpoint=False)

    def logits_fn(Xq):
        Xq = np.atleast_2d(np.asarray(Xq, dtype=float))
        coords = Xq @ B                                         # (m, 2) in-plane coords
        theta = np.arctan2(coords[:, 1], coords[:, 0])
        center = phi(theta)
        return kappa * np.cos(psi[None, :] - center[:, None])   # (m, V)

    return logits_fn


# ── metric identities (the novel math) ────────────────────────────────────────
def test_fisher_quadratic_is_variance_under_p_and_shift_invariant():
    rng = np.random.default_rng(0)
    p = softmax(rng.standard_normal(40))
    u = rng.standard_normal(40)
    manual = (p * u * u).sum() - (p * u).sum() ** 2              # Var_{k∼p}(u)
    assert np.isclose(fisher_quadratic(u, p), manual)
    assert np.isclose(fisher_quadratic(u, p), fisher_quadratic(u + 7.3, p))   # uniform logit shift = no mass
    assert fisher_quadratic(np.ones(40), p) < 1e-12             # constant direction has zero Fisher length


def test_fisher_quadratic_matches_full_metric_quadratic_form():
    """vᵀ(Jᵀ(diag p − ppᵀ)J)v must equal fisher_quadratic(Jv, p) — the jvp shortcut is the metric."""
    rng = np.random.default_rng(1)
    V, d = 50, 8
    J = rng.standard_normal((V, d))
    p = softmax(rng.standard_normal(V))
    v = rng.standard_normal(d)
    g = fisher_metric(J, p)
    assert np.isclose(v @ g @ v, fisher_quadratic(J @ v, p))
    assert np.all(np.linalg.eigvalsh(g) > -1e-9)               # Fisher metric is PSD


def test_hellinger_embedding_is_on_the_unit_sphere():
    rng = np.random.default_rng(2)
    P = softmax(rng.standard_normal((6, 30)), axis=1)
    assert np.allclose((hellinger_embed(P) ** 2).sum(1), 1.0)


# ── functional_winding: the load-bearing certifier ────────────────────────────
def test_winding_separates_cyclic_from_noncyclic_and_flat():
    rng = np.random.default_rng(3)
    X, B = _ring(12, 32, rng)
    w_real = functional_winding(X, _readout(B, lambda t: t))                 # bump rotates once
    w_blob = functional_winding(X, _readout(B, lambda t: np.sin(t)))         # sweeps back & forth
    w_flat = functional_winding(X, _readout(B, lambda t: t, kappa=1e-6))     # flat output
    assert w_real > 0.85                                        # the model's prediction cycles
    assert w_blob < 0.5                                         # output moves but does NOT cycle
    assert w_flat < 0.3                                         # no output trajectory at all
    assert w_real > w_blob and w_real > w_flat


# ── tangent_fisher_energy: separates the inert ring ───────────────────────────
def test_tangent_energy_high_when_readout_uses_the_ring_zero_when_flat():
    rng = np.random.default_rng(4)
    X, B = _ring(12, 32, rng)
    e_real = float(np.mean(tangent_fisher_energy(X, _readout(B, lambda t: t))))
    e_blob = float(np.mean(tangent_fisher_energy(X, _readout(B, lambda t: np.sin(t)))))
    e_flat = float(np.mean(tangent_fisher_energy(X, _readout(B, lambda t: t, kappa=1e-6))))
    assert e_real > 1e-3                                        # stepping along the ring moves the output
    assert e_blob > 1e-3                                        # the non-cyclic blob is also Fisher-active...
    assert e_flat < 1e-8                                        # ...but the inert ring is Fisher-FLAT


# ── certify_ring: the integrated verdict (months vs metals, synthetic) ─────────
def _planarity(X):
    s = np.linalg.svd(np.asarray(X) - np.asarray(X).mean(0), compute_uv=False)
    return float((s[:2] ** 2).sum() / (s ** 2).sum())


def test_cyclic_closure_separates_full_cycle_from_planar_arc_and_blob():
    """The wall-breaker: a full circle and an incomplete ARC are equally planar and curved, but only the
    full circle CLOSES (Rⁿ≈I).

    Planarity/roundness (the Phase-3 signal) cannot tell a closed cycle from an incomplete arc — both are
    planar and curved — but the ℤ/n closure defect can: a single successor-rotation walks the full circle
    back to its start after n steps, while on an arc the same n steps overshoot (no wrap). Mirrors months
    (closes, p≈.03) vs an open/non-rotational concept (does not close) on real Llama activations.
    """
    rng = np.random.default_rng(7)
    d, n = 32, 12
    B = _plane(d, rng)
    full = 3 * np.stack([np.cos(a := np.linspace(0, 2 * np.pi, n, endpoint=False)), np.sin(a)], 1) @ B.T \
        + 0.01 * rng.standard_normal((n, d))
    arc = 3 * np.stack([np.cos(b := np.linspace(0, 0.6 * np.pi, n)), np.sin(b)], 1) @ B.T \
        + 0.01 * rng.standard_normal((n, d))                     # a 108° arc — planar & curved but incomplete
    blob = rng.standard_normal((n, d))

    assert _planarity(full) > 0.9 and _planarity(arc) > 0.9      # circle and arc are BOTH planar & round...
    assert cyclic_closure(full) < 0.3                            # ...but only the full circle closes (Rⁿ≈I)
    assert cyclic_closure(arc) > 1.0                             # the incomplete arc does NOT close
    assert cyclic_closure(blob) > 3 * cyclic_closure(full)       # nor does a non-rotational blob
    assert cyclic_closure(full) < cyclic_closure(arc)            # closure ⊥ planarity — the certifier


def _line_readout(B, V=24, kappa=6.0, A=1.2):
    """A readout whose bump center depends ONLY on the first plane coord — a fixed-direction (line) anisotropy."""
    psi = np.linspace(0, 2 * np.pi, V, endpoint=False)

    def logits_fn(Xq):
        proj = (np.atleast_2d(np.asarray(Xq, float)) @ B)[:, 0]
        return kappa * np.cos(psi[None, :] - A * proj[:, None])

    return logits_fn


def test_flow_isometry_defect_low_for_symmetric_high_for_line_robust_to_spacing():
    """§2 — does R preserve the Fisher metric? Low for a U(1)-symmetric cycle, high for a fixed-direction line.

    Key robustness: an IRREGULARLY-spaced but still symmetric cycle (months bunch midweek/midyear) stays LOW,
    because the defect reads the metric's *orientation* (does it rotate with the loop), not its magnitude.
    """
    rng = np.random.default_rng(8)
    d, n = 32, 12
    X, B = _ring(n, d, rng)
    d_sym = flow_isometry_defect(X, _readout(B, lambda t: t))         # rotating bump = U(1) symmetry
    d_line = flow_isometry_defect(X, _line_readout(B))               # output keyed to one fixed direction
    # irregular spacing, same symmetric readout
    a = np.sort(np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.5 * rng.standard_normal(n))
    Birr = _plane(d, rng)
    Xirr = 3 * np.stack([np.cos(a), np.sin(a)], 1) @ Birr.T + 0.02 * rng.standard_normal((n, d))
    d_irr = flow_isometry_defect(Xirr, _readout(Birr, lambda t: t))

    assert d_sym < 0.3                                               # symmetric cycle: R preserves g
    assert d_line > 0.8                                              # line: fixed anisotropy, R does not
    assert d_irr < 0.4                                              # irregular spacing does NOT break it
    assert d_sym < d_line


def test_certify_ring_passes_real_cycle_rejects_both_blobs():
    rng = np.random.default_rng(5)
    X, B = _ring(12, 32, rng)
    real = certify_ring(X, _readout(B, lambda t: t), rng=np.random.default_rng(10))
    blob = certify_ring(X, _readout(B, lambda t: np.sin(t)), rng=np.random.default_rng(11))
    flat = certify_ring(X, _readout(B, lambda t: t, kappa=1e-6), rng=np.random.default_rng(12))

    assert real["functional"] and not blob["functional"] and not flat["functional"]
    assert real["winding"] > 0.85 and blob["winding"] < 0.5 and flat["winding"] < 0.3
    assert real["salience"] > 1.3                              # the cyclic tangent is the functional direction
    assert real["winding"] > blob["winding"] > flat["winding"] - 0.31   # geometry-identical, function-different
