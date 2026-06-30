"""Reframed milestone 1 — read the JOINT topology of two glued concept-manifolds.

This is the first run of the reframed SAAE: Modell's probe is assumed to have *recovered* the
individual concept-manifolds (here we hand them in — orthonormal factor subspaces, known
generators), and SAAE's contribution is to **glue** them and report the topology of the union.

We take two recovered circles in superposition, treat concept A as the base loop, cover it with
the cycle nerve (0d/0e), and read how concept B is transported around A.  Three monodromy types,
three joint objects — each read by the invariant that is well-posed for it:

    independent   θ_B ⟂ θ_A         fiber = circle, holonomy id      → TORUS T²        b₁ = 2
    winding(n)    θ_B = n·θ_A        fiber = point,  SO(2) winding n  → (1,n) CURVE     b₁ = 1
    cylinder      circle × segment   fiber = line,   O(2) holonomy +1 → PRODUCT (orientable, w₁=0)
    mobius        circle × segment   fiber = line,   O(2) holonomy −1 → TWISTED (Klein/Möbius, w₁≠0)

The cylinder/Möbius pair is the 0e orientability test, here *interpreted* as gluing two concepts:
cylinder and Möbius share Betti numbers (both retract to S¹), so the discriminator is w₁ — exactly
why the twisted-coefficient sheaf cohomology (not a bare Betti count) is the right tool.

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase1/joint_topology.py``
"""

from __future__ import annotations

import numpy as np

from saae.data.superposition import make_coupled_circles, make_glued_circles
from saae.data.generators import build_zoo, random_orthonormal
from saae.glue import (
    factor_coords, circular_mean_resultant, base_arcs, loop_holonomy,
    cycle_sheaf_from_signs, line_bundle_cycle, frame_holonomy,
    fit_plane_frame, plane_frame_holonomy,
)

K = 24                      # base-cover arcs (K > 2·max winding: discrete-loop Nyquist)


def _angle(P):
    return np.arctan2(P[:, 1], P[:, 0]) % (2 * np.pi)


def circle_regime(regime, winding, d=64, n=40000, seed=0):
    """Two recovered circles (A base, B fiber) — read fiber dimension + SO(2) winding."""
    rng = np.random.default_rng(seed)
    out = make_coupled_circles(d, n, rng, regime, winding=winding)
    base = _angle(factor_coords(out["X"], out["Va"]))            # concept A loop coordinate
    fiber = _angle(factor_coords(out["X"], out["Vb"]))           # concept B coordinate
    arc = base_arcs(base, K)

    rep, res = np.zeros(K), np.zeros(K)
    for i in range(K):
        m, r = circular_mean_resultant(fiber[arc == i])          # per-arc fiber phase + concentration
        rep[i], res[i] = m, r
    fiber_dim = 0 if np.median(res) > 0.5 else 1

    if fiber_dim == 1:
        # free circle fiber + a single global recovered frame ⇒ trivial (orientable) bundle.
        H0, H1 = cycle_sheaf_from_signs([1.0] * K).cohomology()  # orientation sheaf: (1,1)
        b1 = 1 + H0                                              # Künneth: base loop + surviving fiber loop
        verdict = f"TORUS T²  (b₁={b1})"
        return dict(regime=regime, fiber="circle", fiber_dim=fiber_dim, winding=None, holo=1.0,
                    coh=(H0, H1), b1=b1, verdict=verdict)
    wnd = loop_holonomy(rep)["winding"]                          # SO(2) holonomy → winding number
    return dict(regime=regime, fiber="circle", fiber_dim=fiber_dim, winding=wnd, holo=1.0,
                coh=(1, 1), b1=1, verdict=f"(1,{wnd}) WINDING CURVE  (b₁=1)")


def circle_twist_regime(twist, d=64, n=40000, seed=0):
    """Two circles glued into a flat torus or a **Klein bottle** — twist read on a genuine circle fiber.

    The fiber plane is fit per base-arc and its orientation transported around the loop
    (``plane_frame_holonomy``); ``w₁`` = ±1 separates the flat torus from the Klein bottle even
    though both share Betti numbers.  This closes milestone 1's fiber-type gap (segment → circle).
    """
    rng = np.random.default_rng(seed)
    out = make_glued_circles(d, n, rng, twist=twist)
    base = _angle(factor_coords(out["X"], out["Vbase"]))
    fib = factor_coords(out["X"], out["Vfiber"])                 # (n, 3) fiber coordinates
    arc = base_arcs(base, K)
    frames = [fit_plane_frame(fib[arc == i]) for i in range(K)]
    holo = plane_frame_holonomy(frames)                         # measured w₁ ∈ {+1,−1}
    H0, H1 = line_bundle_cycle(K, twist=(holo < 0)).cohomology()
    if holo > 0:
        return dict(regime="flat-torus", fiber="circle", fiber_dim=1, winding=None, holo=holo,
                    coh=(H0, H1), b1=2, verdict="TORUS T² (b₁=2)")
    return dict(regime="klein", fiber="circle", fiber_dim=1, winding=None, holo=holo,
                coh=(H0, H1), b1=1, verdict="TWISTED Klein/Möbius (w₁≠0)")


def segment_regime(name, d=64, seed=0):
    """Circle × segment glued trivially (cylinder) or with a twist (mobius) — read O(2) holonomy w₁."""
    rng = np.random.default_rng(seed)
    immerse = build_zoo()[name].immerse
    phis = np.linspace(0.0, 2 * np.pi, 400, endpoint=True)       # ordered base loop (φ=0 ≡ φ=2π)
    eps = 1e-3
    tang = (immerse(np.stack([phis, np.full_like(phis, eps)], 1))
            - immerse(np.stack([phis, np.full_like(phis, -eps)], 1)))   # fiber tangent ∂γ/∂s
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    V = random_orthonormal(3, d, rng)
    F = tang @ V.T                                               # fiber directions, embedded in R^d
    holo = frame_holonomy(F)                                     # measured w₁ ∈ {+1,−1}
    H0, H1 = line_bundle_cycle(K, twist=(holo < 0)).cohomology()  # its cohomological signature
    kind = "PRODUCT (orientable, w₁=0)" if holo > 0 else "TWISTED Klein/Möbius (w₁≠0)"
    return dict(regime=name, fiber="segment", fiber_dim=1, winding=None, holo=holo,
                coh=(H0, H1), b1=1, verdict=kind)


def main() -> bool:
    runs = [
        (circle_regime("independent", 1), "TORUS T²  (b₁=2)"),
        (circle_regime("winding", 2),     "(1,2) WINDING CURVE  (b₁=1)"),
        (circle_twist_regime(False),      "TORUS T² (b₁=2)"),
        (circle_twist_regime(True),       "TWISTED Klein/Möbius (w₁≠0)"),
        (segment_regime("cylinder"),      "PRODUCT (orientable, w₁=0)"),
        (segment_regime("mobius"),        "TWISTED Klein/Möbius (w₁≠0)"),
    ]
    print("=== Reframed milestone 1: joint topology of two glued concept-manifolds ===")
    print(f"{'regime':<13}{'fiber':<9}{'fiber-dim':<11}{'winding':<9}{'holo':<7}{'(H⁰,H¹)':<10}{'verdict'}")
    ok = True
    for r, expect in runs:
        w = "—" if r["winding"] is None else str(r["winding"])
        print(f"{r['regime']:<13}{r['fiber']:<9}{r['fiber_dim']:<11}{w:<9}{r['holo']:<+7.0f}"
              f"{str(r['coh']):<10}{r['verdict']}")
        ok = ok and (r["verdict"] == expect)
    print(f"\nMilestone-1 gate (incl. circle-fiber Klein): {'PASS' if ok else 'NEEDS WORK'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
