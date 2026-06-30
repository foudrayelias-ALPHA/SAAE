"""Reframed Milestone 2 (geometric) — compositional topology as ONE joint manifold.

Strictly union-of-manifolds: the ≥3 concepts ARE a joint manifold over a T² base (A,B) with fiber C,
densely sampled — no atoms, no statistics.  M1 lifted to a higher-dimensional base: the
"compositional cycle" is a genuine generator loop of the base, and we read the holonomy of a real
bundle around it.  The per-loop invariants form a lattice that a single base loop (M1) cannot carry:

    object            C fiber-dim   w₁(A) / wind   w₁(B) / wind   joint manifold
    independent       1             +1             +1             T³  (b₁=3)
    winding C=A+B     0             wind 1          wind 1         sub-T²  (compositional (1,1), b₁=2)
    twist around A    1             −1             +1             MIXED-orientability (Klein ∥A, cyl ∥B)
    twist around A,B  1             −1             −1             non-orientable around both loops

Reads each base loop with M1's machinery (`base_loop_holonomy`): fix the other base angle in a band,
cover the loop, transport the fiber.  The cellular sheaf gives each loop's (H⁰,H¹).  The genuinely-3-D
invariants beyond the flat lattice — the Euler/Chern class, non-commuting holonomy — live in H² and
need 2-cells (the base faces); that is the next extension, flagged not built.

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase1/joint_manifold.py``
"""

from __future__ import annotations

import numpy as np

from saae.data.superposition import make_joint_manifold
from saae.glue import factor_coords, fiber_dimension, base_loop_holonomy, line_bundle_cycle

K = 24
OBJECTS = [
    ("independent", dict(mode="independent"),                 (1, 1.0, 1.0),  "T³  (b₁=3)"),
    ("winding A+B", dict(mode="winding", winding=(1, 1)),     (0, 1, 1),      "sub-T²  C=A+B  (b₁=2)"),
    ("twist ∥A",    dict(mode="bundle", twist=(1, 0)),        (1, -1.0, 1.0), "MIXED-orientability (Klein∥A)"),
    ("twist ∥A,B",  dict(mode="bundle", twist=(1, 1)),        (1, -1.0, -1.0), "non-orientable ∥ both loops"),
]


def _angle(P):
    return np.arctan2(P[:, 1], P[:, 0]) % (2 * np.pi)


def read(out, hw=np.pi / 8):
    tA, tB = _angle(factor_coords(out["X"], out["VA"])), _angle(factor_coords(out["X"], out["VB"]))
    C = factor_coords(out["X"], out["VC"])
    cell = (np.abs(np.angle(np.exp(1j * tA))) <= hw) & (np.abs(np.angle(np.exp(1j * tB))) <= hw)
    fdim = fiber_dimension(np.arctan2(C[:, 1], C[:, 0])[cell])
    kind = "winding" if fdim == 0 else "orientation"
    return fdim, base_loop_holonomy(tA, tB, C, kind=kind), base_loop_holonomy(tB, tA, C, kind=kind)


def _sig(hol):
    """Per-loop sheaf signature for an orientation holonomy (±1); winding numbers pass through."""
    return str(line_bundle_cycle(K, twist=(hol < 0)).cohomology()) if hol in (1.0, -1.0) else f"wind {hol}"


def main() -> bool:
    rng = np.random.default_rng(0)
    print("=== Reframed milestone 2 (geometric): joint manifold of 3 concepts over a T² base ===")
    print(f"{'object':<14}{'C-dim':<7}{'loop A':<14}{'loop B':<14}{'joint manifold'}")
    ok = True
    for name, kw, expect, verdict in OBJECTS:
        got = read(make_joint_manifold(64, 48000, rng, **kw))
        ok = ok and (got == expect)
        flag = "" if got == expect else f"  != {expect}"
        a = f"{got[1]:+.0f} {_sig(got[1])}" if got[0] == 1 else f"wind {got[1]}"
        b = f"{got[2]:+.0f} {_sig(got[2])}" if got[0] == 1 else f"wind {got[2]}"
        print(f"{name:<14}{got[0]:<7}{a:<14}{b:<14}{verdict}{flag}")
    print(f"\nMilestone 2-geo gate: {'PASS' if ok else 'NEEDS WORK'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
