"""Reframed Milestone (2-cells / H²) — full integer homology of the joint manifold.

The first invariants past H¹: Betti numbers b₂, b₃, … AND integer torsion.  Orientability becomes a
sharp homological signature — an orientable closed n-manifold has a Z fundamental class (b_n = 1); a
non-orientable one has none (b_n = 0) and Z/2 torsion in H_{n-1}.  We assemble each joint manifold's
cell complex from its factor structure (the union-of-manifolds product / M2-geo gluing) and read its
homology over Z.

Why this and not local curvature: the Euler/Chern number of a free circle fiber is gauge-invisible in
the point cloud (SO(2) rotates the symmetric fiber onto itself) — it only shows up homologically, in
the total space's Betti/torsion.  So the engine is integer homology, not a curvature probe.

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase1/joint_homology.py``
"""

from __future__ import annotations

from saae.glue import tensor, circle, torus, sphere, klein_bottle, rp2

# (name, complex, top dim, kind, expected [(betti, torsion) per dim])
CASES = [
    ("T²",        torus(),                              2, "surface",
     [(1, []), (2, []), (1, [])]),
    ("S²",        sphere(),                             2, "surface",
     [(1, []), (0, []), (1, [])]),
    ("Klein",     klein_bottle(),                       2, "surface",
     [(1, []), (1, [2]), (0, [])]),
    ("RP²",       rp2(),                                2, "surface",
     [(1, []), (0, [2]), (0, [])]),
    # M2-geo joint 3-manifolds, assembled from the measured gluing:
    ("T³ (indep)", tensor(circle(), tensor(circle(), circle())), 3, "3-manifold",
     [(1, []), (3, []), (3, []), (1, [])]),
    ("Klein×S¹ (twist ∥A)", tensor(klein_bottle(), circle()), 3, "3-manifold",
     [(1, []), (2, [2]), (1, [2]), (0, [])]),
]


def main() -> bool:
    print("=== Joint-manifold homology (2-cells / H²): Betti numbers + integer torsion ===")
    print(f"{'manifold':<22}{'Betti':<14}{'torsion':<16}{'orientable':<12}{'kind'}")
    ok = True
    for name, C, top, kind, expect in CASES:
        sig = [C.homology(n) for n in range(top + 1)]
        ok = ok and (sig == expect)
        betti = "(" + ",".join(str(b) for b, _ in sig) + ")"
        tors = ", ".join(f"H{n}:Z/{d}" for n, (_, ts) in enumerate(sig) for d in ts) or "—"
        orientable = "yes" if sig[top][0] == 1 else "no"
        flag = "" if sig == expect else "  != expected"
        print(f"{name:<22}{betti:<14}{tors:<16}{orientable:<12}{kind}{flag}")
    print(f"\nH² gate: {'PASS' if ok else 'NEEDS WORK'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
