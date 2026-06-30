"""0d driver: detect the Möbius twist via sheaf cohomology on a hand-built nerve.

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase0/cohomology.py``
Gate: covering S¹ by a cycle of charts, the trivial (cylinder) line bundle has
H⁰=H¹=1 with a zero Laplacian eigenvalue, while a single sign-flip (Möbius) gives
H⁰=H¹=0 with a strictly positive spectrum — so H¹ / the holonomy detects the twist.
"""

from __future__ import annotations

import pathlib

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from saae.glue.sheaf import line_bundle_cycle, holonomy  # noqa: E402

FIG_DIR = pathlib.Path(__file__).parent / "figures"


def _draw_nerve(ax, n, twist):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xy = np.column_stack([np.cos(ang), np.sin(ang)])
    edges = [(i, (i + 1) % n) for i in range(n)]
    for ei, (u, v) in enumerate(edges):
        flip = twist and ei == len(edges) - 1
        ax.plot(*xy[[u, v]].T, c="crimson" if flip else "0.4", lw=3 if flip else 1.5,
                zorder=1, label="sign-flip (−1)" if flip else None)
    ax.scatter(xy[:, 0], xy[:, 1], s=180, c="white", edgecolors="black", zorder=2)
    for i, (x, y) in enumerate(xy):
        ax.text(x, y, str(i), ha="center", va="center", fontsize=9, zorder=3)
    ax.set_aspect("equal"); ax.axis("off")


def main() -> bool:
    FIG_DIR.mkdir(exist_ok=True)
    print("=== 0d: Möbius-vs-cylinder via H¹ on the nerve (O(1) line bundle over S¹) ===")
    n = 6
    ok = True
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    for ax, (name, twist, expect) in zip(axes, [("cylinder", False, (1, 1)), ("mobius", True, (0, 0))]):
        s = line_bundle_cycle(n, twist=twist)
        h0, h1 = s.cohomology()
        gap, hol = s.spectral_gap(), holonomy(s)
        match = (h0, h1) == expect
        ok &= match
        print(f"  {name:9s} (n={n}):  H⁰={h0}  H¹={h1}  λ_min={gap:.2e}  holonomy={hol:+.0f}  "
              f"[{'PASS' if match else 'FAIL'}]")
        _draw_nerve(ax, n, twist)
        ax.set_title(f"{name}:  H⁰={h0}, H¹={h1},  λ_min={gap:.1e}", fontsize=10)
        if twist:
            ax.legend(loc="lower center", fontsize=8, frameon=False)
    fig.suptitle("Nerve of charts covering S¹ — sheaf cohomology detects the twist", fontsize=11)
    fig.tight_layout()
    out = FIG_DIR / "cohomology.png"
    fig.savefig(out, dpi=120)
    print(f"\n  cylinder: H¹=1 (orientable line bundle, global section exists)")
    print(f"  möbius:   H¹=0 / holonomy −1 (twisted: w₁ ≠ 0, no global section)")
    print(f"  saved figure -> {out}")
    print(f"\n0d gate: {'PASS' if ok else 'NEEDS WORK'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
