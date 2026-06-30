"""0a driver: render the synthetic zoo and check the equivariance + topology gates.

Run: ``uv run python experiments/phase0/viz_zoo.py``
Saves a figure to experiments/phase0/figures/zoo.png and prints the 0a gate.
"""

from __future__ import annotations

import pathlib

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from saae.config import ZooConfig  # noqa: E402
from saae.data.generators import build_zoo, sample_manifold  # noqa: E402
from saae.data.transport import fiber_orientation_holonomy  # noqa: E402

FIG_DIR = pathlib.Path(__file__).parent / "figures"


def pca3(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:3].T


def main() -> bool:
    FIG_DIR.mkdir(exist_ok=True)
    cfg = ZooConfig()
    r = np.random.default_rng(cfg.seed)
    zoo = build_zoo()
    names = list(zoo)

    print(f"=== 0a synthetic zoo  (d={cfg.ambient_dim}, noise={cfg.noise_std}) ===")
    fig = plt.figure(figsize=(3.2 * len(names), 3.4))
    for i, name in enumerate(names):
        m = zoo[name]
        out = sample_manifold(m, cfg.n_samples, cfg.ambient_dim, r, cfg.noise_std)
        p3 = pca3(out["X"])
        ax = fig.add_subplot(1, len(names), i + 1, projection="3d")
        ax.scatter(p3[:, 0], p3[:, 1], p3[:, 2], c=out["theta"][:, 0], s=2, cmap="twilight")
        ax.set_title(f"{name}\nk={m.intrinsic_dim}  {m.topology}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        # Equal aspect so low-variance (noise) PCs aren't stretched to fill the cube.
        lim = float(np.abs(p3).max()) or 1.0
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1))
    fig.tight_layout()
    out_png = FIG_DIR / "zoo.png"
    fig.savefig(out_png, dpi=120)
    print(f"saved figure -> {out_png}")

    ok = True
    print("\n--- equivariance gate: max |immerse(θ+a) − flow(immerse(θ), a)| ---")
    for name, m in zoo.items():
        if not m.has_flow:
            print(f"  {name:11s}  —  (no one-parameter flow)")
            continue
        th = m.sample_theta(500, r)
        a = r.uniform(-0.7, 0.7, size=500)
        th2 = th.copy(); th2[:, m.drive_coord] += a
        res = float(np.abs(m.immerse(th2) - m.flow(m.immerse(th), a)).max())
        flag = "ok" if res < 1e-9 else "FAIL"
        ok &= res < 1e-9
        print(f"  {name:11s}  {res:.2e}  [{flag}]")

    print("\n--- topology gate: fiber holonomy around the base circle ---")
    h_mob = fiber_orientation_holonomy(twist=True)
    h_cyl = fiber_orientation_holonomy(twist=False)
    print(f"  mobius    holonomy = {h_mob:+.0f}  (expect -1)")
    print(f"  cylinder  holonomy = {h_cyl:+.0f}  (expect +1)")
    ok &= (h_mob == -1.0) and (h_cyl == 1.0)

    print(f"\n0a GATE: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
