"""0e: end-to-end Möbius detection via a MINIMAL GENUINE ATLAS (the brief's nerve).

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase0/mobius_e2e.py``

A single chart cannot carry the Möbius's non-orientability — a k=2 chart must fold (the band
doesn't embed in R²), quietly losing the twist even at low reconstruction error.  The
non-orientability genuinely lives in the *gluing*.  So we cover the base loop with K=3 genuine
bilinear charts, each on an *orientable* arc-chunk (no fold, so each learns cleanly by
reconstruction), estimate the orientation relationship on each overlap by orthogonal Procrustes
(``sign(det)`` — gauge-invariant), assemble the cellular sheaf, and read the twist off the 0d
cohomology: cylinder → H⁰=H¹=1, Möbius → H⁰=H¹=0.  A few genuine charts, not a fine linear tiling.
"""

from __future__ import annotations

import pathlib

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from saae.data import build_zoo, rms_normalize, random_orthonormal  # noqa: E402
from saae.model import SparseAtlasAE, GenericChart  # noqa: E402
from saae.loss import transport_loss, LossWeights  # noqa: E402
from saae.glue import cycle_sheaf_from_signs, procrustes_orientation  # noqa: E402

FIG_DIR = pathlib.Path(__file__).parent / "figures"


def _in_arc(phi, center, half):
    return np.abs(np.angle(np.exp(1j * (phi - center)))) < half


def fit_chunk(X: torch.Tensor, d: int, steps: int = 5000, seed: int = 0):
    """One recon-only bilinear chart on an (orientable) arc-chunk of the band."""
    torch.manual_seed(seed)
    model = SparseAtlasAE(d, [GenericChart(d, 2)], topk=1)
    with torch.no_grad():
        model.charts[0].b.copy_(X.mean(0))
    model.charts[0].b.requires_grad_(False)
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-4)
    w = LossWeights(sparsity=0.0, transport=0.0, quad=1e-4)
    a0 = torch.zeros(256)
    c0 = torch.zeros(256, dtype=torch.long)
    for _ in range(steps):
        idx = torch.randint(0, len(X), (256,))
        total, _ = transport_loss(model, X[idx], X[idx], a0, c0, w)
        opt.zero_grad(); total.backward(); opt.step(); sched.step()
    return model


def detect(name: str, d: int = 64, K: int = 3, half: float = np.pi / 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    m = build_zoo()[name]
    theta = m.sample_theta(12000, rng)
    Pn, _, _ = rms_normalize(m.immerse(theta))
    V = random_orthonormal(m.embed_dim, d, rng)
    X = torch.tensor(Pn @ V.T + 1e-3 * rng.standard_normal(Pn.shape[:1] + (d,)), dtype=torch.float32)
    phi = theta[:, 0]
    centers = np.linspace(0.0, 2 * np.pi, K, endpoint=False)

    charts, masks, recons = [], [], []
    for i, c in enumerate(centers):
        mask = _in_arc(phi, c, half)
        masks.append(mask)
        ch = fit_chunk(X[mask], d, seed=seed + i)
        charts.append(ch)
        with torch.no_grad():
            xh = ch.decode(*ch.encode(X[mask])).numpy()
        Xn = X[mask].numpy()
        recons.append(np.sum((xh - Xn) ** 2) / np.sum((Xn - Xn.mean(0)) ** 2))

    signs = []
    for i in range(K):
        j = (i + 1) % K
        ov = masks[i] & masks[j]
        with torch.no_grad():
            zi = charts[i].charts[0].encode(X[ov]).numpy()
            zj = charts[j].charts[0].encode(X[ov]).numpy()
        signs.append(procrustes_orientation(zi, zj))
    h0, h1 = cycle_sheaf_from_signs(signs).cohomology()
    return signs, float(np.prod(signs)), h0, h1, float(np.mean(recons))


def _draw(ax, signs, name, h1):
    K = len(signs)
    ang = np.linspace(0, 2 * np.pi, K, endpoint=False) + np.pi / 2
    xy = np.column_stack([np.cos(ang), np.sin(ang)])
    for i in range(K):
        j = (i + 1) % K
        flip = signs[i] < 0
        ax.plot(*xy[[i, j]].T, c="crimson" if flip else "0.4", lw=3 if flip else 1.5, zorder=1)
        mid = xy[[i, j]].mean(0) * 1.18
        ax.text(*mid, f"{int(signs[i]):+d}", ha="center", va="center",
                color="crimson" if flip else "0.3", fontsize=11)
    ax.scatter(xy[:, 0], xy[:, 1], s=420, c="white", edgecolors="black", zorder=2)
    for i, (x, y) in enumerate(xy):
        ax.text(x, y, f"c{i}", ha="center", va="center", fontsize=9, zorder=3)
    ax.set_title(f"{name}:  H¹={h1}", fontsize=11)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)


def main() -> bool:
    FIG_DIR.mkdir(exist_ok=True)
    print("=== 0e: end-to-end Möbius detection via a minimal genuine atlas (K=3 charts) ===")
    ok = True
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    for ax, (name, expect) in zip(axes, [("cylinder", 1.0), ("mobius", -1.0)]):
        signs, holo, h0, h1, recon = detect(name)
        match = bool(np.isclose(holo, expect))
        ok &= match
        print(f"  {name:9s}: chunk-recon {recon:.3f}  transition signs {[int(s) for s in signs]}  "
              f"holonomy {holo:+.0f}  →  H⁰={h0} H¹={h1}  [{'PASS' if match else 'FAIL'}]")
        _draw(ax, signs, name, h1)
    fig.suptitle("0e — twist in the gluing: K=3 genuine charts, learned transitions", fontsize=11)
    fig.tight_layout()
    out = FIG_DIR / "mobius_e2e.png"
    fig.savefig(out, dpi=120)
    print(f"\n  saved figure -> {out}")
    print(f"\n0e gate: {'PASS' if ok else 'NEEDS WORK'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
