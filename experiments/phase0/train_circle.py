"""0b driver: train one typed circle chart with the transport loss and check recovery.

Run: ``uv run python experiments/phase0/train_circle.py``
Gate (recovery part): low relative reconstruction, effective rank ≈ 2, and the
recovered coordinate traces a circle aligned to the true angle (up to gauge).
The dilution comparison vs a TopK-SAE baseline is added in 0b-ii.
"""

from __future__ import annotations

import pathlib

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.linalg import orthogonal_procrustes  # noqa: E402

from saae.data.generators import build_zoo  # noqa: E402
from saae.data.transport import make_sweep_pairs  # noqa: E402
from saae.model import SparseAtlasAE, TypedCircleChart  # noqa: E402
from saae.loss import transport_loss, LossWeights  # noqa: E402

FIG_DIR = pathlib.Path(__file__).parent / "figures"


def effective_rank(X: np.ndarray) -> float:
    """exp(entropy of normalized singular values) of the centered point cloud."""
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def main() -> bool:
    FIG_DIR.mkdir(exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d = 64

    # One fixed embedding for the whole circle dataset (shared across all pairs).
    circle = build_zoo()["circle"]
    pool = make_sweep_pairs(circle, 20000, d, rng, a_max=0.5, noise_std=1e-3)
    X = torch.tensor(pool["X"], dtype=torch.float32)
    Xp = torch.tensor(pool["Xp"], dtype=torch.float32)
    a = torch.tensor(pool["a"], dtype=torch.float32)
    c = torch.zeros(len(a), dtype=torch.long)
    theta = pool["theta"][:, 0]

    model = SparseAtlasAE(d, [TypedCircleChart(d)], topk=1)   # tied projection encoder
    # Gauge: origin = activation centroid.
    with torch.no_grad():
        model.charts[0].b.copy_(X.mean(0))
    model.charts[0].b.requires_grad_(False)          # gauge: origin = activation centroid (fixed)
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=2e-3)
    base = LossWeights(sparsity=0.0, transport=1.0, gamma=2.0, delta=1.0, quad=1e-2, eta=1.0)

    n, bs, steps, ramp = X.shape[0], 512, 4000, 1000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
    print("=== 0b: train typed circle chart ===")
    for step in range(steps):
        idx = torch.randint(0, n, (bs,))
        lam_t = base.transport * min(1.0, step / ramp)     # anneal λ_t up after recon settles
        w = LossWeights(**{**base.__dict__, "transport": lam_t})
        total, parts = transport_loss(model, X[idx], Xp[idx], a[idx], c[idx], w)
        opt.zero_grad(); total.backward(); opt.step(); sched.step()
        if step % 500 == 0 or step == steps - 1:
            print(f"  step {step:4d}  total {parts['total'].item():.4f}  "
                  f"recon {parts['recon'].item():.4f}  equiv {parts['equiv'].item():.4f}  "
                  f"iso {parts['iso'].item():.4f}  gate {parts['sparsity'].item():.3f}")

    # ── recovery evaluation ──────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        zs, gates = model.encode(X)
        z = zs[0].numpy()
        x_hat = model.decode(zs, gates).numpy()
    Xn = pool["X"]
    rel_recon = (np.sum((x_hat - Xn) ** 2) / np.sum((Xn - Xn.mean(0)) ** 2))
    erank_true = effective_rank(Xn)
    erank_dec = effective_rank(x_hat)

    # circle recovery up to gauge: align unit-z to true (cosθ, sinθ) by Procrustes
    u = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    zt = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    R, _ = orthogonal_procrustes(zt, u)
    align = float(np.mean(np.sum((zt @ R) * u, axis=1)))     # ~1 if a circle, aligned
    radii = np.linalg.norm(z, axis=1)
    radius_cv = float(np.std(radii) / (np.mean(radii) + 1e-12))

    print("\n--- recovery ---")
    print(f"  relative reconstruction error : {rel_recon:.4f}   (want < 0.05)")
    print(f"  effective rank (decoded)      : {erank_dec:.3f}   (true {erank_true:.3f}, want ≈ 2)")
    print(f"  circle alignment (Procrustes) : {align:.4f}   (want > 0.99)")
    print(f"  radius coeff. of variation    : {radius_cv:.4f}   (want < 0.05)")
    print(f"  flow_scale (orientation gauge): {model.charts[0].flow_scale.item():+.4f}   (want ≈ ±1)")

    # figure: recovered z-space (should be a clean circle), colored by true angle
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].scatter(z[:, 0], z[:, 1], c=theta, s=3, cmap="twilight")
    axes[0].set_title("recovered coordinate z(x)"); axes[0].set_aspect("equal")
    pc = (Xn - Xn.mean(0)); _, _, Vt = np.linalg.svd(pc, full_matrices=False)
    p2t, p2h = pc @ Vt[:2].T, (x_hat - Xn.mean(0)) @ Vt[:2].T
    axes[1].scatter(p2t[:, 0], p2t[:, 1], s=3, c="0.7", label="true")
    axes[1].scatter(p2h[:, 0], p2h[:, 1], s=3, c=theta, cmap="twilight", label="decoded")
    axes[1].set_title("true vs decoded (top-2 PCs)"); axes[1].set_aspect("equal"); axes[1].legend()
    fig.tight_layout()
    out_png = FIG_DIR / "circle_recovery.png"
    fig.savefig(out_png, dpi=120)
    print(f"\nsaved figure -> {out_png}")

    ok = (rel_recon < 0.05) and (abs(erank_dec - 2.0) < 0.3) and (align > 0.99) and (radius_cv < 0.05)
    print(f"\n0b recovery gate: {'PASS' if ok else 'NEEDS WORK'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
