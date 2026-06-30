"""0b-ii driver: dilution contrast — the atlas (1 flow chart) vs a TopK-SAE on the circle.

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase0/compare_dilution.py``
Gate: the atlas captures the circle with ≈ its ambient dimension (2 atoms; effective
rank ≈ 2), while the TopK-SAE fragments it across many atoms (large support, high
greedy elbow) — i.e. the atlas beats the baseline on dilution.
"""

from __future__ import annotations

import pathlib

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from saae.data.generators import build_zoo  # noqa: E402
from saae.data.transport import make_sweep_pairs  # noqa: E402
from saae.model import SparseAtlasAE, TypedCircleChart  # noqa: E402
from saae.loss import transport_loss, LossWeights  # noqa: E402
from saae.baselines import train_topk_sae  # noqa: E402
from saae.metric import effective_rank, support_size, greedy_variance_codes  # noqa: E402

FIG_DIR = pathlib.Path(__file__).parent / "figures"


def fit_circle_atlas(X, Xp, a, d, steps=4000):
    torch.manual_seed(0)
    model = SparseAtlasAE(d, [TypedCircleChart(d)], topk=1)
    with torch.no_grad():
        model.charts[0].b.copy_(X.mean(0))
    model.charts[0].b.requires_grad_(False)
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-4)
    base = LossWeights(sparsity=0.0, transport=1.0, gamma=2.0, delta=1.0, quad=1e-2)
    c = torch.zeros(X.shape[0], dtype=torch.long)
    for step in range(steps):
        idx = torch.randint(0, X.shape[0], (512,))
        w = LossWeights(**{**base.__dict__, "transport": base.transport * min(1.0, step / 1000)})
        total, _ = transport_loss(model, X[idx], Xp[idx], a[idx], c[idx], w)
        opt.zero_grad(); total.backward(); opt.step(); sched.step()
    return model


def main() -> bool:
    FIG_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    d = 64
    pool = make_sweep_pairs(build_zoo()["circle"], 20000, d, rng, a_max=0.5, noise_std=1e-3)
    X = torch.tensor(pool["X"], dtype=torch.float32)
    Xp = torch.tensor(pool["Xp"], dtype=torch.float32)
    a = torch.tensor(pool["a"], dtype=torch.float32)
    Xn = pool["X"]

    print("=== 0b-ii: dilution contrast on the circle (d=64) ===")
    # ── atlas: one typed circle chart (k=2 coordinate) ───────────────────────
    atlas = fit_circle_atlas(X, Xp, a, d)
    with torch.no_grad():
        z = atlas.charts[0].project(X).numpy()
        V = atlas.charts[0].V.detach().numpy()                 # (d, 2)
        x_hat_a = atlas.decode(*atlas.encode(X)).numpy()
    _, curve_a, elbow_a = greedy_variance_codes(Xn, z, V.T)    # decoder atoms = V columns
    erank_a, supp_a = effective_rank(x_hat_a), support_size(z)

    # ── baseline: TopK SAE (d_sae=64, k=4) ───────────────────────────────────
    sae = train_topk_sae(X, d_sae=64, k=4, steps=3000)
    with torch.no_grad():
        Z = sae.encode(X).numpy()
        x_hat_s = sae.decode(sae.encode(X)).numpy()
    D = sae.decoder_matrix()                                   # (d_sae, d)
    _, curve_s, elbow_s = greedy_variance_codes(Xn, Z, D)
    erank_s, supp_s = effective_rank(x_hat_s), support_size(Z)

    print(f"\n{'':14s}{'recon R²':>10s}{'eff.rank':>10s}{'support':>10s}{'greedy elbow':>14s}")
    rr_a = 1 - np.sum((x_hat_a - Xn) ** 2) / np.sum((Xn - Xn.mean(0)) ** 2)
    rr_s = 1 - np.sum((x_hat_s - Xn) ** 2) / np.sum((Xn - Xn.mean(0)) ** 2)
    print(f"{'atlas (1 chart)':14s}{rr_a:>10.4f}{erank_a:>10.2f}{supp_a:>10d}{elbow_a:>14d}")
    print(f"{'TopK-SAE':14s}{rr_s:>10.4f}{erank_s:>10.2f}{supp_s:>10d}{elbow_s:>14d}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(curve_a) + 1), curve_a, "o-", label=f"atlas (elbow {elbow_a})")
    ax.plot(np.arange(1, len(curve_s) + 1), curve_s, "s-", label=f"TopK-SAE (elbow {elbow_s})")
    ax.axhline(0.95, ls=":", c="0.6"); ax.set_xlabel("# atoms (greedy)")
    ax.set_ylabel("manifold variance explained"); ax.set_title("Capture vs. dilution on the circle")
    ax.legend(); fig.tight_layout()
    out_png = FIG_DIR / "dilution_compare.png"
    fig.savefig(out_png, dpi=120)
    print(f"\nsaved figure -> {out_png}")

    # Gate: atlas captures at ≈ ambient dim (2); SAE dilutes (more support & higher elbow).
    ok = (elbow_a <= 2) and (abs(erank_a - 2.0) < 0.3) and (supp_s > 2 * supp_a) and (elbow_s > elbow_a)
    print(f"\n0b-ii dilution gate: {'PASS' if ok else 'NEEDS WORK'}  "
          f"(atlas atoms={supp_a}/elbow={elbow_a}  vs  SAE support={supp_s}/elbow={elbow_s})")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
