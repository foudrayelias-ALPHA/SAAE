"""0c (validation): a generic chart with a LEARNED generator, on the circle.

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase0/learn_g.py``
Gate: the circle is recovered (low recon, equiv→0) AND the learned *free* generator G
has the spectrum of a rotation — eigenvalues ≈ ±i (Re≈0, |Im|≈1) — i.e. G matches the
true generator [[0,-1],[1,0]] up to gauge (conjugation preserves eigenvalues).
"""

from __future__ import annotations

import numpy as np
import torch

from saae.data.generators import build_zoo
from saae.data.transport import make_sweep_pairs
from saae.model import SparseAtlasAE, GenericChart
from saae.loss import transport_loss, LossWeights


def fit_generic(name: str, k: int, d: int = 64, steps: int = 6000, a_max: float = 0.5,
                seed: int = 0, delta: float = 1.0, gamma: float = 2.0, ramp: int = 1000):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pool = make_sweep_pairs(build_zoo()[name], 20000, d, rng, a_max=a_max, noise_std=1e-3)
    X = torch.tensor(pool["X"], dtype=torch.float32)
    Xp = torch.tensor(pool["Xp"], dtype=torch.float32)
    a = torch.tensor(pool["a"], dtype=torch.float32)
    c = torch.zeros(len(a), dtype=torch.long)

    model = SparseAtlasAE(d, [GenericChart(d, k)], topk=1)
    with torch.no_grad():
        model.charts[0].b.copy_(X.mean(0))
    model.charts[0].b.requires_grad_(False)              # fixed-centroid origin gauge
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-4)
    base = LossWeights(sparsity=0.0, transport=1.0, gamma=gamma, delta=delta, quad=1e-4, gen_sym=1e-2)
    n = X.shape[0]
    for step in range(steps):
        idx = torch.randint(0, n, (512,))
        w = LossWeights(**{**base.__dict__, "transport": base.transport * min(1.0, step / ramp)})
        total, _ = transport_loss(model, X[idx], Xp[idx], a[idx], c[idx], w)
        opt.zero_grad(); total.backward(); opt.step(); sched.step()
    return model, pool, base


def _report(name: str, k: int, d: int = 64, steps: int = 6000, delta: float = 1.0,
            gamma: float = 2.0, ramp: int = 1000, flow: bool = True) -> bool:
    # flow=False = curvature-only mode: turn the flow off (γ=δ=0) so the sub-action collapse
    # can't corrupt the fit, validating the bilinear decoder's curvature in isolation.
    g, dl = (gamma, delta) if flow else (0.0, 0.0)
    model, pool, base = fit_generic(name, k, d, steps, delta=dl, gamma=g, ramp=ramp)
    ch = model.charts[0]
    q_norm = float((ch.Q.detach() ** 2).sum().sqrt())
    Xn = pool["X"]
    with torch.no_grad():
        X = torch.tensor(Xn, dtype=torch.float32)
        x_hat = model.decode(*model.encode(X)).numpy()
    rel = float(np.sum((x_hat - Xn) ** 2) / np.sum((Xn - Xn.mean(0)) ** 2))

    if not flow:                                              # curvature gate (paraboloid)
        ok = (rel < 0.10) and (q_norm > 1.0)
        print(f"  {name:11s} recon {rel:.4f}  ‖Q‖ {q_norm:.3f}  [curvature "
              f"{'PASS' if ok else 'NEEDS WORK'}; flow deferred → invariant/equivariant split (Phase 1)]")
        return ok

    eig = np.linalg.eigvals(ch.G.detach().numpy())
    drift = float(np.linalg.norm(ch.drift.detach().numpy()))
    with torch.no_grad():
        _, fp = transport_loss(model, X, torch.tensor(pool["Xp"], dtype=torch.float32),
                               torch.tensor(pool["a"], dtype=torch.float32),
                               torch.zeros(len(pool["a"]), dtype=torch.long), base)
    equiv = fp["equiv"].item()
    eig_im = np.sort(np.abs(eig.imag))
    rot_ok = bool(np.any(np.abs(eig_im - 1.0) < 0.15))        # has a ±i rotation pair
    ok = (rel < 0.05) and (equiv < 0.03) and rot_ok
    print(f"  {name:11s} recon {rel:.4f}  equiv {equiv:.4f}  eig|Im| {np.round(eig_im, 2).tolist()}"
          f"  drift {drift:.3f}  ‖Q‖ {q_norm:.3f}  [{'PASS' if ok else 'NEEDS WORK'}]")
    return ok


def cross_seed(name: str, k: int, seeds=(0, 1), d: int = 64, steps: int = 4000, n_grid: int = 500) -> bool:
    """Train independent seeds and check the recovered atlases agree up to gauge:
    same learned-generator spectrum, and Procrustes-isometric coordinates on a common grid."""
    from scipy.linalg import orthogonal_procrustes

    m = build_zoo()[name]
    grid = np.linspace(0.0, 2 * np.pi, n_grid, endpoint=False)[:, None]
    zs, ims = [], []
    for s in seeds:
        model, pool, _ = fit_generic(name, k, d, steps, seed=s)
        Xg = ((m.immerse(grid) - pool["mu"]) / pool["sigma"]) @ pool["V"].T   # same θ grid, this seed's frame
        with torch.no_grad():
            z = model.charts[0].encode(torch.tensor(Xg, dtype=torch.float32)).numpy()
        zs.append(z - z.mean(0))
        eig_im = np.sort(np.abs(np.linalg.eigvals(model.charts[0].G.detach().numpy()).imag))
        ims.append(np.round(eig_im, 2).tolist())
    res = []
    for z in zs[1:]:
        R, _ = orthogonal_procrustes(z, zs[0])
        res.append(float(np.sum((z @ R - zs[0]) ** 2) / np.sum(zs[0] ** 2)))
    ok = all(r < 0.05 for r in res) and all(im == ims[0] for im in ims)
    print(f"\n--- cross-seed stability ({name}, seeds {list(seeds)}) ---")
    print(f"  learned eig|Im| per seed  : {ims}   (consistent ⇒ same generator)")
    print(f"  coordinate Procrustes res : {[round(r, 4) for r in res]}   (want < 0.05 ⇒ isometric atlases)")
    print(f"  cross-seed: {'PASS' if ok else 'NEEDS WORK'}")
    return ok


def main() -> bool:
    print("=== 0c: learned generators (circle, helix) + bilinear curvature (paraboloid) ===")
    print("  circle/helix: recover a ±i rotation pair (helix +drift = screw); paraboloid: curvature via ‖Q‖")
    results = [
        _report("circle", 2),
        _report("helix", 3),
        # paraboloid: its rotation is a SUB-action of the 2-D manifold, so equivariance collapses
        # z onto the radial (rotation-invariant) direction (recon-only 0.068 vs 0.11 with flow).
        # Per the agreed plan, validate the bilinear decoder's curvature with the flow off and
        # defer the flow to the invariant/equivariant split (Phase 1).
        _report("paraboloid", 2, steps=10000, flow=False),
    ]
    results.append(cross_seed("circle", 2))
    ok = all(results)
    print(f"\n0c gate: {'PASS' if ok else 'NEEDS WORK'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
