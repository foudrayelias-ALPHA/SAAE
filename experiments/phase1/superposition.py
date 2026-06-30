"""Phase 1 (foundation): the FIRST true atlas — a bank of charts under superposition.

Every Phase 0 run was a single chart, so the router, the binding term, and the factoriality
term had never acted.  Here a bank of M charts must (a) ROUTE each sample to its active charts,
(b) SPECIALIZE one chart per concept, (c) keep untouched concepts fixed under transport
(factoriality), all under ONE principled loss-weight setting (no per-manifold tuning).

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase1/superposition.py``
"""

from __future__ import annotations

import numpy as np
import torch

from saae.data.superposition import make_bank, make_superposition_pairs
from saae.model import SparseAtlasAE, TypedCircleChart
from saae.loss import transport_loss, LossWeights


def subspace_align(Va: np.ndarray, Vb: np.ndarray) -> float:
    """Overlap of two k-dim subspaces given orthonormal bases (d,k): 1 if equal, 0 if orthogonal."""
    return float(np.linalg.norm(Va.T @ Vb) / np.sqrt(Va.shape[1]))


def main(M: int = 4, n_active: int = 2, d: int = 64, steps: int = 8000) -> bool:
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    bank = make_bank(["circle"] * M, d, rng)
    pool = make_superposition_pairs(bank, 30000, rng, n_active=n_active)
    X = torch.tensor(pool["X"], dtype=torch.float32)
    Xp = torch.tensor(pool["Xp"], dtype=torch.float32)
    a = torch.tensor(pool["a"], dtype=torch.float32)
    c = torch.tensor(pool["c"], dtype=torch.long)
    active = pool["active"]

    model = SparseAtlasAE(d, [TypedCircleChart(d) for _ in range(M)], topk=n_active)
    with torch.no_grad():
        for ch in model.charts:
            ch.b.zero_()                                     # circles are zero-mean; origin gauge fixed
    for ch in model.charts:
        ch.b.requires_grad_(False)
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-4)
    # distinct on from the start (charts must separate first); transport ramps in after.
    base = LossWeights(sparsity=1e-3, transport=1.0, alpha=1.0, gamma=1.0,
                       beta=1.0, delta=1.0, quad=1e-3, gen_sym=1e-2, distinct=2.0)

    print(f"=== Phase 1 foundation: {M}-circle superposition, n_active={n_active}, topk={n_active} ===")
    for step in range(steps):
        idx = torch.randint(0, len(X), (512,))
        w = LossWeights(**{**base.__dict__, "transport": base.transport * min(1.0, step / 2500)})
        total, parts = transport_loss(model, X[idx], Xp[idx], a[idx], c[idx], w)
        opt.zero_grad(); total.backward(); opt.step(); sched.step()
        if step % 1000 == 0 or step == steps - 1:
            print(f"  step {step:5d}  recon {parts['recon'].item():.4f}  equiv {parts['equiv'].item():.4f}  "
                  f"fact {parts['fact'].item():.4f}  bind {parts['binding'].item():.4f}  "
                  f"distinct {parts['distinct'].item():.3f}")

    model.eval()
    with torch.no_grad():
        zs, gates = model.encode(X)
        x_hat = model.decode(zs, gates).numpy()
        sel = gates.numpy() > 0
    rel_recon = float(np.sum((x_hat - pool["X"]) ** 2) / np.sum((pool["X"] - pool["X"].mean(0)) ** 2))

    # chart ↔ concept assignment via subspace alignment (up to permutation)
    align = np.array([[subspace_align(model.charts[i].V.detach().numpy(), bank[j]["V"])
                       for j in range(M)] for i in range(M)])
    assign = align.argmax(1)                                  # chart i represents concept assign[i]
    is_perm = len(set(assign.tolist())) == M
    spec = float(align[np.arange(M), assign].mean())
    # routing accuracy: did the router select exactly the active charts? (concepts → charts via assign)
    chart_active_true = active[:, assign]                     # (n, M) in chart order
    routing_acc = float((sel == chart_active_true).all(axis=1).mean())

    print(f"\n  recon-rel {rel_recon:.4f}  |  specialization {spec:.3f} (permutation={is_perm})  "
          f"|  routing-acc {routing_acc:.3f}")
    print(f"  alignment matrix (chart × concept):\n{np.round(align, 2)}")
    ok = (rel_recon < 0.10) and is_perm and (spec > 0.90) and (routing_acc > 0.90)
    print(f"\nPhase-1 foundation gate: {'PASS' if ok else 'NEEDS WORK'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
