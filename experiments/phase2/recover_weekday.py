"""SAAE Phase 2 (step 3) — recover the days-of-week circle in Llama-2-7b and read its flow + topology.

Input: ``activations.npy`` (n, n_layers, 4096) + ``labels.npy`` (day 0=Mon..6=Sun) from the Kaggle
extraction.  For each layer we fit Modell's Manifold Probe (cyclic Fourier basis) and measure how
linearly the day features are represented; at the best layer we apply the SAAE machinery:

  * **topology** — do the 7 day-means lie on a circle in the recovered plane, in cyclic order (b₁=1)?
  * **flow** — is the "next day" map (d → d+1) a uniform 2π/7 rotation (the one-parameter group action)?

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase2/recover_weekday.py [activations_dir]``
"""

from __future__ import annotations

import sys

import numpy as np

from saae.probe import ManifoldProbe, fourier_basis
from saae.glue import o2_transition

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _split(n, frac=0.7, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    return idx[:int(frac * n)], idx[int(frac * n):]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def fit_layer(X, day, n_harm=3, lam_w=10.0, lam_f=1e-2):
    """Fit the probe at one layer; return mean held-out feature R² and the fitted probe."""
    z = 2 * np.pi * day / 7.0
    H, S = fourier_basis(z, n_harm)
    tr, te = _split(len(X))
    probe = ManifoldProbe(d=2, lam_w=lam_w, lam_f=lam_f).fit(X[tr], H[tr], S)
    return float(np.mean(probe.feature_r2(X[te], H[te]))), probe


def day_means(acts, labels, ell):
    X = acts[:, ell, :].astype(np.float64)
    return np.stack([X[labels == d].mean(0) for d in range(7)])         # (7, 4096)


def unsupervised_circle(M):
    """Engels-style UNSUPERVISED test: PCA the 7 day-means (no cyclic labels) and read the geometry.

    Returns (planarity, ordered, radius_cv, coords, order): planarity = fraction of day-mean variance in
    the top-2 PCs (a genuine 2-plane ⇒ high, vs ~2/6≈0.33 for 7 generic points); ordered = days fall in
    calendar order around the plane; radius_cv = how circle-like (equidistant from centre) vs a line.
    """
    C = M - M.mean(0)
    s = np.linalg.svd(C, compute_uv=False)
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    planarity = float((s[:2] ** 2).sum() / (s ** 2).sum())
    coords = C @ Vt[:2].T                                              # (7, 2) day positions in own PC plane
    ang = np.arctan2(coords[:, 1], coords[:, 0])
    order = np.argsort(ang)
    rad = np.linalg.norm(coords, axis=1)
    return planarity, _is_cyclic_seq(order), float(rad.std() / rad.mean()), coords, order


def analyze(acts, labels):
    n, L, _ = acts.shape
    # layer sweep on UNSUPERVISED circle quality (probe R² saturates — every layer decodes 7 tokens).
    plan, r2s = [], []
    for ell in range(L):
        p, ordered, _, _, _ = unsupervised_circle(day_means(acts, labels, ell))
        plan.append(p if ordered else p * 0.0)                        # only ordered heptagons count
        Xc = acts[:, ell, :].astype(np.float64)
        r2s.append(fit_layer(Xc - Xc.mean(0), labels)[0])
    best = int(np.argmax(plan))
    print(f"probe linear-decodability R² saturates (~{np.median(r2s):.2f} at all layers — 7 tokens are "
          f"trivially separable), so we select on UNSUPERVISED circle quality.")
    print(f"layer sweep (planarity of the ordered day-mean heptagon): best = layer {best}  "
          f"planarity={plan[best]:.2f}")
    print("  " + " ".join(f"L{e}:{p:.2f}" for e, p in enumerate(plan)))

    M = day_means(acts, labels, best)
    planarity, ordered, radius_cv, coords, order = unsupervised_circle(M)
    ang = np.arctan2(coords[:, 1], coords[:, 0])
    diffs = _wrap(np.diff(ang[order], append=ang[order][0] + 2 * np.pi))
    spacing_cv = float(np.std(diffs) / np.mean(diffs))
    # flow: next-day map d→d+1 as an O(2) transition of the day-means → a uniform 2π/7 rotation
    nxt = o2_transition(coords, coords[(np.arange(7) + 1) % 7])
    flow_angle = float(np.arctan2(nxt[1, 0], nxt[0, 0]))
    is_rotation = np.linalg.det(nxt) > 0
    r2_best = fit_layer(acts[:, best, :].astype(np.float64) - acts[:, best, :].astype(np.float64).mean(0),
                        labels)[0]

    print(f"\nbest layer {best} — UNSUPERVISED day-mean heptagon (own PCA plane):")
    print(f"  planarity (var in top-2 PCs):  {planarity:.3f}   (2-plane ⇒ →1; 7 generic pts ≈ 0.33)")
    print(f"  cyclic order:  {[DAYS[d] for d in order]}   (calendar order: {ordered})")
    print(f"  radius CV {radius_cv:.3f}  ·  angular-spacing CV {spacing_cv:.3f}   (perfect circle ⇒ ~0)")
    print(f"  probe linear-decodability R²: {r2_best:.3f}")
    print(f"  next-day FLOW: rotation={is_rotation}  angle={np.degrees(flow_angle):+.1f}°  "
          f"(ideal {360 / 7:.1f}°)")

    real_circle = (planarity > 0.5) and ordered                       # genuinely 2-D + calendar order
    flow_ok = is_rotation and abs(abs(flow_angle) - 2 * np.pi / 7) < np.radians(20)
    ok = real_circle and flow_ok
    print(f"\nPhase-2 days-of-week gate (unsupervised circle + flow): {'PASS' if ok else 'NEEDS WORK'}")
    return ok


def _is_cyclic_seq(order):
    """True if `order` (a permutation of 0..6) is a cyclic rotation of 0..6 or its reverse."""
    seq = order.tolist()
    fwd = list(range(7))
    for k in range(7):
        if [seq[(i + k) % 7] for i in range(7)] == fwd or \
           [seq[(i + k) % 7] for i in range(7)] == fwd[::-1]:
            return True
    return False


def main(path="experiments/phase2/output"):
    acts = np.load(f"{path}/activations.npy")
    labels = np.load(f"{path}/labels.npy")
    print(f"loaded activations {acts.shape}  labels {labels.shape}  ({len(set(labels.tolist()))} days)")
    return analyze(acts, labels)


if __name__ == "__main__":
    raise SystemExit(0 if main(*(sys.argv[1:2] or [])) else 1)
