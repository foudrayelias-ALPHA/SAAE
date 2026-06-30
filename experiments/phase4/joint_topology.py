"""SAAE Phase 4 — joint topology of months × days-of-week in Llama-2-7b (Milestone 1 on real data).

Input: ``joint_acts.npy`` (84, n_layers, 4096) = the final-token residual for each (month, day) cell of the
independent 12×7 grid, + ``month_labels.npy`` / ``day_labels.npy``.  We read the M1 signatures of the glued
pair at each layer and render a verdict:

  1. **marginals** — month-means (avg over days) and day-means (avg over months); does each recover a
     calendar-ordered circle in the joint representation?
  2. **subspace relation** — principal angles between the month-plane and day-plane: ~90° ⇒ independent
     subspaces (product regime); ~0° ⇒ a shared cyclic axis (feature reuse).
  3. **product-torus factorization** — project each cell onto each plane (θ_M, θ_D) and test
     ``circular_factorization``: a T² needs θ_M explained by month (not day) and θ_D by day (not month).
  4. **holonomy** — transport the day-fiber plane around the month-loop (`plane_frame_holonomy`): +1 ⇒
     orientable (torus), −1 ⇒ a twist (Klein).

Reuses the synthetic-validated M1 machinery (`saae.glue.bundle`, `saae.discover`).
Run: ``PYTHONPATH=src .venv/bin/python experiments/phase4/joint_topology.py [dir]``
"""

from __future__ import annotations

import json
import sys

import numpy as np

from saae.glue import fit_plane_frame, plane_frame_holonomy, circular_factorization, loop_holonomy
from saae.discover import subspace_relation, cyclic_agreement

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _plane_and_angles(reps):
    """Top-2 PCA plane V (2,d) of group means + each mean's in-plane angle + planarity."""
    C = reps - reps.mean(0)
    _, s, Vt = np.linalg.svd(C, full_matrices=False)
    V = Vt[:2]
    co = C @ V.T
    planarity = float((s[:2] ** 2).sum() / (s ** 2).sum())
    return V, np.arctan2(co[:, 1], co[:, 0]), planarity


def _order_quality(angles, n):
    """1.0 if the means fall in calendar order around the circle (up to rotation/reflection), via cyclic agreement."""
    return cyclic_agreement(np.argsort(angles), np.arange(n))


def analyze_layer(Xmonth, Xday, month_labels, day_labels):
    """Xmonth = month-token residuals, Xday = day-token residuals (each 84×d at one layer)."""
    # each circle from its OWN concept token (the clean position), averaged over the other factor
    month_means = np.stack([Xmonth[month_labels == m].mean(0) for m in range(12)])
    day_means = np.stack([Xday[day_labels == d].mean(0) for d in range(7)])
    Vm, ang_m, plan_m = _plane_and_angles(month_means)
    Vd, ang_d, plan_d = _plane_and_angles(day_means)
    qm, qd = _order_quality(ang_m, 12), _order_quality(ang_d, 7)

    # per-cell angle at each concept token — cross-term = does the co-present OTHER factor leak in?
    gm, gd = Xmonth.mean(0), Xday.mean(0)
    tM = np.arctan2(((Xmonth - gm) @ Vm.T)[:, 1], ((Xmonth - gm) @ Vm.T)[:, 0])
    tD = np.arctan2(((Xday - gd) @ Vd.T)[:, 1], ((Xday - gd) @ Vd.T)[:, 0])
    fact = {"M|month": circular_factorization(tM, month_labels), "M|day": circular_factorization(tM, day_labels),
            "D|day": circular_factorization(tD, day_labels), "D|month": circular_factorization(tD, month_labels)}

    sub = subspace_relation(Vm.T, Vd.T)
    # day-fiber plane (day token) transported around the month loop → orientation holonomy (day-token weakly sees month)
    fiber_planes = [fit_plane_frame(Xday[month_labels == m]) for m in range(12)]
    holo = plane_frame_holonomy(fiber_planes)
    return {"plan_m": plan_m, "plan_d": plan_d, "order_m": qm, "order_d": qd,
            "min_angle": sub["min_angle_deg"], "max_angle": sub["max_angle_deg"],
            "fact": fact, "holonomy": holo, "Vm": Vm, "Vd": Vd,
            "month_means": month_means, "day_means": day_means, "ang_m": ang_m, "ang_d": ang_d}


def verdict(r):
    both_circles = r["order_m"] > 0.7 and r["order_d"] > 0.7
    orthogonal = r["min_angle"] > 55
    independent = r["fact"]["M|day"] < 0.3 and r["fact"]["D|month"] < 0.3   # the co-present factor doesn't leak
    if not both_circles:
        return "MARGINALS NOT BOTH CIRCLES — joint read not well-posed (which marginal failed below)"
    if not independent:
        return ("ENTANGLED — the co-present factor leaks into the other's angle (cross-term high): "
                "the cycles are NOT independently represented")
    if orthogonal and r["holonomy"] > 0:
        return "PRODUCT TORUS T² — independent orthogonal circles (month⊥day), each invariant to the other"
    if not orthogonal:
        return "SHARED SUBSPACE — independent angles but the planes reuse a common axis (∠ < 55°), not a clean ⊥ T²"
    return "TWISTED — independent & circular but holonomy −1 (Klein-like) around the month loop"


def main(path="experiments/phase4/output"):
    X_all = np.load(f"{path}/joint_acts.npy")            # (84, 2, L, 4096): pos 0 = day-token, 1 = month-token
    ml = np.load(f"{path}/month_labels.npy"); dl = np.load(f"{path}/day_labels.npy")
    L = X_all.shape[2]
    print(f"loaded joint_acts {X_all.shape} · {len(ml)} cells (12 months × 7 days), concept-token positions")
    layers = list(range(2, L, 2))
    res = {ell: analyze_layer(X_all[:, 1, ell, :].astype(np.float64), X_all[:, 0, ell, :].astype(np.float64),
                              ml, dl) for ell in layers}
    best = max(layers, key=lambda e: res[e]["order_m"] * res[e]["plan_m"] + res[e]["order_d"] * res[e]["plan_d"])
    r = res[best]

    print(f"\n{'='*78}\nJOINT TOPOLOGY — months × days-of-week (best layer L{best})\n{'='*78}")
    print(f"  marginals: month circle planarity {r['plan_m']:.2f} order {r['order_m']:.2f} | "
          f"day circle planarity {r['plan_d']:.2f} order {r['order_d']:.2f}")
    print(f"  subspace : month-plane vs day-plane principal angles {r['min_angle']:.0f}°–{r['max_angle']:.0f}° "
          f"({'orthogonal' if r['min_angle']>55 else 'SHARED axis'})")
    print(f"  factorize: θ_month |month={r['fact']['M|month']:.2f} |day={r['fact']['M|day']:.2f}   "
          f"θ_day |day={r['fact']['D|day']:.2f} |month={r['fact']['D|month']:.2f}   (T²: own≫other)")
    print(f"  holonomy : day-fiber around month-loop = {r['holonomy']:+.0f}  "
          f"({'orientable' if r['holonomy']>0 else 'TWIST/Klein'})")
    print(f"\n  VERDICT: {verdict(r)}")
    print(f"\n  layer sweep (order_m, order_d, min∠, holonomy):")
    for ell in layers:
        e = res[ell]
        print(f"   L{ell:>2}: om {e['order_m']:.2f} od {e['order_d']:.2f} ∠ {e['min_angle']:>4.0f}° h {e['holonomy']:+.0f}")

    _plot(r, best, path)
    json.dump({"best_layer": best, "verdict": verdict(r),
               **{k: (float(r[k]) if k in ("plan_m", "plan_d", "order_m", "order_d", "min_angle",
                                           "max_angle", "holonomy") else r[k])
                  for k in ("plan_m", "plan_d", "order_m", "order_d", "min_angle", "max_angle", "holonomy")},
               "factorization": r["fact"]}, open(f"{path}/joint_topology.json", "w"), indent=2)
    print(f"\nsaved {path}/joint_topology.json")
    return r


def _plot(r, best, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
    for a, V, means, names, ttl, cmap in [
        (ax[0], r["Vm"], r["month_means"], MONTHS, "month circle", plt.cm.twilight),
        (ax[1], r["Vd"], r["day_means"], DAYS, "day-of-week circle", plt.cm.hsv)]:
        C = means - means.mean(0); co = C @ V.T
        a.scatter(co[:, 0], co[:, 1], c=cmap(np.linspace(0, 1, len(means))), s=200, zorder=3,
                  edgecolors="k", linewidths=0.5)
        for k, nm in enumerate(names):
            a.annotate(nm, co[k], fontsize=8, ha="center", va="center", fontweight="bold")
        a.set_title(f"{ttl}  (order {(_order_quality(np.arctan2(co[:,1],co[:,0]), len(means))):.2f})", fontsize=10)
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    f = r["fact"]
    bars = ["θM|month", "θM|day", "θD|day", "θD|month"]
    vals = [f["M|month"], f["M|day"], f["D|day"], f["D|month"]]
    ax[2].bar(bars, vals, color=["tab:green", "tab:red", "tab:green", "tab:red"])
    ax[2].axhline(0.6, ls="--", c="0.5", lw=1); ax[2].set_ylim(0, 1)
    ax[2].set_title(f"factorization (own≫other ⇒ T²)\nsubspace ∠ {r['min_angle']:.0f}° · holonomy {r['holonomy']:+.0f}",
                    fontsize=10)
    ax[2].tick_params(axis="x", labelsize=8)
    fig.suptitle(f"Joint topology months × days in Llama-2-7b (L{best}): {verdict(r)[:60]}", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(f"{path}/joint_topology.png", dpi=140)
    print(f"saved {path}/joint_topology.png")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
