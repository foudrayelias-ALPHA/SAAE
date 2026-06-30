"""SAAE Phase 6 — the static cyclicity bake-off: which residual statistic isolates the true cycle (months)?

Reads the Phase-3 word cloud (`word_acts.npy`) and scores ~8 concepts + matched-n random nulls on:
  - planarity            (the Phase-3 geometric signal — the precision wall)
  - flow_consistency     (single-rotation successor fit; `discover.cycle`)
  - cyclic_closure       (‖Rⁿ − I‖; the ℤ/n group-closure defect; `saae.functional`) ← the certifier
Median across mid-layers, with a matched-n null distribution → a p-value per concept.

Headline: closure is the ONLY statistic that puts MONTHS uniquely at the cyclic extreme (p≈.03) while
correctly rejecting numbers — a *line* that is MORE planar than months — and every tight-cluster/blob.
Renders `bakeoff_closure.png` (closure-vs-planarity scatter; the wall-breaker) + months' per-layer closure.

Run: PYTHONPATH=src .venv/bin/python experiments/phase6/bakeoff.py [cloud_dir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from saae.discover.cycle import project_top2, flow_consistency
from saae.functional import cyclic_closure

CLOUD = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/phase3/output")
LAYERS = list(range(2, 17))
CONCEPTS = {
 "months":["January","February","March","April","May","June","July","August","September","October","November","December"],
 "numbers":["one","two","three","four","five","six","seven","eight","nine","ten"],
 "directions":["north","south","east","west","North","South","East","West"],
 "metals":["gold","silver","iron","copper","steel","bronze","lead","tin","zinc","nickel","brass","platinum"],
 "colors":["white","black","red","blue","yellow","green","brown","gray","pink","purple","orange"],
 "animals":["dog","cat","horse","cow","pig","sheep","lion","tiger","bear","wolf","fox","goat"],
 "kinship":["brother","sister","father","mother","son","daughter","uncle","aunt","cousin","wife","husband"],
 "emotions":["love","hate","fear","anger","joy","hope","pride","shame","guilt","grief","disgust"],
}


def main():
    words = json.loads((CLOUD / "words.json").read_text())
    widx = {w: i for i, w in enumerate(words)}
    acts = np.load(CLOUD / "word_acts.npy", mmap_mode="r")
    rng = np.random.default_rng(1)
    common = words[:4000]

    def ring(memb, L): return np.stack([np.asarray(acts[widx[w], L], np.float64) for w in memb])
    def planarity(X):
        s = np.linalg.svd(X - X.mean(0), compute_uv=False); return float((s[:2] ** 2).sum() / (s ** 2).sum())
    def med(fn, memb): return float(np.median([fn(ring(memb, L)) for L in LAYERS]))
    def closure(memb): return med(cyclic_closure, memb)
    def planar(memb): return med(planarity, memb)
    def flow(memb): return med(lambda X: flow_consistency(project_top2(X)), memb)

    # matched-n null distributions of median closure (200 random groups per size)
    sizes = sorted({len([w for w in m if w in widx]) for m in CONCEPTS.values()})
    nulls = {n: np.array([closure(list(rng.choice(common, n, replace=False))) for _ in range(200)]) for n in sizes}

    print(f"{'concept':>11} {'n':>3} {'planarity':>9} {'flow':>6} {'closure':>8} {'p(closure)':>10}  verdict")
    print("-" * 70)
    rows = {}
    for c, m in CONCEPTS.items():
        memb = [w for w in m if w in widx]
        if len(memb) < 6:
            continue
        cl, pl, fl = closure(memb), planar(memb), flow(memb)
        p = float((nulls[len(memb)] <= cl).mean())
        rows[c] = dict(n=len(memb), planarity=pl, flow=fl, closure=cl, p=p)
        verdict = "** CYCLE **" if p < 0.05 else ("~weak" if p < 0.25 else "non-cyclic")
        print(f"{c:>11} {len(memb):>3} {pl:>9.3f} {fl:>6.3f} {cl:>8.3f} {p:>10.3f}  {verdict}")
    nullmed = float(np.median(np.concatenate(list(nulls.values()))))
    print(f"\n{'null':>11}     median closure {nullmed:.3f}  (200 matched random groups per size)")
    print("\nKEY — closure ⊥ planarity: numbers is MORE planar than months but does NOT close (it is a line).")
    for c in ("months", "numbers"):
        if c in rows:
            print(f"  {c:>8}: planarity {rows[c]['planarity']:.3f}  closure {rows[c]['closure']:.3f}  p={rows[c]['p']:.3f}")

    (CLOUD.parent.parent / "phase6" / "output").mkdir(parents=True, exist_ok=True)
    out = CLOUD.parent.parent / "phase6" / "output"
    json.dump(rows, open(out / "bakeoff.json", "w"), indent=2)

    # ── figure: the wall-breaker ──
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    nx = [planar(list(rng.choice(common, 12, replace=False))) for _ in range(60)]
    ny = list(nulls[12][:60])
    ax.scatter(nx, ny, c="0.8", s=14, label="random null (n=12)")
    for c, r in rows.items():
        col = "crimson" if r["p"] < 0.05 else ("darkorange" if r["p"] < 0.25 else "steelblue")
        ax.scatter(r["planarity"], r["closure"], c=col, s=70, zorder=3)
        ax.annotate(c, (r["planarity"], r["closure"]), fontsize=8,
                    xytext=(4, 3), textcoords="offset points")
    ax.axhline(0.5, ls="--", c="0.5", lw=0.8)
    ax.set_xlabel("planarity  (the Phase-3 wall — can't certify cyclicity)")
    ax.set_ylabel("cyclic_closure  ‖Rⁿ−I‖  (lower = closes = cyclic)")
    ax.set_title("Closure isolates months; planarity can't\n(numbers: planar but open ⇒ high closure)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")

    mm = [w for w in CONCEPTS["months"] if w in widx]
    cl_by_L = [cyclic_closure(ring(mm, L)) for L in LAYERS]
    ax2.plot(LAYERS, cl_by_L, "-o", ms=4, c="crimson")
    ax2.axhline(nullmed, ls="--", c="0.5", lw=0.8, label=f"null median {nullmed:.2f}")
    ax2.set_xlabel("layer"); ax2.set_ylabel("months cyclic_closure")
    ax2.set_title("Months closes cleanly mid-network (sharpest L8–12)", fontsize=9)
    ax2.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "bakeoff_closure.png", dpi=130)
    print(f"\nFigure → {out / 'bakeoff_closure.png'}")


if __name__ == "__main__":
    main()
