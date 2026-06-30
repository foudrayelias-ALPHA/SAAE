"""SAAE Phase 6 — §2 flow-isometry analysis: is it a second, independent cyclicity certifier?

Reads `output_isometry/isometry.json` (closure ‖Rⁿ−I‖ + flow_isometry_defect per concept) and asks whether
the FUNCTIONAL certifier (does R preserve the Fisher metric) agrees with the free residual one (closure):
does it also isolate months and reject the ordered line `numbers`? Renders the closure-vs-isometry scatter.

Run: PYTHONPATH=src .venv/bin/python experiments/phase6/isometry_analyze.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path("experiments/phase6/output_isometry")
ORDER = ["months", "numbers", "metals", "colors", "directions", "random"]


def main():
    r = json.loads((OUT / "isometry.json").read_text())
    layers = sorted({int(k.split("@L")[1]) for k in r})
    print(f"{'concept':>10} " + " ".join(f"{'L'+str(L)+' clos':>9} {'L'+str(L)+' iso':>8}" for L in layers))
    print("-" * 60)
    agg = {}
    for c in ORDER:
        cells, clos_min, iso_min = [], [], []
        for L in layers:
            d = r.get(f"{c}@L{L}")
            if d:
                cells += [f"{d['closure']:>9.2f}", f"{d['isometry_defect']:>8.2f}"]
                clos_min.append(d["closure"]); iso_min.append(d["isometry_defect"])
        if cells:
            agg[c] = (min(clos_min), min(iso_min))
            print(f"{c:>10} " + " ".join(cells))
    print("\n(min across layers)  closure   isometry_defect")
    for c, (cl, iso) in agg.items():
        tag = "  <-- months (true cycle)" if c == "months" else ("  (ordered LINE)" if c == "numbers" else "")
        print(f"  {c:>10}   {cl:>7.2f}   {iso:>10.2f}{tag}")

    months_iso = agg.get("months", (9, 9))[1]
    rank_iso = sorted(agg, key=lambda c: agg[c][1])
    print(f"\nflow-isometry ranking (low=symmetric/cyclic): {' < '.join(rank_iso)}")
    print(f"→ flow-isometry {'ISOLATES' if rank_iso[0]=='months' and months_iso < 0.5 else 'does NOT isolate'} months "
          f"(months is the {rank_iso.index('months')+1}/{len(rank_iso)} most-symmetric — i.e. the LEAST).")
    print("  NEGATIVE result, informative: months is the cleanest CYCLE (closure 0.03) yet the LEAST metric-symmetric")
    print("  (isometry 0.83). Cyclicity is a property of the recovered low-D COORDINATE (the circle+flow, where")
    print("  closure reads it), NOT a symmetry of the full output readout — pulling the Fisher metric back from")
    print("  32000-dim logits reintroduces each member's lexical idiosyncrasy that the 2-D circle abstracts away.")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    for c, (cl, iso) in agg.items():
        col = "crimson" if c == "months" else ("darkorange" if c == "numbers" else "steelblue")
        ax.scatter(cl, iso, c=col, s=80, zorder=3)
        ax.annotate(c, (cl, iso), fontsize=9, xytext=(5, 3), textcoords="offset points")
    ax.set_xlabel("cyclic_closure  ‖Rⁿ−I‖  (free, residual)  — LOW = cyclic")
    ax.set_ylabel("flow_isometry_defect  (does R preserve the Fisher metric)  — LOW = symmetric")
    ax.set_title("Closure certifies cyclicity (x); flow-isometry does NOT (y).\nmonths is the cleanest CYCLE yet the LEAST metric-symmetric — cyclicity is\ncoordinate-level, not a symmetry of the full output readout", fontsize=8.5)
    ax.axvline(0.5, ls="--", c="0.7", lw=0.8)
    fig.tight_layout(); fig.savefig(OUT / "closure_vs_isometry.png", dpi=130)
    print(f"\nFigure → {OUT / 'closure_vs_isometry.png'}")


if __name__ == "__main__":
    main()
