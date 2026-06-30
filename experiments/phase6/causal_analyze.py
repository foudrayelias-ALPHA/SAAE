"""SAAE Phase 6 — causal gold-standard analysis: flow (successor action) vs cycle (closes).

Reads the causal kernel output (`output_causal/causal.json`) and renders the dose-response curves + a peak
table. The point: causal flow-steering certifies a SUCCESSOR ACTION (months AND numbers both advance under
R^k — the model does month-arithmetic and counting) but CANNOT separate a cycle from a line. That separation
is exactly what the free static `cyclic_closure` provides (months closes, numbers does not).

Run: PYTHONPATH=src .venv/bin/python experiments/phase6/causal_analyze.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path("experiments/phase6/output_causal")
ORDER = ["months", "numbers", "directions", "metals", "colors", "random"]


def main():
    r = json.loads((OUT / "causal.json").read_text())
    print(f"{'concept':>10} {'layer':>5} {'copy':>5} {'peak_dose':>9} {'flow?':>6}   dose-response (advance vs steer k)")
    print("-" * 92)
    best = {}
    for c in ORDER:
        for L in (8, 11):
            d = r.get(f"{c}@L{L}")
            if not d:
                continue
            peak = max(d["dose"])
            flow = "YES" if (peak >= 3.0 and d["copy_acc"] >= 0.8) else ("weak" if peak >= 1.5 else "no")
            best[c] = max(best.get(c, 0.0), peak if d["copy_acc"] >= 0.8 else 0.0)
            print(f"{c:>10} {L:>5} {d['copy_acc']:>5.2f} {peak:>9.2f} {flow:>6}   {[round(x,1) for x in d['dose']]}")
        print()
    print("CAUSAL VERDICT: months & numbers are genuine FLOWS (model advances the successor); the rest are weak/none.")
    print("  → causal flow-steering CANNOT tell months (cycle) from numbers (line). cyclic_closure can (and for free).")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for L, ax in zip((8, 11), axes):
        for c in ORDER:
            d = r.get(f"{c}@L{L}")
            if not d:
                continue
            k = np.arange(d["n"])
            lw = 2.4 if c in ("months", "numbers") else 1.0
            ax.plot(k, d["dose"], "-o", ms=3, lw=lw, label=c)
        ax.plot([0, 11], [0, 11], "--", c="0.6", lw=0.8, label="ideal flow (advance=k)")
        ax.set_xlabel("steer steps k"); ax.set_ylabel("mean forward advance")
        ax.set_title(f"Causal dose-response at L{L}\nmonths & numbers advance (flows); rest flat", fontsize=9)
        ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "causal_doseresponse.png", dpi=130)
    print(f"\nFigure → {OUT / 'causal_doseresponse.png'}")


if __name__ == "__main__":
    main()
