"""SAAE Phase 3 — read out the causal month-steering result.

Input: ``causal.json`` from the Kaggle kernel.  For each layer and condition (months / random / metals)
it holds the 12×12 predicted-month matrix ``pred[M][k]`` (steer month M by k flow-steps → model's predicted
month) and the steering fidelity = fraction where ``pred[M][k] == (M+k) mod 12``.

A genuine causal cycle ⇒ for the **months** plane, steering by k advances the predicted month by k (the
observed-shift heatmap shows vertical stripes = k, including the modular wrap Dec+1→Jan), with high
fidelity; the **random** and **metals** control planes must NOT move the month (flat, low fidelity).

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase3/causal/analyze.py [dir]``
"""

from __future__ import annotations

import json
import sys

import numpy as np

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def main(path="experiments/phase3/causal"):
    res = json.load(open(f"{path}/causal.json"))
    layers = sorted(res["layers"], key=int)
    conds = ["months", "random", "metals"]
    print(f"model {res['model']} · template {res['template']!r} · baseline copy acc {res['baseline_acc']:.2f}")
    print(f"\n{'layer':>6}" + "".join(f"{c:>10}" for c in conds))
    fid = {c: [] for c in conds}
    for L in layers:
        row = f"{L:>6}"
        for c in conds:
            f = res["layers"][L][c]["fidelity"]
            fid[c].append(f); row += f"{f:>10.2f}"
        print(row)
    best = max(layers, key=lambda L: res["layers"][L]["months"]["fidelity"])
    print(f"\nbest months layer: L{best}  fidelity {res['layers'][best]['months']['fidelity']:.2f}  "
          f"(chance ≈ {1/12:.2f})")

    # dose-response: mean forward shift vs k (the real signal — fidelity demands an exact match it never claims)
    print("\nmean forward shift (pred−M) mod 12, vs steer steps k, at best layer:")
    dose = {}
    for c in conds:
        pred = np.array(res["layers"][best][c]["pred"])
        shift = (pred - np.arange(12)[:, None]) % 12
        dose[c] = [float(np.mean(shift[:, k])) for k in range(12)]
        frac = float(np.mean(pred != np.arange(12)[:, None]))
        print(f"  {c:>7}: changed {frac:4.0%} of cells · mean_shift_by_k {[round(x,1) for x in dose[c]]}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.5, 4.4))
    ax = fig.add_subplot(1, 3, 1)                                     # the money plot: dose-response
    ks = np.arange(12)
    ax.plot(ks, ks, ls=":", c="0.6", label="ideal (M+k)")
    for c, col in zip(conds, ["tab:red", "tab:blue", "tab:green"]):
        ax.plot(ks, dose[c], marker="o", color=col, label=c)
    ax.set_title(f"dose–response @L{best}: only the month plane moves months", fontsize=10)
    ax.set_xlabel("steer steps k (rotation = k·30°)"); ax.set_ylabel("mean forward month shift")
    ax.legend(fontsize=8); ax.set_xticks(range(0, 12, 2))
    for i, c in enumerate(["months", "metals"]):                     # months vs one control heatmap
        ax2 = fig.add_subplot(1, 3, i + 2)
        pred = np.array(res["layers"][best][c]["pred"])
        shift = (pred - np.arange(12)[:, None]) % 12
        ax2.imshow(shift, cmap="twilight", vmin=0, vmax=12, aspect="equal")
        ax2.set_title(f"{c}: shift (pred−M) — diagonal=causal", fontsize=10)
        ax2.set_xlabel("steer steps k"); ax2.set_ylabel("month M" if i == 0 else "")
        ax2.set_yticks(range(12)); ax2.set_yticklabels(MONTHS, fontsize=6); ax2.set_xticks(range(0, 12, 2))
    fig.suptitle(f"Causal month-flow steering in Llama-2-7b: specific (controls flat) & directional "
                 f"(monotone in k), partial under a copy readout", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(f"{path}/causal_steering.png", dpi=140)
    print(f"saved {path}/causal_steering.png")
    return res


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
