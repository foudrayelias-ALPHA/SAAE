"""SAAE Phase 6 — analysis / verdict for the §1 functional-geometry certifier (reads the Kaggle output).

Renders the months-vs-metals-vs-random table, the gate verdict (months is the ONLY functional cycle), and
the money figure: the model's output-distribution trajectory around each ring, embedded by Hellinger
(Fisher-Rao) geometry — **months winds once, metals does not**.  That single picture is the precision wall
dissolved: identical-looking point-cloud circles, separated by the geometry the computation induces.

Reuses the test-validated `saae.functional` certifier (winding recomputed offline from the saved output
distributions).  Run after fetching the Kaggle outputs into experiments/phase6/output/:
    PYTHONPATH=src .venv/bin/python experiments/phase6/certify.py [output_dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from saae.functional import hellinger_embed, winding_of_distributions

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/phase6/output")
CONCEPTS = ["months", "metals", "random"]


def main():
    res_path = OUT / "phase6.json"
    if not res_path.exists():
        print(f"No results at {res_path}.  Run the Kaggle job first:\n"
              f"  kaggle kernels push -p experiments/phase6/kaggle\n"
              f"  kaggle kernels output foudrayelias/saae-phase6-certify -p {OUT}")
        return
    results = json.loads(res_path.read_text())
    layers = sorted({int(k.split("@L")[1]) for k in results})

    # ── table ──
    print(f"\n{'layer':>5} {'concept':>8} {'winding':>8} {'energy':>10} {'salience':>9} {'functional':>11}")
    print("-" * 56)
    for layer in layers:
        for c in CONCEPTS:
            r = results.get(f"{c}@L{layer}")
            if r:
                print(f"{layer:>5} {c:>8} {r['winding']:>8.2f} {r['tangent_energy']:>10.3g} "
                      f"{r['salience']:>9.2f} {str(r['functional']):>11}")
        print()

    # ── gate: months functional somewhere AND metals/random never functional at that layer ──
    month_layers = [L for L in layers if results.get(f"months@L{L}", {}).get("functional")]
    best = max(month_layers, key=lambda L: results[f"months@L{L}"]["winding"], default=None)
    if best is None:
        print("GATE: FAIL — months never certified functional (check layer/template/eps).")
        return
    controls_clean = not any(results.get(f"{c}@L{best}", {}).get("functional") for c in ("metals", "random"))
    verdict = "PASS" if controls_clean else "PARTIAL"
    print(f"GATE: {verdict} — months functional at L{best} "
          f"(winding {results[f'months@L{best}']['winding']:.2f}); "
          f"controls functional at L{best}: "
          f"metals={results.get(f'metals@L{best}', {}).get('functional')}, "
          f"random={results.get(f'random@L{best}', {}).get('functional')}.")
    print("→ §1 reproduces the Phase-3 causal verdict from ONE metric." if controls_clean else
          "→ partial separation; the causal metric narrows but doesn't fully isolate at this setting.")

    # ── money figure: output-trajectory loops (months winds, metals doesn't) ──
    npz = OUT / "rings.npz"
    if not npz.exists():
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    data = np.load(npz)
    fig, axes = plt.subplots(1, len(CONCEPTS), figsize=(4 * len(CONCEPTS), 4))
    for ax, c in zip(axes, CONCEPTS):
        key = f"{c}@L{best}_P"
        if key not in data:
            continue
        P = data[key]                                              # (n, V) output dists, in loop order
        H = hellinger_embed(P); H = H - H.mean(0)
        _, _, Vt = np.linalg.svd(H, full_matrices=False)
        Y = H @ Vt[:2].T
        ax.plot(np.r_[Y[:, 0], Y[0, 0]], np.r_[Y[:, 1], Y[0, 1]], "-o", lw=1.5, ms=4)
        ax.scatter([0], [0], c="k", s=18, marker="+")
        ax.set_title(f"{c}  (winding {winding_of_distributions(P):.2f})")
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Output-distribution trajectory around each ring (Llama-2-7b, L{best})  —  "
                 f"|winding| per panel (a loop encircling + ⇒ ≈1); metals folds back, months & random loop",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "functional_certify.png", dpi=130)
    print(f"\nFigure → {OUT / 'functional_certify.png'}")


if __name__ == "__main__":
    main()
