"""Reframed Milestone 2 — compositional topology of ≥3 glued concepts (the concept nerve).

Beyond the pairwise base-cover of M1: here the nerve has a vertex per concept and an edge per
*co-firing* pair, and we read the topology of the whole concept graph.  Sparsity is essential —
each sample co-fires only one pair, so concepts are never globally pinned and the pairwise phase
couplings compose with a genuine, un-gaugeable holonomy around cycles (frustration frozen by
sparsity).  Each concept gets an R² stalk; each edge the measured O(2) transport; the cellular
sheaf's (H⁰,H¹) classifies the compositional structure — the ≥3-concept lift of M1's cylinder/Möbius.

    tree                   (2,0)   no compositional loop
    consistent cycle       (2,2)   a global phase assignment exists
    rotation-frustrated    (0,0)   SO(2) winding defect — no global phase
    reflection-frustrated  (1,1)   non-orientable composition (Möbius on the concept graph)
    two consistent loops   (2,4)   H¹ rank 2 — the engine counts multiple compositional cycles

Run: ``PYTHONPATH=src .venv/bin/python experiments/phase1/concept_nerve.py``
"""

from __future__ import annotations

import numpy as np

from saae.data.superposition import make_coactivation_data
from saae.glue import coactivation_nerve, connection_sheaf

# potentials α give globally-consistent offsets φ_ij = α_j − α_i (used to build closing cycles)
SCENARIOS = [
    ("tree",            3, [(0, 1, 1, 0.5), (1, 2, 1, -0.8)],                 (2, 0),
     "no compositional loop"),
    ("consistent",      3, [(0, 1, 1, 0.6), (1, 2, 1, -1.3), (2, 0, 1, 0.7)], (2, 2),
     "global phase exists"),
    ("frustrated-rot",  3, [(0, 1, 1, 0.6), (1, 2, 1, -1.3), (2, 0, 1, 2.2)], (0, 0),
     "SO(2) defect — no global phase"),
    ("frustrated-refl", 3, [(0, 1, -1, 0.6), (1, 2, 1, -1.3), (2, 0, 1, 0.7)], (1, 1),
     "non-orientable (Möbius on concept graph)"),
    ("two-loops",       4, [(0, 1, 1, 0.5), (1, 2, 1, -0.8), (2, 0, 1, 0.3),
                            (2, 3, 1, 1.4), (3, 0, 1, -1.1)],                  (2, 4),
     "two consistent loops — H¹ rank 2"),
]


def run(name, n_concepts, couplings, seed=0):
    rng = np.random.default_rng(seed)
    out = make_coactivation_data(n_concepts, 64, 36000, rng, couplings)
    edges, transports = coactivation_nerve(out["X"], out["Vs"], out["active"])
    coh = connection_sheaf(n_concepts, edges, transports).cohomology(rtol=1e-2)
    return len(edges), coh


def main() -> bool:
    print("=== Reframed milestone 2: compositional topology of the concept nerve ===")
    print(f"{'scenario':<17}{'concepts':<10}{'edges':<7}{'(H⁰,H¹)':<10}{'reading'}")
    ok = True
    for name, n_concepts, couplings, expect, reading in SCENARIOS:
        n_edges, coh = run(name, n_concepts, couplings)
        ok = ok and (coh == expect)
        flag = "" if coh == expect else f"  != expected {expect}"
        print(f"{name:<17}{n_concepts:<10}{n_edges:<7}{str(coh):<10}{reading}{flag}")
    print(f"\nMilestone-2 gate: {'PASS' if ok else 'NEEDS WORK'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
