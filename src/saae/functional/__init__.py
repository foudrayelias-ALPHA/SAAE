"""Functional geometry — interpret the geometry the model's *computation* induces, not the point cloud.

SAAE Phase 3 hit the **precision wall**: geometric circular structure is cheap and ubiquitous (245 rings
certified, only `months` causal) — *circles are everywhere; geometry alone cannot certify cyclicity,
causality is the certifier*.  This package answers it by measuring concepts under the geometry the model's
own forward map imposes: the **pullback-Fisher metric** on the residual stream (how much each direction
moves the *output distribution*), and the **winding of the output trajectory** around a candidate ring
(does the model's prediction itself cycle, or merely change?).

- `metric` — the categorical-softmax Fisher information pulled back to the residual stream.
- `certify` — the functional-geometry certifier for a discovered ring (winding + tangent Fisher energy).

Lineage: the pullback-Fisher metric g = Jᵀ(diag p − ppᵀ)J is the FishBack metric (arXiv:2605.17231),
used there for *steering*; here it is used as a *certifier* (the open move flagged in the vault page
`Functional Geometry of LLM Computation`).  Winding of the output trajectory is the geometric form of the
Phase-3 causal flow-steering test.
"""

from .metric import softmax, fisher_quadratic, fisher_metric, hellinger_embed
from .certify import (
    functional_winding,
    winding_of_distributions,
    tangent_fisher_energy,
    cyclic_closure,
    flow_isometry_defect,
    certify_ring,
)

__all__ = [
    "softmax", "fisher_quadratic", "fisher_metric", "hellinger_embed",
    "functional_winding", "winding_of_distributions", "tangent_fisher_energy",
    "cyclic_closure", "flow_isometry_defect", "certify_ring",
]
