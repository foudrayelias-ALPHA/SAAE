"""Unsupervised manifold discovery — find cyclic features in an activation cloud with no labels."""

from .ring import (
    ring_score,
    max_angular_gap,
    cosine_components,
    mutual_knn_components,
    pca_reduce,
    subspace_relation,
)
from .cycle import (
    project_top2,
    flow_map,
    flow_consistency,
    cyclic_agreement,
    order_stability,
    cycle_score,
)

__all__ = ["ring_score", "max_angular_gap", "cosine_components", "mutual_knn_components",
           "pca_reduce", "subspace_relation",
           "project_top2", "flow_map", "flow_consistency", "cyclic_agreement",
           "order_stability", "cycle_score"]
