"""Cellular sheaves on graphs and their cohomology — the ``/glue`` module.

A cellular sheaf (Hansen & Gebhart 2020, arXiv:2012.06333; Bodnar et al. 2022,
arXiv:2202.04579) assigns a vector space (stalk) to each vertex and edge of a graph,
plus a linear restriction map ``F_{v⊴e}: F(v) → F(e)`` for each incident (vertex, edge).
The degree-0 coboundary ``δ⁰: C⁰ → C¹`` acts on an oriented edge ``e=(u,v)`` by

    (δx)_e = F_{v⊴e} x_v − F_{u⊴e} x_u,

and the sheaf Laplacian is ``L_F = δ⁰ᵀ δ⁰``.  A graph is a 1-dimensional CW complex (no
2-cells), so

    H⁰ = ker δ⁰   (global sections / harmonic 0-cochains, = ker L_F),
    H¹ = coker δ⁰ = C¹ / im δ⁰,
    dim H⁰ = dim C⁰ − rank δ⁰,   dim H¹ = dim C¹ − rank δ⁰.

The Möbius-vs-cylinder test is the rank-1 (line-bundle) case on a cycle: trivial
restriction maps (cylinder) give ``H⁰=H¹=1`` and a zero Laplacian eigenvalue; a single
sign flip (Möbius, holonomy −1) gives ``H⁰=H¹=0`` and a strictly positive spectrum.  The
sign flip is the obstruction class — the first Stiefel–Whitney class ``w₁ ∈ H¹(S¹; Z/2)``.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class CellularSheaf:
    n_vertices: int
    edges: list[tuple[int, int]]                       # oriented (u, v)
    vertex_dim: int
    edge_dim: int
    # per edge: (F_{u⊴e}, F_{v⊴e}), each (edge_dim, vertex_dim)
    restriction: list[tuple[np.ndarray, np.ndarray]]

    def coboundary(self) -> np.ndarray:
        """δ⁰: C⁰ → C¹ as a (n_edges·edge_dim, n_vertices·vertex_dim) matrix."""
        E, de, dv = len(self.edges), self.edge_dim, self.vertex_dim
        delta = np.zeros((E * de, self.n_vertices * dv))
        for ei, (u, v) in enumerate(self.edges):
            Fu, Fv = self.restriction[ei]
            rows = slice(ei * de, (ei + 1) * de)
            delta[rows, u * dv:(u + 1) * dv] -= Fu
            delta[rows, v * dv:(v + 1) * dv] += Fv
        return delta

    def laplacian(self) -> np.ndarray:
        """Sheaf Laplacian L_F = δ⁰ᵀ δ⁰."""
        d = self.coboundary()
        return d.T @ d

    def cohomology(self, rtol: float | None = None) -> tuple[int, int]:
        """(dim H⁰, dim H¹) over the reals.

        ``rtol`` sets a relative singular-value cutoff for the rank — pass it when the restriction
        maps are *measured* (noisy) so a near-zero singular value (an approximate global section)
        is counted as a true one; leave ``None`` for exact (constructed) restriction maps.
        """
        d = self.coboundary()
        if not d.size:
            return d.shape[1], d.shape[0]
        if rtol is None:
            rank = int(np.linalg.matrix_rank(d))
        else:
            s = np.linalg.svd(d, compute_uv=False)
            rank = int((s > rtol * s.max()).sum())
        return d.shape[1] - rank, d.shape[0] - rank

    def spectral_gap(self) -> float:
        """Smallest eigenvalue of L_F (0 ⇔ a nonzero global section / harmonic cochain exists)."""
        return float(np.linalg.eigvalsh(self.laplacian()).min())


def constant_sheaf(n_vertices: int, edges, dim: int = 1) -> CellularSheaf:
    """All stalks R^dim, all restriction maps the identity ⇒ L_F = (graph Laplacian) ⊗ I_dim."""
    eye = np.eye(dim)
    restr = [(eye.copy(), eye.copy()) for _ in edges]
    return CellularSheaf(n_vertices, list(edges), dim, dim, restr)


def line_bundle_cycle(n: int, twist: bool = False) -> CellularSheaf:
    """O(1) line bundle on the n-cycle: every restriction map +1, one flipped to −1 if ``twist``.

    ``twist=False`` → cylinder (holonomy +1); ``twist=True`` → Möbius band (holonomy −1).
    """
    edges = [(i, (i + 1) % n) for i in range(n)]
    one = np.array([[1.0]])
    restr = [(one.copy(), one.copy()) for _ in edges]
    if twist:
        restr[-1] = (one.copy(), -one.copy())          # flip the closing edge's head map
    return CellularSheaf(n, edges, 1, 1, restr)


def holonomy(sheaf: CellularSheaf) -> float:
    """Product of restriction-map determinant ratios around the edges (the O(1) holonomy).

    For a single oriented cycle of 1-dim stalks this is ±1 — the obstruction class — and is
    +1 iff a nonzero global section exists (cylinder), −1 for the Möbius twist.
    """
    h = 1.0
    for Fu, Fv in sheaf.restriction:
        h *= float(np.linalg.det(Fv)) / float(np.linalg.det(Fu))
    return h


def cycle_sheaf_from_signs(signs) -> CellularSheaf:
    """Cycle sheaf whose edge restriction maps are the given O(1) signs (±1).

    Holonomy = product of the signs: an even number of −1s is orientable (cylinder, H¹=1),
    an odd number is the twist (Möbius, H¹=0).
    """
    n = len(signs)
    edges = [(i, (i + 1) % n) for i in range(n)]
    one = np.array([[1.0]])
    restr = [(one.copy(), np.array([[float(np.sign(s))]])) for s in signs]
    return CellularSheaf(n, edges, 1, 1, restr)


def connection_sheaf(n_vertices: int, edges, transports) -> CellularSheaf:
    """R²-stalk sheaf over a concept graph: edge ``(u,v)`` carries restriction ``(I, g_{uv})``.

    A global section ``x`` (with ``g_{uv} x_v = x_u`` along every edge) is a globally-consistent
    assignment of frames to concepts; it survives only where the connection's holonomy around a
    cycle fixes a vector.  For one independent cycle the signature is
    ``(H⁰,H¹) = (2,2)`` trivial holonomy (consistent), ``(1,1)`` a reflection (non-orientable —
    the Möbius obstruction on the concept graph), ``(0,0)`` a nonzero rotation (an SO(2) winding
    defect); a tree (no cycle) gives ``(2,0)``.  Each ``g`` is a 2×2 O(2) transport (rotation or
    reflection); per-concept frame gauge cancels in the cyclic product, so the signature is
    gauge-invariant.  This is the ≥3-concept lift of ``line_bundle_cycle`` (1-dim stalks → R²).
    """
    eye = np.eye(2)
    restr = [(eye.copy(), np.asarray(g, dtype=float)) for g in transports]
    return CellularSheaf(n_vertices, list(edges), 2, 2, restr)


def procrustes_orientation(zi: np.ndarray, zj: np.ndarray) -> float:
    """Orientation relationship (±1) of two charts on their shared points.

    Orthogonal Procrustes finds the best ``O(k)`` map aligning ``zi → zj``; its determinant
    sign is +1 if the two charts agree on orientation, −1 if reversed.  Gauge-invariant: each
    chart's arbitrary internal handedness cancels in the product around a cycle.
    """
    from scipy.linalg import orthogonal_procrustes

    R, _ = orthogonal_procrustes(zi - zi.mean(0), zj - zj.mean(0))
    return float(np.sign(np.linalg.det(R)))


def frame_holonomy(frames: np.ndarray) -> float:
    """Holonomy (±1) of a fiber direction sampled around a closed loop.

    ``frames`` is ``(m, dim)`` with the first and last samples at the SAME loop point
    (φ=0 and φ=2π).  We parallel-transport by continuity — flipping each frame to agree with
    the previous one — then compare the final transported frame to the first: ``+1`` if it
    returns to itself, ``−1`` if it comes back reversed (the Möbius obstruction / first
    Stiefel–Whitney class).  This handles a smooth half-turn (→ −1) as well as abrupt sign
    noise, so it can be applied to a *learned* chart's fiber frame, not just an analytic one.
    """
    F = np.asarray(frames, dtype=float)
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    cur = F[0]
    for i in range(1, len(F)):
        cur = F[i] if np.dot(F[i], cur) >= 0 else -F[i]
    return float(np.sign(np.dot(cur, F[0])))
