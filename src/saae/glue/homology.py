"""Integer cellular homology — the 2-cells / H² extension of the glue layer.

The 1-complex sheaf engine (`sheaf.py`) stops at H¹.  This adds the rest of the chain complex: a
graded ``ChainComplex`` over Z with boundary maps ``∂₁,∂₂,∂₃,…`` whose homology gives full Betti
numbers (b₂, b₃, …) **and integer torsion**.  Torsion is where orientability lives: a closed
non-orientable n-manifold has no Z fundamental class (b_n = 0) and carries Z/2 in H_{n-1} — a sharp,
integer signature, not a per-loop sign.  ``tensor`` builds product manifolds from factor complexes
(the union-of-manifolds product structure), so the M2-geo 3-manifolds are assembled from circles and
the Klein bottle.  The kernel is ``smith_normal_form`` (invariant factors → Betti + torsion).

Standard cellular homology (e.g. Munkres, *Elements of Algebraic Topology*); SNF is the classical
integer diagonalisation.
"""

from __future__ import annotations

import numpy as np


def smith_normal_form(M) -> list[int]:
    """Invariant factors (positive, ``d₁ | d₂ | …``) of an integer matrix — the nonzero SNF diagonal.

    Diagonalises ``M`` by integer row/column operations; the invariant factors give the homology of
    the cokernel (those ``> 1`` are torsion coefficients).  E.g. ``diag(2,3) → [1,6]`` since
    ``Z/2 ⊕ Z/3 ≅ Z/6``.
    """
    A = np.array(M, dtype=np.int64)
    if A.size == 0:
        return []
    m, n = A.shape
    invariants: list[int] = []
    t = 0
    while t < m and t < n:
        if not A[t:, t:].any():
            break
        while True:
            sub = np.abs(A[t:, t:])
            sub[sub == 0] = np.iinfo(np.int64).max               # ignore zeros when finding the pivot
            pi, pj = np.unravel_index(int(np.argmin(sub)), sub.shape)
            pi, pj = pi + t, pj + t
            A[[t, pi]] = A[[pi, t]]                              # move smallest |entry| to (t,t)
            A[:, [t, pj]] = A[:, [pj, t]]
            if A[t, t] < 0:
                A[t, :] = -A[t, :]
            piv = A[t, t]
            done = True
            for i in range(t + 1, m):                           # reduce column t
                if A[i, t]:
                    A[i, :] -= (A[i, t] // piv) * A[t, :]
                    done = done and A[i, t] == 0
            for j in range(t + 1, n):                           # reduce row t
                if A[t, j]:
                    A[:, j] -= (A[t, j] // piv) * A[:, t]
                    done = done and A[t, j] == 0
            if done:                                            # row/col cleared; enforce divisibility
                bad = next(((i, j) for i in range(t + 1, m) for j in range(t + 1, n)
                            if A[i, j] % A[t, t]), None)
                if bad is None:
                    break
                A[t, :] += A[bad[0], :]                          # pull a non-divisible entry into row t
        invariants.append(int(abs(A[t, t])))
        t += 1
    return invariants


def _rank(B) -> int:
    return int(np.linalg.matrix_rank(B.astype(float))) if B is not None and B.size else 0


class ChainComplex:
    """A chain complex over Z: ``boundaries[n]`` is ``∂ₙ : Cₙ → C_{n-1}`` (shape ``dims[n-1]×dims[n]``)."""

    def __init__(self, dims, boundaries):
        self.dims = list(dims)
        self.bd = {int(k): np.array(v, dtype=np.int64) for k, v in boundaries.items()}

    def _d(self, n):
        return self.bd.get(n)

    def betti(self, n: int) -> int:
        """dim H_n ⊗ Q = dim ker ∂ₙ − rank ∂_{n+1}."""
        if n < 0 or n >= len(self.dims):
            return 0
        return self.dims[n] - _rank(self._d(n)) - _rank(self._d(n + 1))

    def homology(self, n: int):
        """(Betti number, torsion coefficients) of H_n over Z."""
        d_next = self._d(n + 1)
        torsion = [d for d in smith_normal_form(d_next if d_next is not None else [[]]) if d > 1]
        return self.betti(n), torsion

    def euler_characteristic(self) -> int:
        return sum((-1) ** n * self.dims[n] for n in range(len(self.dims)))

    def verify(self) -> bool:
        """Check ``∂ₙ ∂_{n+1} = 0`` for all n."""
        for n in range(1, len(self.dims)):
            a, b = self._d(n), self._d(n + 1)
            if a is not None and b is not None and a.size and b.size and (a @ b).any():
                return False
        return True


def tensor(C: ChainComplex, D: ChainComplex) -> ChainComplex:
    """Tensor product of chain complexes: ``(C⊗D)_n = ⊕_{i+j=n} C_i ⊗ D_j`` (the product manifold).

    Boundary by the Koszul rule ``∂(a⊗b) = ∂a⊗b + (−1)^{|a|} a⊗∂b``.
    """
    N = (len(C.dims) - 1) + (len(D.dims) - 1)
    basis = {p: [(i, a, j, b)
                 for i in range(len(C.dims)) for j in range(len(D.dims)) if i + j == p
                 for a in range(C.dims[i]) for b in range(D.dims[j])]
             for p in range(N + 1)}
    dims = [len(basis[p]) for p in range(N + 1)]
    index = {p: {key: idx for idx, key in enumerate(cells)} for p, cells in basis.items()}
    bd = {}
    for p in range(1, N + 1):
        M = np.zeros((dims[p - 1], dims[p]), dtype=np.int64)
        for col, (i, a, j, b) in enumerate(basis[p]):
            if i >= 1 and C.bd.get(i) is not None:
                for ap, coef in enumerate(C.bd[i][:, a]):
                    if coef:
                        M[index[p - 1][(i - 1, ap, j, b)], col] += coef
            if j >= 1 and D.bd.get(j) is not None:
                sign = -1 if i % 2 else 1
                for bp, coef in enumerate(D.bd[j][:, b]):
                    if coef:
                        M[index[p - 1][(i, a, j - 1, bp)], col] += sign * coef
        bd[p] = M
    return ChainComplex(dims, bd)


# ── minimal CW complexes (boundary maps over Z) ───────────────────────────────
def circle() -> ChainComplex:
    """S¹: 1 vertex, 1 edge (loop) — ∂₁ = 0."""
    return ChainComplex([1, 1], {1: np.zeros((1, 1), dtype=np.int64)})


def torus() -> ChainComplex:
    """T²: 1 vertex, 2 edges a,b, 1 face aba⁻¹b⁻¹ — ∂₂ = 0 (orientable)."""
    return ChainComplex([1, 2, 1], {1: np.zeros((1, 2), dtype=np.int64),
                                     2: np.zeros((2, 1), dtype=np.int64)})


def klein_bottle() -> ChainComplex:
    """Klein bottle: face abab⁻¹ ⇒ ∂₂ = (2,0)ᵀ — the 2 is the non-orientability (Z/2 torsion)."""
    return ChainComplex([1, 2, 1], {1: np.zeros((1, 2), dtype=np.int64),
                                     2: np.array([[2], [0]], dtype=np.int64)})


def sphere() -> ChainComplex:
    """S²: 1 vertex, 1 face (no edges)."""
    return ChainComplex([1, 0, 1], {1: np.zeros((1, 0), dtype=np.int64),
                                     2: np.zeros((0, 1), dtype=np.int64)})


def rp2() -> ChainComplex:
    """RP²: 1 vertex, 1 edge, 1 face aa ⇒ ∂₂ = (2) — Z/2 in H₁."""
    return ChainComplex([1, 1, 1], {1: np.zeros((1, 1), dtype=np.int64),
                                     2: np.array([[2]], dtype=np.int64)})
