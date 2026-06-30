"""Integer cellular homology engine (Milestone: 2-cells / H²).

The first invariants past H¹: full Betti numbers (incl. b₂, b₃) and **integer torsion** — which is
where orientability lives (a non-orientable closed n-manifold has no Z top class and carries Z/2
torsion in H_{n-1}).  Smith normal form is the kernel and gets tested hardest; then the chain
complex on known cell complexes (surfaces) and the tensor product for the M2-geo 3-manifolds.
"""

import numpy as np

from saae.glue.homology import (
    smith_normal_form, ChainComplex, tensor,
    circle, torus, sphere, klein_bottle, rp2,
)


# ── Smith normal form: invariant factors with divisibility d₁|d₂|… ────────────
def test_snf_coprime_diagonal_merges():
    assert smith_normal_form([[2, 0], [0, 3]]) == [1, 6]       # Z/2⊕Z/3 ≅ Z/6


def test_snf_repeated_factor():
    assert smith_normal_form([[2, 0], [0, 2]]) == [2, 2]


def test_snf_divisibility_chain():
    assert smith_normal_form([[6, 0, 0], [0, 4, 0], [0, 0, 2]]) == [2, 2, 12]


def test_snf_rank_deficient_and_units():
    assert smith_normal_form([[1, 0], [0, 0]]) == [1]
    assert smith_normal_form([[2], [0]]) == [2]
    assert smith_normal_form([[0, 0], [0, 0]]) == []
    assert smith_normal_form(np.array([[2, 4], [6, 8]])) == [2, 4]   # general (non-diagonal)


# ── chain complex on closed surfaces (Betti + torsion) ────────────────────────
def _homology(C, top):
    return [C.homology(n) for n in range(top + 1)]


def test_torus_is_orientable_betti_1_2_1():
    assert _homology(torus(), 2) == [(1, []), (2, []), (1, [])]


def test_sphere_is_1_0_1():
    assert _homology(sphere(), 2) == [(1, []), (0, []), (1, [])]


def test_klein_bottle_has_Z2_torsion_and_no_top_class():
    # H₀=Z, H₁=Z⊕Z/2 (the torsion IS the non-orientability), H₂=0 (no Z fundamental class)
    assert _homology(klein_bottle(), 2) == [(1, []), (1, [2]), (0, [])]


def test_rp2_homology():
    assert _homology(rp2(), 2) == [(1, []), (0, [2]), (0, [])]


def test_boundary_squared_is_zero():
    for C in (torus(), klein_bottle(), rp2(), tensor(klein_bottle(), circle())):
        assert C.verify()


# ── tensor product = product manifold; the M2-geo 3-manifolds ─────────────────
def test_tensor_of_two_circles_is_the_torus():
    assert _homology(tensor(circle(), circle()), 2) == _homology(torus(), 2)


def test_three_torus_is_1_3_3_1_orientable():
    T3 = tensor(circle(), tensor(circle(), circle()))
    assert [T3.betti(n) for n in range(4)] == [1, 3, 3, 1]       # b₃=1 ⇒ orientable
    assert all(t == [] for _, t in [T3.homology(n) for n in range(4)])


def test_mixed_orientability_3manifold_klein_times_circle():
    # M2-geo "twist ∥A" = Klein(A,C) × S¹(B): non-orientable (b₃=0), Z/2 torsion present
    M = tensor(klein_bottle(), circle())
    assert [M.betti(n) for n in range(4)] == [1, 2, 1, 0]        # b₃=0 ⇒ non-orientable
    assert M.homology(1)[1] == [2] and M.homology(2)[1] == [2]   # Z/2 torsion in H₁ and H₂
