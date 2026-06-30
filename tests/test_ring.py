"""Test-first coverage for the unsupervised ring finder (the discovery-stage novel math).

The certifier ``ring_score`` is the new piece beyond the weekday gate: it must flag a genuine circle
(b₁ = 1) with **no label/calendar order** to lean on.  A ring is (i) planar, (ii) *encircling* — the
points surround their centroid, no empty semicircle, so the loop is non-contractible — and (iii) round
& hollow.  These tests pin each discriminator: a clean ring and an *irregular* real-data-like ring both
pass, while an arc (fails encircling), a line (fails encircling + isotropy), a filled blob (fails
hollow), and a generic high-dim cluster (fails planar) are all rejected.  ``mutual_knn_components`` must
recover planted clusters and — crucially — keep a ring in ONE piece (k-means would shatter it).
"""

import numpy as np

from saae.discover.ring import (
    ring_score, max_angular_gap, cosine_components, mutual_knn_components, pca_reduce,
    subspace_relation,
)


def _plane(d, rng):
    """A random orthonormal 2-plane (d, 2) to embed planar shapes into R^d."""
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    return Q


def _ring(n, d, rng, R=3.0, noise=0.0, y_scale=1.0, r_jitter=0.0, ortho=0.0, ang=None):
    """n points on a (possibly elliptical, jittered) circle in a random 2-plane of R^d."""
    if ang is None:
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = R * (1.0 + r_jitter * rng.standard_normal(n))
    xy = np.stack([r * np.cos(ang), y_scale * r * np.sin(ang)], 1)
    B = _plane(d, rng)
    X = xy @ B.T + noise * rng.standard_normal((n, d))
    if ortho > 0:                                  # push variance OUT of the plane → lowers planarity
        N = rng.standard_normal((d, 2)); N -= B @ (B.T @ N)
        Q, _ = np.linalg.qr(N)
        X = X + ortho * (rng.standard_normal((n, 2)) @ Q.T)
    return X


# ── max_angular_gap: the encircling / b₁ primitive ────────────────────────────
def test_max_gap_small_when_points_surround_origin():
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    assert max_angular_gap(ang) < np.pi                      # full ring encircles → gap < π


def test_max_gap_at_least_pi_for_a_half_circle_arc():
    ang = np.linspace(0, np.pi, 12)                          # only a semicircle covered
    assert max_angular_gap(ang) >= np.pi - 1e-9             # the empty half is the largest gap


# ── ring_score: accept genuine rings ──────────────────────────────────────────
def test_clean_ring_is_certified():
    rng = np.random.default_rng(0)
    s = ring_score(_ring(24, 48, rng, noise=0.02))
    assert s["is_ring"] and s["encircles"]
    assert s["planarity"] > 0.95 and s["max_gap"] < np.pi and s["radius_cv"] < 0.1


def test_irregular_real_data_like_ring_still_passes():
    """The real day-circle was elliptical, radius-CV ≈ 0.39, planarity ≈ 0.72 — must NOT be rejected."""
    rng = np.random.default_rng(1)
    ang = np.linspace(0, 2 * np.pi, 7, endpoint=False) + 0.3 * rng.standard_normal(7)  # covers, but uneven
    s = ring_score(_ring(7, 40, rng, y_scale=0.72, r_jitter=0.22, ortho=1.6, ang=ang))
    assert s["is_ring"] and s["encircles"]
    assert 0.7 < s["planarity"] < 0.97                      # elliptical + out-of-plane noise, not a perfect circle
    assert 0.12 < s["radius_cv"] < 0.45                     # genuinely jittered radius (real day-circle ≈ 0.39)


# ── ring_score: reject the three impostors ────────────────────────────────────
def test_arc_is_rejected_fails_encircling():
    rng = np.random.default_rng(2)
    ang = np.linspace(0.0, np.pi, 24)                       # half circle: contractible (b₁ = 0)
    s = ring_score(_ring(24, 48, rng, noise=0.02, ang=ang))
    assert not s["is_ring"] and s["max_gap"] > 0.9 * np.pi  # the empty half is a ~π gap (contractible)


def test_line_is_rejected():
    rng = np.random.default_rng(3)
    t = np.linspace(-1, 1, 60)[:, None]
    B = _plane(32, rng)
    X = (t * np.array([[3.0, 0.0]])) @ B.T + 0.01 * rng.standard_normal((60, 32))
    s = ring_score(X)
    assert not s["is_ring"]                                 # 1-D in plane → isotropy ≈ 0 kills it
    assert s["isotropy"] < 0.2


def test_filled_blob_is_rejected_not_hollow():
    rng = np.random.default_rng(4)
    B = _plane(32, rng)
    X = (rng.standard_normal((300, 2))) @ B.T               # isotropic 2-D Gaussian: planar+round but FILLED
    s = ring_score(X)
    assert s["planarity"] > 0.95 and s["encircles"]         # it *looks* round and planar …
    assert not s["is_ring"]                                 # … but has no hole → rejected
    assert s["radius_cv"] > 0.5 or s["hollowness"] < 0.45


def test_generic_highdim_cluster_is_rejected_not_planar():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((24, 64))                       # isotropic in 64-D → ~no variance in any 2-plane
    s = ring_score(X)
    assert s["planarity"] < 0.3 and not s["is_ring"]        # ≈0.2 here vs ≥0.7 for a real ring


def test_score_orders_clean_above_irregular_above_arc():
    rng = np.random.default_rng(6)
    clean = ring_score(_ring(24, 48, rng, noise=0.02))["score"]
    irreg = ring_score(_ring(24, 48, rng, y_scale=0.7, r_jitter=0.25, ortho=1.0))["score"]
    arc = ring_score(_ring(24, 48, rng, noise=0.02, ang=np.linspace(0, np.pi, 24)))["score"]
    assert clean > irreg > arc


def test_ring_score_reports_coords_and_keys():
    rng = np.random.default_rng(7)
    s = ring_score(_ring(20, 16, rng, noise=0.02))
    for key in ("n", "planarity", "isotropy", "radius_cv", "hollowness",
                "max_gap", "encircles", "is_ring", "score", "coords", "angles"):
        assert key in s
    assert s["coords"].shape == (20, 2) and s["angles"].shape == (20,)


# ── mutual_knn_components: recover clusters, do NOT shatter a ring ─────────────
def test_recovers_planted_clusters_and_drops_scatter():
    rng = np.random.default_rng(8)
    centers = np.array([[10, 0, 0], [0, 10, 0], [0, 0, 10]], float)
    blobs = np.concatenate([c + 0.3 * rng.standard_normal((15, 3)) for c in centers])
    scatter = 40 * rng.standard_normal((8, 3))              # far-flung singletons (no mutual neighbours)
    X = np.concatenate([blobs, scatter])
    X = np.concatenate([X, np.zeros((len(X), 13))], 1)      # pad to R^16
    groups = mutual_knn_components(X, k=6, min_size=4, max_size=25)
    big = [g for g in groups if len(g) >= 10]               # the 3 planted blobs (scatter may form small extras)
    assert len(big) == 3
    for g in big:
        assert g.min() // 15 == g.max() // 15               # each big group is wholly within one blob


def test_cosine_components_recovers_rings_in_diffuse_background():
    """The realistic regime: two rings embedded in a diffuse, percolating word cloud.

    A plain kNN graph chains the background into one giant component that swallows both rings; the
    swept adaptive floor must pull each ring out as its own component for some quantile in the sweep.
    """
    rng = np.random.default_rng(12)
    d = 128
    X = 0.3 * rng.standard_normal((160, d))                 # diffuse, structureless background (160 "words")
    B1, B2 = _plane(d, rng), _plane(d, rng)
    a7 = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    a12 = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    X[:7] = 3 * np.stack([np.cos(a7), np.sin(a7)], 1) @ B1.T + 0.15 * rng.standard_normal((7, d))   # "days"
    X[7:19] = 3 * np.stack([np.cos(a12), np.sin(a12)], 1) @ B2.T + 0.15 * rng.standard_normal((12, d))  # "months"
    found = set()
    for q in (99.0, 99.5, 99.8, 99.9, 99.95):               # caller sweeps the floor (no single q fits both)
        for g in cosine_components(X, q, min_size=5, max_size=50):
            gs = set(g.tolist())
            for name, true in (("days", set(range(7))), ("months", set(range(7, 19)))):
                if true <= gs and len(gs) <= len(true) + 2:  # ring pulled out intact (≤2 stray words), NOT percolated
                    found.add(name)
    assert found == {"days", "months"}                      # both rings isolated from the diffuse background


def test_does_not_shatter_a_ring():
    """A ring is non-convex; k-means splits it into arcs.  Mutual-kNN keeps it as one component."""
    rng = np.random.default_rng(9)
    ring = _ring(20, 24, rng, R=5.0, noise=0.05)
    far = np.array([[50.0] * 24])                           # one distant point that must not join
    X = np.concatenate([ring, far])
    groups = mutual_knn_components(X, k=4, min_size=4, max_size=25)
    assert len(groups) == 1 and len(groups[0]) == 20        # the whole ring, intact, scatter dropped


# ── pca_reduce & subspace_relation (driver helpers) ───────────────────────────
def test_pca_reduce_preserves_pairwise_geometry_of_lowrank_data():
    rng = np.random.default_rng(10)
    Z = rng.standard_normal((100, 5))
    X = Z @ rng.standard_normal((5, 80))                    # rank-5 data in R^80
    Y = pca_reduce(X, 5)
    assert Y.shape == (100, 5)
    d_hi = np.linalg.norm(X[0] - X[1]); d_lo = np.linalg.norm(Y[0] - Y[1])
    assert abs(d_hi - d_lo) / d_hi < 1e-6                   # distances preserved (rank-5 ⊂ 5 PCs)


def test_subspace_relation_orthogonal_vs_shared():
    rng = np.random.default_rng(11)
    Q, _ = np.linalg.qr(rng.standard_normal((32, 4)))
    F1, F2 = Q[:, :2], Q[:, 2:]                             # orthogonal planes
    assert subspace_relation(F1, F2)["min_angle_deg"] > 80
    shared = np.column_stack([Q[:, 0], rng.standard_normal(32)])
    assert subspace_relation(F1, shared)["min_angle_deg"] < 10   # they share axis Q[:,0]
