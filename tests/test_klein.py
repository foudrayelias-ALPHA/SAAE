"""Circle-fiber Klein bottle (milestone-1 increment): genuine circle fiber + w₁ read from data.

Closes the fiber-type asymmetry — the twist now rides a round circle fiber, not a segment — and
checks the whole base-cover → plane-frame-holonomy pipeline end-to-end on sampled, embedded data.
"""

import numpy as np

from saae.data.superposition import make_glued_circles
from saae.glue.bundle import factor_coords, base_arcs, fit_plane_frame, plane_frame_holonomy


def _base_angle(out):
    P = factor_coords(out["X"], out["Vbase"])
    return np.arctan2(P[:, 1], P[:, 0]) % (2 * np.pi)


def _holonomy_from_data(out, K=24):
    base = _base_angle(out)
    fib = factor_coords(out["X"], out["Vfiber"])                 # (n, 3) fiber coordinates
    arc = base_arcs(base, K)
    frames = [fit_plane_frame(fib[arc == i]) for i in range(K)]  # per-arc fiber plane
    return plane_frame_holonomy(frames)


def test_base_angle_recovered_cleanly():
    rng = np.random.default_rng(0)
    out = make_glued_circles(48, 8000, rng, twist=True)
    lock = np.abs(np.mean(np.exp(1j * (_base_angle(out) - out["phi"]))))
    assert lock > 0.999                                          # base loop read with no cross-talk


def test_fiber_is_a_round_circle_in_each_arc():
    rng = np.random.default_rng(1)
    out = make_glued_circles(48, 12000, rng, twist=True)
    fib = factor_coords(out["X"], out["Vfiber"])
    sel = base_arcs(_base_angle(out), 24) == 7
    P = fib[sel] - fib[sel].mean(0)
    s = np.linalg.svd(P, compute_uv=False)
    assert s[1] / s[0] > 0.8 and s[2] / s[0] < 0.1              # 2 equal axes + flat ⇒ a circle


def test_klein_minus_one_torus_plus_one_from_sampled_data():
    rng = np.random.default_rng(2)
    assert _holonomy_from_data(make_glued_circles(48, 12000, rng, twist=False)) == 1.0   # torus
    assert _holonomy_from_data(make_glued_circles(48, 12000, rng, twist=True)) == -1.0   # Klein
