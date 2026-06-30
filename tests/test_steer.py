"""Test-first coverage for the causal flow-steering intervention (the month-cycle causal test).

The intervention must implement the cyclic group action exactly: advance the residual's in-plane angle
by k·(2π/n), preserve in-plane magnitude (it's a rotation), and leave the orthogonal complement
untouched — otherwise a downstream behaviour shift can't be attributed to "walking the flow".  The
generator's sign must be read from the data so the flow advances along the cyclic order, not against it.
"""

import numpy as np

from saae.discover.steer import flow_generator, read_plane_angle, rotate_in_plane


def _ortho_rows(d, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    return Q.T                                                   # (2, d), orthonormal ROWS


def test_rotate_advances_angle_preserves_magnitude_and_orthogonal_part():
    rng = np.random.default_rng(0)
    d = 64
    V = _ortho_rows(d, rng)
    theta, r = 0.4, 2.5
    inplane = r * np.array([np.cos(theta), np.sin(theta)])
    orth = rng.standard_normal(d); orth = orth - V.T @ (V @ orth)   # component ⟂ the plane
    h = V.T @ inplane + orth
    step = 2 * np.pi / 12
    R = np.array([[np.cos(step), -np.sin(step)], [np.sin(step), np.cos(step)]])
    h3 = rotate_in_plane(h, V, R, 3)
    assert abs(_wrap(read_plane_angle(h3, V) - (theta + 3 * step))) < 1e-9   # angle advanced by exactly 3 steps
    assert abs(np.linalg.norm(V @ h3) - r) < 1e-9                            # in-plane magnitude preserved
    assert np.allclose(h3 - V.T @ (V @ h3), orth, atol=1e-9)                 # orthogonal complement untouched


def test_rotate_k_zero_is_identity():
    rng = np.random.default_rng(1)
    V = _ortho_rows(32, rng); h = rng.standard_normal(32)
    R = np.array([[0.0, -1.0], [1.0, 0.0]])                      # 90° rotation
    assert np.allclose(rotate_in_plane(h, V, R, 0), h)


def test_flow_generator_advances_along_calendar_order():
    rng = np.random.default_rng(2)
    n = 12
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)            # calendar order = counter-clockwise
    coords = np.stack([np.cos(a), np.sin(a)], 1)
    R = flow_generator(coords, np.arange(n))
    # applying R to month i's coordinate should land near month i+1's coordinate
    nxt = coords @ R.T
    assert np.allclose(nxt, coords[(np.arange(n) + 1) % n], atol=1e-9)


def test_flow_generator_sign_follows_reversed_order():
    rng = np.random.default_rng(3)
    n = 12
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    coords = np.stack([np.cos(a), np.sin(a)], 1)
    R = flow_generator(coords, np.arange(n)[::-1])             # order reversed ⇒ generator flips sign
    nxt = coords @ R.T
    assert np.allclose(nxt, coords[(np.arange(n) - 1) % n], atol=1e-9)


def _wrap(d):
    return (d + np.pi) % (2 * np.pi) - np.pi
