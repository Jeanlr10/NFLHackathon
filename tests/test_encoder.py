import numpy as np

from src.encoder import L, normalize_trace


def test_trace_is_translated_rotated_and_resampled():
    """A straight run toward +y from (10, 20) becomes a run along +x from the origin."""
    n = 40
    s = np.full(n, 5.0)
    y = 20 + np.arange(n) * 0.5
    x = np.full(n, 10.0)
    out = normalize_trace(x, y, s, np.zeros(n))
    assert out.shape == (7, L)
    assert np.allclose(out[0, 0], 0) and np.allclose(out[1], 0, atol=1e-9)     # starts at origin, no lateral motion
    assert np.isclose(out[0, -1], (n - 1) * 0.5)                                 # full distance along +x
    assert np.allclose(out[4], 0, atol=1e-9) and np.allclose(out[5], 1)          # heading sin 0, cos 1
    assert np.allclose(out[6], np.log(n * 0.1))                                  # log duration channel


def test_heading_rotation_is_invariant_to_field_direction():
    rng = np.random.default_rng(0)
    n = 50
    step = rng.normal(size=(n, 2)) * 0.1 + [0.4, 0.1]
    xy = np.cumsum(step, axis=0)
    s, a = np.hypot(*step.T) * 10, np.zeros(n)
    th = 1.1
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy2 = xy @ R.T + [30, -5]
    assert np.allclose(normalize_trace(*xy.T, s, a), normalize_trace(*xy2.T, s, a), atol=1e-5)
