import numpy as np

from src.figures import feature_label, kept_mae_curve, onset_speed_curve


def test_kept_mae_curve_drops_widest_first():
    w = np.array([1.0, 4.0, 2.0, 3.0])
    e = np.array([0.1, 0.9, 0.2, 0.5])
    c = kept_mae_curve(w, e, np.array([0.0, 0.25, 0.5]))
    assert np.allclose(c, [e.mean(), np.mean([0.1, 0.2, 0.5]), 0.15])


def test_onset_speed_curve_starts_at_onset_and_pads():
    s = np.array([0.0, 0.1, 0.5, 1.0, 2.0])
    assert np.allclose(onset_speed_curve(s, 5)[:3], [0.5, 1.0, 2.0]) and np.isnan(onset_speed_curve(s, 5)[3:]).all()


def test_feature_label_has_units():
    assert feature_label("bag__path_eff") == "four-bag drill: path efficiency (ratio)"
