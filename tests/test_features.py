import numpy as np
import polars as pl

from src.features import MIN_FRAMES, Params, find_cuts, per_player, trace_features


def _straight(n=60, accel=3.0, vmax=8.0):
    t = np.arange(n) * 0.1
    s = np.minimum(accel * t + 0.4, vmax)
    x = np.cumsum(s) * 0.1
    return x, np.zeros(n), s


def _turn(deg=90.0, n_leg=25, ramp=5):
    """Run +x, brake to a near stop over `ramp` frames, then run off at `deg` degrees."""
    leg = np.r_[np.linspace(1, 5, n_leg - ramp), np.linspace(5, 0.4, ramp)]
    leg2 = np.r_[np.linspace(0.4, 5, ramp), np.full(n_leg - ramp, 5.0)]
    s = np.r_[leg, leg2]
    u = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    x0 = leg.sum() * 0.1
    x = np.r_[np.cumsum(leg) * 0.1, x0 + np.cumsum(leg2) * 0.1 * u[0]]
    y = np.r_[np.zeros(n_leg), np.cumsum(leg2) * 0.1 * u[1]]
    return x, y, s


def test_straight_line_has_no_cuts_and_efficiency_one():
    x, y, s = _straight()
    f = trace_features(x, y, s)
    assert f["n_cuts"] == 0 and np.isnan(f["cut_entry_speed"])
    assert abs(f["path_eff"] - 1) < 1e-9
    assert abs(f["start_accel"] - 3.0) < 0.2
    assert f["t_2yd"] < f["t_5yd"]
    assert f["peak_speed"] == 8.0 and f["duration"] == 6.0


def test_right_angle_cut_detected_and_measured():
    x, y, s = _turn(90)
    cuts = find_cuts(x, y, s)
    assert len(cuts) == 1 and abs(cuts[0] - 24) <= 1
    f = trace_features(x, y, s)
    assert f["n_cuts"] == 1
    assert abs(f["cut_entry_speed"] - 5.0) < 0.6
    assert f["cut_speed_kept"] < 0.2
    assert f["peak_decel"] > 3
    assert 0.6 < f["path_eff"] < 0.8   # sqrt(2)/2 for equal legs


def test_shallow_turn_is_not_a_cut():
    x, y, s = _turn(20)
    assert find_cuts(x, y, s, Params(cut_angle=45)) == []


def test_rounded_turn_at_speed_is_a_cut():
    """Quarter circle at constant speed (no speed dip) followed by a straight run: one cut."""
    v, r = 4.0, 1.5
    th = np.linspace(0, np.pi / 2, round((np.pi / 2 * r) / (v * 0.1)))
    x = np.r_[np.linspace(-4, 0, 11)[:-1], r * np.sin(th), r + np.zeros(10)]
    y = np.r_[np.zeros(10), r - r * np.cos(th), r + np.arange(1, 11) * 0.4]
    s = np.full(len(x), v)
    assert len(find_cuts(x, y, s)) == 1


def test_standing_jitter_is_not_a_cut():
    rng = np.random.default_rng(0)
    x, y = rng.normal(0, 0.02, 40), rng.normal(0, 0.02, 40)
    assert find_cuts(x, y, np.full(40, 0.1)) == []


def test_short_trace_is_all_nan():
    x, y, s = _straight(n=MIN_FRAMES - 1)
    assert all(np.isnan(v) for v in trace_features(x, y, s).values())


def test_per_player_forty_uses_best_attempt_and_drill_specific_columns():
    base = dict(t_2yd=1.0, t_5yd=1.5, start_accel=3.0, peak_decel=1.0, cut_entry_speed=np.nan,
                cut_speed_kept=np.nan, cut_exit_accel=np.nan, n_cuts=0.0, path_eff=1.0, duration=5.0)
    tr = pl.DataFrame([
        dict(event_id="a", nfl_id=1, drill_name="FORTY_YARD_DASH", attempt=1, frames=50, peak_speed=9.0, **{**base, "t_5yd": 1.6}),
        dict(event_id="b", nfl_id=1, drill_name="FORTY_YARD_DASH", attempt=2, frames=50, peak_speed=9.5, **{**base, "t_5yd": 1.4}),
        dict(event_id="c", nfl_id=1, drill_name="FOUR_BAG_AGILITY_DRILL", attempt=1, frames=80, peak_speed=5.0, **{**base, "n_cuts": 4.0}),
        dict(event_id="d", nfl_id=1, drill_name="FOUR_BAG_AGILITY_DRILL", attempt=2, frames=80, peak_speed=6.0, **{**base, "n_cuts": 6.0}),
    ])
    w = per_player(tr)
    assert w["forty__t_5yd"].item() == 1.4           # best attempt by peak speed, not the mean
    assert w["bag__peak_speed"].item() == 5.5         # mean over attempts
    assert "bag__n_cuts" not in w.columns             # QA count, not a model feature
    assert "forty__n_cuts" not in w.columns           # 40 has no change-of-direction features
    assert "bag__t_2yd" not in w.columns              # bag drill has no start features
    assert "bag__start_accel" not in w.columns
