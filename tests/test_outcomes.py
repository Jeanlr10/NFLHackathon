from datetime import datetime, timedelta

import numpy as np
import polars as pl

from src.outcomes import eb_shrink, first_step_plays, player_scores


def _trace(n_after=12, accel_peak_at=5):
    t0 = datetime(2024, 9, 8, 13, 0, 0)
    rows = []
    for k in range(-3, n_after + 1):
        rows.append(dict(game_id=1, play_id=1, nfl_id=7, time=t0 + timedelta(milliseconds=100 * k),
                         s=max(k, 0) * 0.5, a=9.0 if k == accel_peak_at else (20.0 if k == 11 else 1.0),
                         event="ball_snap" if k == 0 else None))
    return pl.DataFrame(rows)


def test_window_excludes_presnap_and_after_one_second():
    out = first_step_plays(_trace())
    assert out.height == 1
    assert out["first_step_accel"].item() == 9.0       # k=11 (1.1 s) spike is outside the window
    assert out["frames"].item() == 10
    assert out["speed_at_window_end"].item() == 5.0    # k=10 -> 1.0 s


def test_short_window_dropped():
    assert first_step_plays(_trace(n_after=6)).height == 0


def test_eb_shrinks_low_n_more_and_uses_fit_only():
    means = np.array([0.0, 0.0, 10.0, 10.0, 100.0])
    ns = np.array([100.0, 100.0, 100.0, 2.0, 100.0])
    var = np.full(5, 25.0)
    fit = np.array([True, True, True, True, False])
    out = eb_shrink(means, ns, var, fit)
    assert abs(out[3] - 10) > abs(out[2] - 10)   # fewer plays -> pulled further toward the prior
    # changing a non-fit player's value must not change anyone else's score
    means2 = means.copy(); means2[4] = -500.0
    assert np.allclose(eb_shrink(means2, ns, var, fit)[:4], out[:4])


def test_player_scores_ignore_non_fit_players_for_role_means():
    rng = np.random.default_rng(0)
    rows = []
    for pid, shift in [(1, 0.0), (2, 1.0), (3, 50.0)]:
        for k in range(30):
            rows.append(dict(nfl_id=pid, lined_up_position="DT" if k % 2 else "DE", y=shift + rng.normal()))
    df = pl.DataFrame(rows)
    a = player_scores(df, "y", fit_ids=[1, 2], min_plays=10)
    df2 = df.with_columns(pl.when(pl.col("nfl_id") == 3).then(pl.col("y") + 1000).otherwise(pl.col("y")).alias("y"))
    b = player_scores(df2, "y", fit_ids=[1, 2], min_plays=10)
    assert np.allclose(a.filter(pl.col("nfl_id") < 3)["score"], b.filter(pl.col("nfl_id") < 3)["score"])
    assert player_scores(df, "y", fit_ids=[1, 2], min_plays=31).height == 0
