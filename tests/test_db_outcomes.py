from datetime import datetime, timedelta

import polars as pl

from src.db_outcomes import break_plays


def _trace(n_after, pass_at=5):
    t0 = datetime(2024, 9, 8, 13, 0, 0)
    rows = []
    for i in range(pass_at + n_after + 1):
        rows.append(dict(game_id=1, play_id=1, nfl_id=7, time=t0 + timedelta(milliseconds=100 * i),
                         s=float(i), a=float(10 - abs(i - 8)), event="pass_forward" if i == pass_at else None))
    return pl.DataFrame(rows)


def test_break_window_uses_frames_after_the_throw():
    r = break_plays(_trace(12))
    assert r.height == 1
    assert r["break_speed"][0] == 15.0          # frame 5 + 10 frames (1.0 s)
    assert r["break_accel"][0] == 10.0          # peak at frame 8, inside the window


def test_short_window_is_dropped():
    assert break_plays(_trace(6)).height == 0
