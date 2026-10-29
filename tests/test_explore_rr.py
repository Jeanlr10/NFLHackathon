"""Study 3b: a trace with no cuts has NaN cut features and must not enter a retest pair (bug fixed 2026-10-29)."""
import numpy as np
import polars as pl

from src.explore_rr import FEATURES, MEASURES, cell


def _traces(n_players: int, n_zero_cut_second: int) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n_players):
        for attempt in (1, 2):
            f = {k: float(rng.normal()) for k in FEATURES}
            if attempt == 2 and i < n_zero_cut_second:
                f |= {k: float("nan") for k in ("cut_entry_speed", "cut_speed_kept", "cut_exit_accel")}
            rows.append(dict(event_id=f"{i}-{attempt}", nfl_id=i, drill_name="W_DRILL", attempt=attempt, **f))
    return pl.DataFrame(rows)


def test_zero_cut_attempts_do_not_enter_retest_pairs():
    c = pl.DataFrame({"nfl_id": list(range(50)), **{m: np.random.default_rng(1).normal(size=50).tolist() for m in MEASURES}})
    out = cell(_traces(50, 15), c, np.random.default_rng(2))
    assert out["features"]["cut_entry_speed"]["retest_n"] == 35   # 50 players minus 15 with a zero-cut attempt
    assert out["features"]["path_eff"]["retest_n"] == 50          # features that are defined are unaffected
