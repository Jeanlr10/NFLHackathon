"""Study 2 (DB): play-level in-game outcomes for Combine DB prospects. No fitting here; scores are built later by
src.outcomes.player_scores (role adjustment + empirical-Bayes shrinkage, fit on training prospects only).

Three co-primary outcomes (the three DB candidates from the Phase 2 group trial, results/group_trial.md):
  break_speed     speed (yd/s) at the end of the 1.0 s window after the pass is thrown
  break_accel     peak acceleration (yd/s²) within 1.0 s after the pass is thrown
  tackle_any      1 if the player made or assisted a tackle on the play, else 0

Break plays: the player's own tracking has a pass_forward event, the player was not blitzing, and the full
1.0 s window after pass_forward is present (10 frames at 10 Hz). Same window rule as the DL first step.
Tackle plays: every REG play the player was on the field for, not nullified by penalty.

Run: uv run python -m src.db_outcomes   (writes data/interim/db/db_plays.parquet)
"""
import polars as pl

from src import io

GROUP = "DB"
WINDOW_S = 1.0
OUT_DIR = io.ROOT / "data" / "interim" / "db"
PLAYS_CACHE = OUT_DIR / "db_plays.parquet"
OUTCOMES = ("break_speed", "break_accel", "tackle_any")


def break_plays(tracking: pl.DataFrame, window_s: float = WINDOW_S) -> pl.DataFrame:
    """Per (game, play, player): peak acceleration and end-of-window speed within `window_s` after pass_forward."""
    t0 = (tracking.filter(pl.col("event") == "pass_forward").group_by("game_id", "play_id", "nfl_id")
                  .agg(pl.col("time").min().alias("t0")))
    w = (tracking.join(t0, on=["game_id", "play_id", "nfl_id"])
                 .with_columns(((pl.col("time") - pl.col("t0")).dt.total_milliseconds() / 1000).alias("rt"))
                 .filter((pl.col("rt") > 0) & (pl.col("rt") <= window_s + 1e-9)))
    return (w.group_by("game_id", "play_id", "nfl_id")
             .agg(pl.col("a").max().alias("break_accel"),
                  pl.col("s").sort_by("rt").last().alias("break_speed"),
                  pl.len().alias("frames"))
             .filter(pl.col("frames") >= round(window_s * 10))
             .drop("frames"))


def plays() -> pl.DataFrame:
    ids = io.combine_results().filter(pl.col("combine_position") == GROUP).select("nfl_id")
    games = io.games().filter(pl.col("season_type") == "REG").select("game_id", "season")
    pp = (io.player_play().join(ids, on="nfl_id").join(games, on="game_id")
            .filter(pl.col("play_nullified_by_penalty") != "Y")
            .select("game_id", "play_id", "nfl_id", "season", "lined_up_position", "blitzing",
                    ((pl.col("tackle").fill_null(0) + pl.col("assist").fill_null(0)) > 0).cast(pl.Float64)
                    .alias("tackle_any")))
    bs = []
    for season in io.GAME_SEASONS:
        t = (io.game_tracking(season).join(ids.lazy(), on="nfl_id")
               .select("game_id", "play_id", "nfl_id", "time", "s", "a", "event")
               .with_columns(pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M:%S%.f"))
               .collect(engine="streaming"))
        bs.append(break_plays(t))
    out = pp.join(pl.concat(bs), on=["game_id", "play_id", "nfl_id"], how="left")
    rushing = pl.col("blitzing").fill_null(False)
    return out.with_columns([pl.when(rushing).then(None).otherwise(pl.col(c)).alias(c)
                             for c in ("break_accel", "break_speed")])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = plays()
    p.write_parquet(PLAYS_CACHE)
    print(p.select(pl.len(), pl.col("nfl_id").n_unique(), *[pl.col(c).is_not_null().sum().alias(f"n_{c}")
                                                            for c in OUTCOMES]))


if __name__ == "__main__":
    main()
