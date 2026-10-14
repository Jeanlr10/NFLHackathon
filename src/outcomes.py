"""In-game outcomes for the chosen position group (DL: first step after the snap).

Two steps, kept separate so nothing is fit on held-out players:
  plays()          play-level values for every prospect (no fitting).
  player_scores()  role adjustment and empirical-Bayes shrinkage, with means and variances
                   estimated only on `fit_ids` and then applied to everyone.
"""
import numpy as np
import polars as pl

from src import io

WINDOW_S = 1.0     # seconds after the snap
MIN_FRAMES = 10    # full 1.0 s window at 10 Hz


def first_step_plays(tracking: pl.DataFrame, window_s: float = WINDOW_S) -> pl.DataFrame:
    """Per (game, play, player): peak acceleration and speed within `window_s` after this player's ball_snap frame."""
    t0 = (tracking.filter(pl.col("event") == "ball_snap").group_by("game_id", "play_id", "nfl_id")
                  .agg(pl.col("time").min().alias("t0")))
    w = (tracking.join(t0, on=["game_id", "play_id", "nfl_id"])
                 .with_columns(((pl.col("time") - pl.col("t0")).dt.total_milliseconds() / 1000).alias("rt"))
                 .filter((pl.col("rt") > 0) & (pl.col("rt") <= window_s + 1e-9)))
    return (w.group_by("game_id", "play_id", "nfl_id")
             .agg(pl.col("a").max().alias("first_step_accel"),
                  pl.col("s").sort_by("rt").last().alias("speed_at_window_end"),
                  pl.len().alias("frames"))
             .filter(pl.col("frames") >= round(window_s * 10)))


def plays(group: str = "DL") -> pl.DataFrame:
    """Play-level outcomes for prospects in `group`: REG season, plays not nullified by penalty."""
    ids = io.combine_results().filter(pl.col("combine_position") == group).select("nfl_id")
    games = io.games().filter(pl.col("season_type") == "REG").select("game_id", "season")
    pp = (io.player_play().join(ids, on="nfl_id").join(games, on="game_id")
            .filter(pl.col("play_nullified_by_penalty") != "Y")
            .select("game_id", "play_id", "nfl_id", "season", "lined_up_position", "player_get_off"))
    fs = []
    for season in io.GAME_SEASONS:
        t = (io.game_tracking(season).join(ids.lazy(), on="nfl_id")
               .select("game_id", "play_id", "nfl_id", "time", "s", "a", "event")
               .with_columns(pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M:%S%.f"))
               .collect(engine="streaming"))
        fs.append(first_step_plays(t))
    return pp.join(pl.concat(fs), on=["game_id", "play_id", "nfl_id"], how="left")


def eb_shrink(means: np.ndarray, ns: np.ndarray, within_var: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Normal-normal empirical Bayes. Prior mean and between-player variance tau^2 estimated on `fit` rows only
    (method of moments: tau^2 = var(means) - mean(sigma^2 / n), floored at a small positive value)."""
    se2 = within_var / ns
    mu = np.average(means[fit], weights=1 / se2[fit])
    tau2 = max(np.var(means[fit], ddof=1) - np.mean(se2[fit]), 1e-6 * np.var(means[fit], ddof=1))
    w = tau2 / (tau2 + se2)
    return mu + w * (means - mu)


def player_scores(play_df: pl.DataFrame, outcome: str, fit_ids: list[int], min_plays: int) -> pl.DataFrame:
    """Role-adjusted, shrunk player score for `outcome`. Players below `min_plays` valid plays get no score.

    Role adjustment: subtract the mean for the play's lined_up_position, estimated on fit_ids' plays.
    Pooled within-player variance (fit_ids) is used for every player's sampling error.
    """
    d = play_df.drop_nulls([outcome, "lined_up_position"])
    fit_mask = pl.col("nfl_id").is_in(fit_ids)
    role = d.filter(fit_mask).group_by("lined_up_position").agg(pl.col(outcome).mean().alias("_role_mean"))
    overall = d.filter(fit_mask)[outcome].mean()
    d = (d.join(role, on="lined_up_position", how="left")
          .with_columns((pl.col(outcome) - pl.col("_role_mean").fill_null(overall)).alias("_adj")))
    agg = (d.group_by("nfl_id").agg(pl.col("_adj").mean().alias("raw_mean"), pl.len().alias("n_plays"),
                                    pl.col("_adj").var().alias("_var"))
            .filter(pl.col("n_plays") >= min_plays).sort("nfl_id"))
    fit = agg["nfl_id"].is_in(fit_ids).to_numpy()
    if fit.sum() < 2:
        return agg.drop("_var").with_columns(pl.lit(None, pl.Float64).alias("score"), pl.lit(outcome).alias("outcome")).clear()
    pooled = float(np.average(agg["_var"].to_numpy()[fit], weights=agg["n_plays"].to_numpy()[fit] - 1))
    shrunk = eb_shrink(agg["raw_mean"].to_numpy(), agg["n_plays"].to_numpy().astype(float),
                       np.full(agg.height, pooled), fit)
    return agg.drop("_var").with_columns(pl.Series("score", shrunk), pl.lit(outcome).alias("outcome"))
