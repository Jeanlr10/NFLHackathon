"""Position-group trial: DL vs DB, without looking at Combine -> NFL associations.

Compares the two groups on
  1. NFL side: split-half reliability (odd vs even game) of candidate in-game outcomes.
  2. Combine side: test-retest of simple drill features across attempts, and overlap with stopwatch times.

Run: uv run python -m src.trial_groups
"""
import json

import numpy as np
import polars as pl
from scipy import stats

from src import io

GROUPS = ("DL", "DB")
MIN_PER_HALF = 15  # observations per player per half for a reliability estimate
MIN_PLAYERS_DRILL = 80
OUT_MD = io.ROOT / "results" / "group_trial.md"
OUT_JSON = io.ROOT / "results" / "group_trial.json"


# ---------------------------------------------------------------- NFL side
def play_level_outcomes(pos: pl.DataFrame) -> pl.DataFrame:
    """Long table: nfl_id, game_id, outcome, value from player_play (REG season only)."""
    pp = (io.player_play().join(io.games().select("game_id", "season_type"), on="game_id")
          .filter(pl.col("season_type") == "REG").join(pos, on="nfl_id"))
    rush = pp.filter(pl.col("blitzing") == True)  # noqa: E712  player rushed the passer
    parts = [
        pp.filter(pl.col("combine_position") == "DL").drop_nulls("player_get_off")
          .select("nfl_id", "game_id", "play_id", pl.lit("DL: get-off (s)").alias("outcome"), pl.col("player_get_off").alias("value")),
        rush.filter(pl.col("combine_position") == "DL")
            .select("nfl_id", "game_id", "play_id", pl.lit("DL: pressure rate").alias("outcome"),
                    pl.col("time_to_pressure").is_not_null().cast(pl.Float64).alias("value")),
        pp.filter(pl.col("combine_position") == "DB").drop_nulls("cushion")
          .select("nfl_id", "game_id", "play_id", pl.lit("DB: cushion (yd, alignment)").alias("outcome"), pl.col("cushion").alias("value")),
        pp.filter(pl.col("combine_position") == "DB")
          .select("nfl_id", "game_id", "play_id", pl.lit("DB: tackle-or-assist rate").alias("outcome"),
                  ((pl.col("tackle").fill_null(0) + pl.col("assist").fill_null(0)) > 0).cast(pl.Float64).alias("value")),
    ]
    return pl.concat(parts)


def tracking_outcomes(pos: pl.DataFrame) -> pl.DataFrame:
    """Per play movement outcomes from the player's own game tracking (REG season only).

    DL: speed 1.0 s after the snap, and peak acceleration within 1.0 s of the snap (first step).
    DB: peak acceleration within 1.0 s after the pass is thrown (break on the ball), and speed 1.0 s after.
    """
    reg = io.games().filter(pl.col("season_type") == "REG").select("game_id")
    ids = pos.filter(pl.col("combine_position").is_in(GROUPS))
    out = []
    for season in io.GAME_SEASONS:
        df = (io.game_tracking(season)
              .join(ids.lazy(), on="nfl_id").join(reg.lazy(), on="game_id")
              .select("game_id", "play_id", "nfl_id", "combine_position", "time", "s", "a", "event")
              .with_columns(pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M:%S%.f"))
              .collect(engine="streaming"))
        for anchor, group, label in [("ball_snap", "DL", "DL: first step"), ("pass_forward", "DB", "DB: break on throw")]:
            g = df.filter(pl.col("combine_position") == group)
            t0 = (g.filter(pl.col("event") == anchor).group_by("game_id", "play_id", "nfl_id")
                   .agg(pl.col("time").min().alias("t0")))
            w = (g.join(t0, on=["game_id", "play_id", "nfl_id"])
                  .with_columns(((pl.col("time") - pl.col("t0")).dt.total_milliseconds() / 1000).alias("rt"))
                  .filter(pl.col("rt").is_between(0, 1.0)))
            per = (w.group_by("game_id", "play_id", "nfl_id")
                    .agg(pl.col("a").max().alias("peak_a"),
                         pl.col("s").filter(pl.col("rt").round(1) == 1.0).first().alias("s_1s"),
                         pl.len().alias("n"))
                    .filter(pl.col("n") >= 10))
            out += [per.select("nfl_id", "game_id", "play_id", pl.lit(f"{label}: peak accel 0-1 s (yd/s²)").alias("outcome"), pl.col("peak_a").alias("value")),
                    per.drop_nulls("s_1s").select("nfl_id", "game_id", "play_id", pl.lit(f"{label}: speed at 1 s (yd/s)").alias("outcome"), pl.col("s_1s").alias("value"))]
    return pl.concat(out)


def role_adjust(long: pl.DataFrame) -> pl.DataFrame:
    """Subtract the mean for the player's lined-up position on that play, so alignment/role differences
    (e.g. nose tackle vs wide edge, slot vs outside corner) do not count as player consistency."""
    lup = io.player_play().select("game_id", "play_id", "nfl_id", "lined_up_position")
    return (long.join(lup, on=["game_id", "play_id", "nfl_id"]).drop_nulls("lined_up_position")
                .with_columns((pl.col("value") - pl.col("value").mean().over("outcome", "lined_up_position")).alias("value"),
                              (pl.col("outcome") + " [role-adj]").alias("outcome"))
                .drop("lined_up_position"))


def split_half(long: pl.DataFrame) -> pl.DataFrame:
    """Odd vs even game_id split. Pearson r of player means, Spearman-Brown corrected, with bootstrap CI."""
    rng = np.random.default_rng(io.config()["seed"])
    rows = []
    for (outcome,), d in long.group_by("outcome"):
        h = (d.with_columns((pl.col("game_id") % 2).alias("half"))
              .group_by("nfl_id", "half").agg(pl.col("value").mean(), pl.len().alias("n"))
              .filter(pl.col("n") >= MIN_PER_HALF)
              .pivot(on="half", index="nfl_id", values="value").drop_nulls())
        if h.height < 10:
            rows.append(dict(outcome=outcome, players=h.height, r=None, sb=None, ci_lo=None, ci_hi=None))
            continue
        a, b = h["0"].to_numpy(), h["1"].to_numpy()
        r = np.corrcoef(a, b)[0, 1]
        boots = [np.corrcoef(a[i], b[i])[0, 1] for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))]
        sb = lambda x: 2 * x / (1 + x)  # noqa: E731
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        rows.append(dict(outcome=outcome, players=h.height, plays=d.height, r=round(r, 3), sb=round(sb(r), 3),
                         ci_lo=round(sb(lo), 3), ci_hi=round(sb(hi), 3)))
    return pl.DataFrame(rows).sort("outcome")


# ---------------------------------------------------------------- Combine side
def trace_features(T: pl.DataFrame) -> pl.DataFrame:
    """Simple per-trace features. Deceleration is the most negative d(speed)/dt."""
    return (T.with_columns((pl.col("s").diff() / 0.1).over("event_id").alias("ds"))
             .group_by("event_id", "nfl_id", "drill_name", "attempt")
             .agg(pl.col("s").max().alias("peak_speed"),
                  pl.col("ds").max().alias("peak_accel"),
                  (-pl.col("ds").min()).alias("peak_decel"),
                  (pl.len() / 10).alias("duration_s"),
                  pl.col("dis").sum().alias("path_yd")))


FEATS = ["peak_speed", "peak_accel", "peak_decel", "duration_s", "path_yd"]
STOPWATCH = ["forty", "ten_yd_split", "three_cone", "short_shuttle"]


def combine_side(pos: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    T = io.combine_tracking().join(pos, on="nfl_id")
    F = trace_features(T).join(pos, on="nfl_id")
    C = io.combine_results()
    retest, overlap = [], []
    for g in GROUPS:
        Fg = F.filter(pl.col("combine_position") == g)
        drills = (Fg.group_by("drill_name").agg(pl.col("nfl_id").n_unique().alias("players"))
                    .filter(pl.col("players") >= MIN_PLAYERS_DRILL)["drill_name"].to_list())
        for drill in sorted(drills):
            D = Fg.filter(pl.col("drill_name") == drill).sort("nfl_id", "attempt")
            # test-retest: first two attempts per player
            two = D.with_columns(pl.int_range(pl.len()).over("nfl_id").alias("k")).filter(pl.col("k") < 2)
            wide = two.pivot(on="k", index="nfl_id", values=FEATS)
            has_retest = f"{FEATS[0]}_1" in wide.columns
            n_rep = wide.drop_nulls().height if has_retest else 0
            for f in FEATS:
                rho = stats.spearmanr(wide[f"{f}_0"], wide[f"{f}_1"], nan_policy="omit").statistic if n_rep >= 20 else None
                best = D.group_by("nfl_id").agg(pl.col(f).mean()).join(C.select("nfl_id", *STOPWATCH), on="nfl_id")
                cors = {s: stats.spearmanr(best[f], best[s], nan_policy="omit").statistic
                        for s in STOPWATCH if best[s].drop_nulls().len() >= 30}
                top = max(cors, key=lambda s: abs(cors[s])) if cors else None
                retest.append(dict(group=g, drill=drill, feature=f, players=D["nfl_id"].n_unique(), retest_n=n_rep,
                                   retest_rho=None if rho is None else round(float(rho), 3)))
                overlap.append(dict(group=g, drill=drill, feature=f,
                                    max_abs_rho_stopwatch=None if top is None else round(abs(float(cors[top])), 3),
                                    with_=top))
    return pl.DataFrame(retest), pl.DataFrame(overlap)


def md_table(df: pl.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in df.iter_rows()]
    return "\n".join(lines)


def main() -> None:
    pos = io.combine_results().select("nfl_id", "combine_position")
    long = pl.concat([play_level_outcomes(pos), tracking_outcomes(pos)])
    rel = split_half(pl.concat([long, role_adjust(long)]))
    retest, overlap = combine_side(pos)
    summ = (retest.join(overlap, on=["group", "drill", "feature"])
                  .group_by("group").agg(pl.col("drill").n_unique().alias("drills_ge80"),
                                         pl.col("retest_rho").median().round(3).alias("median_retest_rho"),
                                         (pl.col("retest_rho") >= 0.6).mean().round(3).alias("share_retest_ge_0.6"),
                                         pl.col("max_abs_rho_stopwatch").median().round(3).alias("median_overlap_stopwatch"),
                                         (pl.col("max_abs_rho_stopwatch") < 0.5).mean().round(3).alias("share_overlap_lt_0.5"))
                  .sort("group"))
    md = ["# Position-group trial: DL vs DB", "",
          "Generated by `uv run python -m src.trial_groups`. **No Combine -> NFL association was computed.**", "",
          "## 1. NFL outcomes: split-half reliability", "",
          f"Odd vs even game_id; players with ≥{MIN_PER_HALF} observations in each half. "
          "`[role-adj]` rows subtract the mean for the player's lined-up position on each play. "
          "`sb` = Spearman-Brown corrected reliability of a player's full-sample mean; 95% bootstrap CI over players.", "",
          md_table(rel), "",
          "## 2. Combine drill features", "",
          f"Drills with ≥{MIN_PLAYERS_DRILL} prospects. Test-retest = Spearman ρ between a player's first two attempts. "
          "Overlap = largest |Spearman ρ| between the player's mean feature and any stopwatch time (40, 10-yd split, 3-cone, shuttle).", "",
          "### Summary", "", md_table(summ), "",
          "### Detail", "", md_table(retest.join(overlap, on=["group", "drill", "feature"]).sort("group", "drill", "feature")), ""]
    OUT_MD.write_text("\n".join(md))
    OUT_JSON.write_text(json.dumps(dict(reliability=rel.to_dicts(), combine_summary=summ.to_dicts(),
                                        combine_detail=retest.join(overlap, on=["group", "drill", "feature"]).to_dicts()),
                                   indent=2, default=str))
    print(md_table(rel)); print(); print(md_table(summ))


if __name__ == "__main__":
    main()
