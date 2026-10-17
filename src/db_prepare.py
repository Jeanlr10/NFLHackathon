"""Study 2 (DB), Phase 2: link, apply the play threshold, seal the test split, build shrunk outcome scores.

Same rules as study 1 (src.prepare): threshold 50 valid break plays (owner's choice, 2026-10-17, from the
play-count distribution only), 20% test split stratified by draft year x round tier (seed 2027), role adjustment
and empirical-Bayes shrinkage with every parameter fit on the training prospects only.

Writes data/interim/db/prospects.parquet (gitignored) and results/db/phase2_summary.json.
Run: uv run python -m src.db_prepare
"""
import json

import polars as pl

from src import io, outcomes
from src.db_outcomes import GROUP, OUT_DIR, OUTCOMES, PLAYS_CACHE
from src.link import build
from src.split import id_hash, train_test

MIN_PLAYS = 50
MIN_PLAYS_BY_OUTCOME = {"break_speed": MIN_PLAYS, "break_accel": MIN_PLAYS, "tackle_any": 1}
PROSPECTS = OUT_DIR / "prospects.parquet"
RES_DIR = io.ROOT / "results" / "db"


def main() -> None:
    plays = pl.read_parquet(PLAYS_CACHE)
    linked = build(GROUP)
    n_break = (plays.drop_nulls(["break_speed", "lined_up_position"]).group_by("nfl_id").len()
                    .rename({"len": "n_break"}))
    elig = linked.join(n_break, on="nfl_id").filter(pl.col("n_break") >= MIN_PLAYS)
    train, test = train_test(elig)
    table = elig
    for o in OUTCOMES:
        s = outcomes.player_scores(plays, o, fit_ids=train, min_plays=MIN_PLAYS_BY_OUTCOME[o])
        table = table.join(s.select("nfl_id", pl.col("score").alias(o), pl.col("n_plays").alias(f"n_{o}")),
                           on="nfl_id", how="left")
    table = table.with_columns(pl.when(pl.col("nfl_id").is_in(test)).then(pl.lit("test"))
                                 .otherwise(pl.lit("train")).alias("split"))
    table.write_parquet(PROSPECTS)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    summary = dict(
        group=GROUP, prospects=linked.height,
        link_status=dict(linked.group_by("link_status").len().iter_rows()),
        link_rate=round(linked.filter(pl.col("link_status") == "linked").height / linked.height, 4),
        unmatched=linked.filter(pl.col("link_status") != "linked")
                        .group_by("draft_year", "undrafted").len().sort("draft_year", "undrafted").to_dicts(),
        min_break_plays=MIN_PLAYS, eligible=elig.height,
        eligible_by_year=dict(elig.group_by("draft_year").len().sort("draft_year").iter_rows()),
        train=len(train), test=len(test), train_hash=id_hash(train), test_hash=id_hash(test),
        test_by_year=dict(table.filter(pl.col("split") == "test").group_by("draft_year").len()
                               .sort("draft_year").iter_rows()),
        outcome_available={o: int(table[o].is_not_null().sum()) for o in OUTCOMES},
        lined_up_positions=dict(plays.filter(pl.col("nfl_id").is_in(elig["nfl_id"].to_list()))
                                     .group_by("lined_up_position").len().sort("len", descending=True).iter_rows()),
    )
    (RES_DIR / "phase2_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
