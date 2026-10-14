"""Phase 2: link, apply the snap threshold, split, and build shrunk outcome scores.

Writes data/interim/prospects.parquet (gitignored; one row per eligible prospect) and results/phase2_summary.json.
Run: uv run python -m src.prepare
"""
import json

import polars as pl

from src import io, outcomes
from src.link import build
from src.split import id_hash, train_test

GROUP = "DL"
PRIMARY, SECONDARY = "first_step_accel", "player_get_off"
MIN_PLAYS = 50
PLAYS_CACHE = io.ROOT / "data" / "interim" / "dl_plays.parquet"


def main() -> None:
    plays = pl.read_parquet(PLAYS_CACHE) if PLAYS_CACHE.exists() else outcomes.plays(GROUP)
    if not PLAYS_CACHE.exists():
        plays.write_parquet(PLAYS_CACHE)
    linked = build(GROUP)
    n_primary = plays.drop_nulls([PRIMARY, "lined_up_position"]).group_by("nfl_id").len().rename({"len": "n_primary"})
    elig = linked.join(n_primary, on="nfl_id").filter(pl.col("n_primary") >= MIN_PLAYS)
    train, test = train_test(elig)

    scores = [outcomes.player_scores(plays, o, fit_ids=train, min_plays=MIN_PLAYS if o == PRIMARY else 1)
                      .select("nfl_id", pl.col("score").alias(o), pl.col("n_plays").alias(f"n_{o}"))
              for o in (PRIMARY, SECONDARY)]
    table = (elig.join(scores[0], on="nfl_id", how="left").join(scores[1], on="nfl_id", how="left")
                 .with_columns(pl.when(pl.col("nfl_id").is_in(test)).then(pl.lit("test")).otherwise(pl.lit("train")).alias("split")))
    table.write_parquet(io.ROOT / "data" / "interim" / "prospects.parquet")

    summary = dict(
        group=GROUP, prospects=linked.height,
        link_status=dict(linked.group_by("link_status").len().iter_rows()),
        unmatched=linked.filter(pl.col("link_status") != "linked")
                        .group_by("draft_year", "undrafted").len().sort("draft_year", "undrafted").to_dicts(),
        min_plays=MIN_PLAYS, eligible=elig.height,
        eligible_by_year=dict(elig.group_by("draft_year").len().sort("draft_year").iter_rows()),
        train=len(train), test=len(test), train_hash=id_hash(train), test_hash=id_hash(test),
        test_by_year=dict(table.filter(pl.col("split") == "test").group_by("draft_year").len().sort("draft_year").iter_rows()),
        secondary_outcome_available=int(table[SECONDARY].is_not_null().sum()),
    )
    (io.ROOT / "results" / "phase2_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
