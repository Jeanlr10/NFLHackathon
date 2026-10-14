"""Link Combine prospects to NFL players and regular-season play counts.

Every table shares nfl_id, so linking is a join; this module also records why a prospect has no NFL data.
"""
import polars as pl

from src import io

UNDRAFTED_PICK = 260  # one past the last overall pick in the 2023-2025 drafts (259)
STOPWATCH = ["forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical", "broad_jump", "bench_reps"]
BODY = ["combine_height", "combine_weight", "arm_length", "hand_size", "wing_span"]


def reg_play_counts(player_play: pl.DataFrame, games: pl.DataFrame) -> pl.DataFrame:
    """Regular-season plays per nfl_id (plays nullified by penalty excluded)."""
    return (player_play.join(games.select("game_id", "season_type"), on="game_id", how="inner")
            .filter((pl.col("season_type") == "REG") & (pl.col("play_nullified_by_penalty") != "Y"))
            .group_by("nfl_id").agg(pl.len().alias("reg_plays"), pl.col("game_id").n_unique().alias("reg_games")))


def link(combine: pl.DataFrame, players: pl.DataFrame, plays: pl.DataFrame, group: str) -> pl.DataFrame:
    """One row per Combine prospect in `group`, with draft info, measurements, and NFL play counts.

    `link_status` is 'linked' (>=1 REG play), 'no_reg_plays' (in players.csv, no REG plays), or 'not_in_players'.
    """
    c = combine.filter(pl.col("combine_position") == group)
    p = players.select("nfl_id", pl.col("draft_year").alias("draft_year_players"), "nfl_position",
                       "draft_round", "draft_overall_pick", pl.lit(True).alias("_in_players"))
    out = (c.join(p, on="nfl_id", how="left").join(plays, on="nfl_id", how="left")
            .with_columns(pl.col("reg_plays").fill_null(0), pl.col("reg_games").fill_null(0),
                          pl.col("draft_overall_pick").is_null().alias("undrafted"))
            .with_columns(pl.col("draft_overall_pick").fill_null(UNDRAFTED_PICK).alias("draft_pick"),
                          pl.when(pl.col("_in_players").is_null()).then(pl.lit("not_in_players"))
                            .when(pl.col("reg_plays") == 0).then(pl.lit("no_reg_plays"))
                            .otherwise(pl.lit("linked")).alias("link_status")))
    bad_year = out.filter(pl.col("_in_players") & (pl.col("draft_year") != pl.col("draft_year_players")))
    if bad_year.height:
        raise ValueError(f"draft_year disagrees for nfl_id {bad_year['nfl_id'].to_list()}")
    return out.select("nfl_id", "draft_year", "combine_position", "nfl_position", "draft_round", "draft_pick",
                      "undrafted", *BODY, *STOPWATCH, "reg_plays", "reg_games", "link_status").sort("nfl_id")


def build(group: str = "DL") -> pl.DataFrame:
    return link(io.combine_results(), io.players(), reg_play_counts(io.player_play(), io.games()), group)
