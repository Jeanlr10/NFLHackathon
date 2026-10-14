import polars as pl
import pytest

from src.link import UNDRAFTED_PICK, link, reg_play_counts


def _combine(**over):
    base = dict(nfl_id=[1, 2, 3, 4], draft_year=[2023, 2023, 2024, 2024],
                combine_position=["DL", "DL", "DL", "DB"])
    base.update(over)
    df = pl.DataFrame(base)
    for c in ["combine_height", "combine_weight", "arm_length", "hand_size", "wing_span",
              "forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical", "broad_jump", "bench_reps"]:
        df = df.with_columns(pl.lit(1.0).alias(c))
    return df


PLAYERS = pl.DataFrame(dict(nfl_id=[1, 2, 4], draft_year=[2023, 2023, 2024], nfl_position=["DE", "DT", "CB"],
                            draft_round=[1, None, 3], draft_overall_pick=[5, None, 70]))
GAMES = pl.DataFrame(dict(game_id=[10, 11, 12], season_type=["REG", "PRE", "REG"]))
PP = pl.DataFrame(dict(game_id=[10, 10, 11, 12, 12], play_id=[1, 2, 1, 1, 2], nfl_id=[1, 1, 2, 1, 4],
                       play_nullified_by_penalty=["N", "Y", "N", "N", "N"]))


def test_reg_counts_exclude_preseason_and_nullified():
    c = reg_play_counts(PP, GAMES).sort("nfl_id")
    assert c.filter(pl.col("nfl_id") == 1)["reg_plays"].item() == 2  # one nullified play dropped
    assert c.filter(pl.col("nfl_id") == 1)["reg_games"].item() == 2
    assert 2 not in c["nfl_id"].to_list()  # preseason only


def test_link_status_and_group_filter():
    out = link(_combine(), PLAYERS, reg_play_counts(PP, GAMES), "DL")
    assert out["nfl_id"].to_list() == [1, 2, 3]  # DB prospect excluded
    status = dict(zip(out["nfl_id"], out["link_status"]))
    assert status == {1: "linked", 2: "no_reg_plays", 3: "not_in_players"}
    assert out["nfl_id"].n_unique() == out.height  # one row per prospect


def test_undrafted_pick_imputed():
    out = link(_combine(), PLAYERS, reg_play_counts(PP, GAMES), "DL")
    row = out.filter(pl.col("nfl_id") == 2)
    assert row["undrafted"].item() and row["draft_pick"].item() == UNDRAFTED_PICK
    assert out.filter(pl.col("nfl_id") == 1)["draft_pick"].item() == 5


def test_draft_year_mismatch_raises():
    with pytest.raises(ValueError):
        link(_combine(draft_year=[2024, 2023, 2024, 2024]), PLAYERS, reg_play_counts(PP, GAMES), "DL")
