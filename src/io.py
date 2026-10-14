"""Load raw competition files from data/raw/."""
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
NULLS = ["NA", ""]


def config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def raw_dir() -> Path:
    return ROOT / config()["paths"]["raw"]


def _read(name: str, **kw) -> pl.DataFrame:
    return pl.read_csv(raw_dir() / name, null_values=NULLS, infer_schema_length=200_000, **kw)


def players() -> pl.DataFrame:
    return _read("players.csv")


def combine_results() -> pl.DataFrame:
    return _read("combine_results.csv")


def career() -> pl.DataFrame:
    return _read("player_career_successes.csv")


def games() -> pl.DataFrame:
    return _read("games.csv")


def player_play() -> pl.DataFrame:
    return _read("player_play.csv")


def combine_tracking(players_only: bool = True) -> pl.DataFrame:
    """10 Hz Combine drill traces. BALL rows are dropped by default (they contain tracking glitches)."""
    df = _read("combine_tracking.csv").with_columns(
        pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M:%S%.f")
    )
    if players_only:
        df = df.filter(pl.col("entity_type") == "PLAYER")
    return df.sort("event_id", "nfl_id", "time")


def game_tracking(season: int) -> pl.LazyFrame:
    """10 Hz in-game tracking for one season, lazily (files are 0.3-1 GB)."""
    return pl.scan_csv(
        raw_dir() / f"game_tracking_{season}.csv", null_values=NULLS, infer_schema_length=200_000
    )


GAME_SEASONS = (2023, 2024, 2025)
