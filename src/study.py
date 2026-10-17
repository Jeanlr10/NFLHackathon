"""Which study the pipeline runs: Study 1 (DL, PREREG.md) or Study 2 (DB, PREREG_DB.md).

Pick with the STUDY environment variable (default "dl"), e.g.  STUDY=db uv run python -m src.models
Study 1 keeps its original file locations, so its commands and results are unchanged.
"""
import os
from dataclasses import dataclass
from pathlib import Path

from src import io


@dataclass(frozen=True)
class Study:
    name: str
    group: str
    outcomes: tuple[str, ...]          # every outcome modeled, in report order
    primary: tuple[str, ...]           # confirmatory outcomes
    min_plays: dict                    # minimum valid plays for a score, per outcome
    base_num: tuple[str, ...]          # numeric baseline columns (log_pick first)
    drills: tuple[str, ...]            # tracking drills: missing flags and trace embeddings
    interim: Path
    results: Path
    plays: Path
    test_hash: str

    @property
    def prospects(self) -> Path:
        return self.interim / "prospects.parquet"

    @property
    def features(self) -> Path:
        return self.interim / "features.parquet"

    @property
    def embeddings(self) -> Path:
        return self.interim / "embeddings.parquet"


_BASE = ("log_pick", "combine_height", "combine_weight", "arm_length", "forty", "ten_yd_split", "vertical", "broad_jump")


def _dl() -> Study:
    from src.features import ALL_DRILLS
    return Study(name="dl", group="DL", outcomes=("first_step_accel", "player_get_off"), primary=("first_step_accel",),
                 min_plays={"first_step_accel": 50, "player_get_off": 1}, base_num=_BASE + ("bench_reps",),
                 drills=tuple(ALL_DRILLS), interim=io.ROOT / "data" / "interim", results=io.ROOT / "results",
                 plays=io.ROOT / "data" / "interim" / "dl_plays.parquet", test_hash="eadebe5ceaee6b98")


def _db() -> Study:
    from src.db_features import DRILLS
    out = ("break_speed", "break_accel", "tackle_any")
    return Study(name="db", group="DB", outcomes=out, primary=out,
                 min_plays={"break_speed": 50, "break_accel": 50, "tackle_any": 1}, base_num=_BASE,
                 drills=tuple(DRILLS), interim=io.ROOT / "data" / "interim" / "db", results=io.ROOT / "results" / "db",
                 plays=io.ROOT / "data" / "interim" / "db" / "db_plays.parquet", test_hash="fadbe0d1e41ca67b")


STUDIES = {"dl": _dl, "db": _db}
STUDY = STUDIES[os.environ.get("STUDY", "dl").lower()]()
