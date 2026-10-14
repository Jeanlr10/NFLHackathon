"""Train/test split and CV folds, stratified by draft year x draft-round tier. One row per prospect, so no player
appears on both sides."""
import hashlib

import polars as pl
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from src import io

TEST_SIZE = 0.20
N_FOLDS, N_REPEATS = 5, 10


def stratum(df: pl.DataFrame) -> pl.Series:
    tier = (pl.when(pl.col("undrafted") | (pl.col("draft_round") >= 6)).then(pl.lit("late"))
              .when(pl.col("draft_round") >= 3).then(pl.lit("mid")).otherwise(pl.lit("early")))
    return df.select(pl.col("draft_year").cast(pl.Utf8) + "_" + tier)["draft_year"]


def train_test(df: pl.DataFrame, seed: int | None = None) -> tuple[list[int], list[int]]:
    seed = io.config()["seed"] if seed is None else seed
    df = df.sort("nfl_id")
    tr, te = train_test_split(df["nfl_id"].to_list(), test_size=TEST_SIZE, random_state=seed,
                              stratify=stratum(df).to_list())
    return sorted(tr), sorted(te)


def cv_folds(df: pl.DataFrame, seed: int | None = None):
    """Yield (repeat, fold, train_ids, val_ids) for repeated stratified K-fold within `df` (the training set)."""
    seed = io.config()["seed"] if seed is None else seed
    df = df.sort("nfl_id")
    ids, strata = df["nfl_id"].to_numpy(), stratum(df).to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=seed)
    for k, (a, b) in enumerate(rskf.split(ids, strata)):
        yield k // N_FOLDS, k % N_FOLDS, sorted(ids[a].tolist()), sorted(ids[b].tolist())


def id_hash(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, sorted(ids))).encode()).hexdigest()[:16]
