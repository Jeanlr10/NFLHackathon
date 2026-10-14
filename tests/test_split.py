import polars as pl

from src.split import cv_folds, train_test


def _df(n=90):
    return pl.DataFrame(dict(nfl_id=list(range(1000, 1000 + n)),
                             draft_year=[2023 + i % 3 for i in range(n)],
                             draft_round=[1 + (i // 3) % 7 for i in range(n)],
                             undrafted=[(i // 3) % 10 == 9 for i in range(n)]))


def test_disjoint_complete_deterministic():
    df = _df()
    tr, te = train_test(df, seed=1)
    assert not set(tr) & set(te)
    assert sorted(tr + te) == sorted(df["nfl_id"].to_list())
    assert len(te) == 18
    assert train_test(df, seed=1) == (tr, te)
    assert train_test(df.sample(fraction=1.0, shuffle=True, seed=3), seed=1) == (tr, te)  # row order irrelevant


def test_stratified_by_year():
    tr, te = train_test(_df(), seed=1)
    years = _df().filter(pl.col("nfl_id").is_in(te))["draft_year"].value_counts()["count"].to_list()
    assert max(years) - min(years) <= 1


def test_cv_folds_partition_training_ids():
    df = _df(70)
    folds = list(cv_folds(df, seed=2))
    assert len(folds) == 50
    for r in range(10):
        vals = [v for rr, _, _, v in folds if rr == r]
        assert sorted(sum(vals, [])) == sorted(df["nfl_id"].to_list())  # each repeat covers every id once
    for _, _, a, b in folds:
        assert not set(a) & set(b)
