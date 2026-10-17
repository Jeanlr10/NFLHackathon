import numpy as np
import pandas as pd
import polars as pl

from src.models import (BASE_BIN, BASE_NUM, FamilyComposite, baseline_frame, oos_r2, preprocessor,
                        tracking_frame)


def _prospects():
    return pl.DataFrame(dict(nfl_id=[1, 2, 3], draft_pick=[1, 100, 260], undrafted=[False, False, True],
                             draft_year=[2023, 2024, 2025], combine_height=[75.0, 76.0, 74.0],
                             combine_weight=[300.0, 290.0, 280.0], arm_length=[33.0, 34.0, None],
                             forty=[4.9, None, 5.1], ten_yd_split=[1.7, 1.8, 1.75], vertical=[30.0, 31.0, 29.0],
                             broad_jump=[110.0, 105.0, 100.0], bench_reps=[None, 25.0, 30.0],
                             three_cone=[7.5, 7.6, 7.7], short_shuttle=[4.5, 4.6, 4.7]))


def test_baseline_columns_follow_prereg():
    b = baseline_frame(_prospects())
    assert set(b.columns) == {"nfl_id", *BASE_NUM, *BASE_BIN}
    assert "three_cone" not in b.columns and "short_shuttle" not in b.columns
    assert b["log_pick"].to_list() == [0.0, np.log(100), np.log(260)]
    assert b["year_2024"].to_list() == [0, 1, 0] and b["year_2025"].to_list() == [0, 0, 1]


def test_drill_missing_flag_marks_absent_drills_only():
    feats = pl.DataFrame(dict(nfl_id=[1, 2], forty__peak_speed=[9.0, None], forty__t_5yd=[1.4, None],
                              bag__peak_speed=[5.0, 6.0]))
    t = tracking_frame(pl.DataFrame(dict(nfl_id=[1, 2, 3])), feats)
    assert t["miss__forty"].to_list() == [0, 1, 1]
    assert t["miss__bag"].to_list() == [0, 0, 1]


def test_composite_sign_points_to_faster():
    """Start family: higher accel and lower times both mean faster; composite must rise with speed."""
    rng = np.random.default_rng(0)
    quick = rng.normal(size=60)
    cols = ["forty__start_accel", "forty__t_2yd", "forty__t_5yd", "bag__path_eff", "bag__peak_decel"]
    X = np.column_stack([quick, -quick, -quick, rng.normal(size=60), rng.normal(size=60)])
    X += rng.normal(scale=0.1, size=X.shape)
    fc = FamilyComposite(cols).fit(X)
    z = fc.transform(X)
    assert z.shape == (60, 3)
    assert np.corrcoef(z[:, 0], quick)[0, 1] > 0.95          # start is the first family


def test_transforms_fit_on_training_rows_only():
    """A fitted preprocessor transforms each validation row on its own: other validation rows have no effect."""
    rng = np.random.default_rng(1)
    n = 30
    df = pd.DataFrame({c: rng.normal(size=n) for c in BASE_NUM} | {c: rng.integers(0, 2, n).astype(float) for c in BASE_BIN})
    df.loc[:4, "forty"] = np.nan
    df.loc[25, "forty"] = np.nan
    tr, va = df.iloc[:20], df.iloc[20:]
    pre = preprocessor("B", {}).fit(tr)
    alone = pre.transform(va.iloc[[5]])
    shifted = va.copy()
    shifted.iloc[[0, 1, 2, 3, 4, 6, 7, 8, 9]] *= 100
    assert np.allclose(pre.transform(shifted)[5], alone[0])
    med = tr["forty"].median()
    assert np.isclose(pre.transform(va.iloc[[5]])[0, BASE_NUM.index("forty")],
                      pre.transform(va.iloc[[5]].fillna({"forty": med}))[0, BASE_NUM.index("forty")])


def test_oos_r2_against_training_mean():
    y = np.array([1.0, 2.0, 3.0])
    assert oos_r2(y, y, np.full(3, 2.0)) == 1.0
    assert oos_r2(y, np.full(3, 2.0), np.full(3, 2.0)) == 0.0
    assert oos_r2(y, np.full(3, 5.0), np.full(3, 2.0)) < 0
