import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.evaluate import _cv_r2, boot_r2, holm


def test_holm_matches_hand_computation():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["c"], 0.06) and np.isclose(adj["b"], 0.06)
    assert holm({"a": 0.5, "b": 0.9})["b"] == 1.0                    # capped at 1


def test_boot_r2_point_values_and_ci():
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    good, base = y + rng.normal(scale=0.3, size=40), np.zeros(40)
    b = boot_r2(y, {"B": base, "G": good}, train_mean=0.0, seed=1, n=2000)
    assert np.isclose(b["B"]["r2"], 0.0)
    assert b["G"]["gain_r2"] > 0.5 and b["G"]["gain_ci"][0] > 0
    assert b["G"]["r2_ci"][0] <= b["G"]["r2"] <= b["G"]["r2_ci"][1]


def test_cv_r2_drops_when_signal_column_is_permuted():
    rng = np.random.default_rng(2)
    n = 60
    X = pd.DataFrame({"s": rng.normal(size=n), "z": rng.normal(size=n)}, index=range(n))
    y = dict(zip(range(n), 2 * X["s"] + rng.normal(scale=0.5, size=n)))
    folds = [(0, k, [i for i in range(n) if i % 5 != k], [i for i in range(n) if i % 5 == k]) for k in range(5)]
    ys = [y] * 5
    obs = _cv_r2(LinearRegression(), X, folds, ys)
    perm = _cv_r2(LinearRegression(), X, folds, ys, ["s"], rng.permutation(n))
    noise = _cv_r2(LinearRegression(), X, folds, ys, ["z"], rng.permutation(n))
    assert obs > 0.8 and perm < 0.2 and abs(noise - obs) < 0.1
