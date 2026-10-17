import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from src.conformal import cv_plus_interval, fold_intervals, p_below, split_interval


def _data(n=80, m=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + m, 3))
    y = X @ [1.0, -0.5, 0.2] + rng.normal(scale=0.7, size=n + m)
    return X[:n], y[:n], X[n:], y[n:]


def _manual_cvplus(X, y, Xn, level, cv):
    mu = np.empty((len(Xn), len(y)))
    r = np.empty(len(y))
    for a, b in cv.split(X):
        m = LinearRegression().fit(X[a], y[a])
        r[b] = np.abs(y[b] - m.predict(X[b]))
        mu[:, b] = m.predict(Xn)[:, None]
    return cv_plus_interval(mu, r, level)


def test_cv_plus_matches_mapie():
    from mapie.regression import CrossConformalRegressor
    X, y, Xn, _ = _data()
    cv = KFold(5, shuffle=True, random_state=3)
    mp = CrossConformalRegressor(LinearRegression(), confidence_level=[0.8, 0.9], method="plus", cv=cv)
    mp.fit_conformalize(X, y)
    _, iv = mp.predict_interval(Xn)
    for k, lv in enumerate((0.8, 0.9)):
        lo, hi = _manual_cvplus(X, y, Xn, lv, cv)
        assert np.allclose(lo, iv[:, 0, k], atol=1e-8) and np.allclose(hi, iv[:, 1, k], atol=1e-8)


def test_split_interval_rank_and_coverage():
    rng = np.random.default_rng(1)
    cal = rng.normal(size=19)
    lo, hi = split_interval(np.zeros(1), cal, 0.9)
    assert np.isclose(hi[0], np.sort(np.abs(cal))[17])          # ceil(20 * 0.9) = 18th smallest
    lo, hi = split_interval(np.zeros(1), cal[:5], 0.9)
    assert np.isinf(hi[0])                                      # too few calibration points for 90%
    covered = []
    for s in range(300):                                        # marginal coverage >= level
        r = np.random.default_rng(s).normal(size=41)
        lo, hi = split_interval(np.zeros(1), r[:40], 0.8)
        covered.append(lo[0] <= r[40] <= hi[0])
    assert np.mean(covered) >= 0.75


def test_fold_intervals_cover_on_synthetic_data():
    X, y, Xn, yn = _data(n=120, m=400, seed=2)
    r = fold_intervals(LinearRegression(), pd.DataFrame(X), y, pd.DataFrame(Xn), seed=0)
    for meth in ("cvp", "spl"):
        cov = np.mean((yn >= r[f"{meth}_lo_0.9"]) & (yn <= r[f"{meth}_hi_0.9"]))
        assert cov > 0.85
        assert np.all(r[f"{meth}_hi_0.9"] - r[f"{meth}_lo_0.9"] >= r[f"{meth}_hi_0.8"] - r[f"{meth}_lo_0.8"] - 1e-12)


def test_p_below_is_a_probability_and_monotone():
    mu = np.array([[0.0, 0.0, 0.0, 0.0], [5.0, 5.0, 5.0, 5.0]])
    e = np.array([-1.0, -0.5, 0.5, 1.0])
    p = p_below(mu, e, 0.0)
    assert np.allclose(p, [0.5, 0.0])
    assert p_below(mu, e, 10.0).tolist() == [1.0, 1.0]


def test_normalized_split_tracks_heteroscedastic_noise():
    from src.conformal import normalized_split
    rng = np.random.default_rng(5)
    n, m = 300, 2000
    X = rng.normal(size=(n + m, 2))
    z = rng.uniform(0, 1, size=n + m)                       # noise grows with z
    y = X @ [1.0, 0.5] + rng.normal(size=n + m) * (0.1 + 2 * z)
    Xd, Zd = pd.DataFrame(X), pd.DataFrame({"z": z})
    r = normalized_split(LinearRegression(), Xd.iloc[:n], y[:n], Zd.iloc[:n], Xd.iloc[n:], Zd.iloc[n:], seed=0)
    yn = y[n:]
    cov = np.mean((yn >= r["nsp_lo_0.8"]) & (yn <= r["nsp_hi_0.8"]))
    assert 0.75 < cov < 0.86
    assert np.corrcoef(r["sigma"], z[n:])[0, 1] > 0.9
