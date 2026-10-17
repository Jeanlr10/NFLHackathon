"""Exploratory Study 3: what Combine tracking does tell you (DECISIONS 2026-10-18; pre-specified, exploratory).

Pooled over all positions, using the tracked 40-yard dash (T40). Excludes the 33 sealed test prospects of
Studies 1 and 2. No sealed test set: evidence is nested repeated CV plus a permutation test.

  E1 validity      stopwatch 40 and 10-yd split predicted from T40 alone
  E2 reliability   test-retest of T40 features and their overlap with stopwatch times (descriptive)
  E3 draft value   log draft pick: baseline vs baseline + T40
  E4 career starts games started per available season: baseline (+ pick) vs baseline + T40

Run: uv run python -m src.explore   (writes results/explore/explore.json)
"""
import json
import time

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, KFold, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import io
from src.evaluate import holm
from src.features import per_trace
from src.link import UNDRAFTED_PICK
from src.models import ALPHAS, INNER_FOLDS, L1_RATIOS
from src.study import STUDIES

T40 = ["start_accel", "t_2yd", "t_5yd", "peak_speed", "duration", "path_eff"]
STOPWATCH = ["forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical", "broad_jump"]
SIZE_DRILLS = ["combine_height", "combine_weight", "arm_length", "forty", "ten_yd_split", "vertical", "broad_jump"]
SEASONS_AVAILABLE = {2023: 3, 2024: 2, 2025: 1}
N_PERM = 200
OUT = io.ROOT / "results" / "explore"


# ---------- data ----------

def forty_traces() -> pl.DataFrame:
    T = io.combine_tracking().filter(pl.col("drill_name") == "FORTY_YARD_DASH")
    return per_trace(T)


def best_attempt(tr: pl.DataFrame) -> pl.DataFrame:
    return (tr.sort("peak_speed", descending=True, nulls_last=True).group_by("nfl_id").first()
              .select("nfl_id", *[pl.col(c).fill_nan(None) for c in T40]))


def sealed_ids() -> set[int]:
    out = set()
    for make in STUDIES.values():
        st = make()
        out |= set(pl.read_parquet(st.prospects).filter(pl.col("split") == "test")["nfl_id"].to_list())
    return out


def table(tr: pl.DataFrame) -> pl.DataFrame:
    c = io.combine_results()
    pick = io.players().select("nfl_id", "draft_overall_pick")
    car = io.career().select("nfl_id", "career_games_started")
    d = (c.join(best_attempt(tr), on="nfl_id").join(pick, on="nfl_id", how="left").join(car, on="nfl_id", how="left")
          .filter(~pl.col("nfl_id").is_in(list(sealed_ids()))))
    pos = sorted(d["combine_position"].unique().to_list())
    return d.with_columns(
        pl.col("draft_overall_pick").is_null().cast(pl.Float64).alias("undrafted"),
        pl.col("draft_overall_pick").fill_null(UNDRAFTED_PICK).cast(pl.Float64).log().alias("log_pick"),
        (pl.col("career_games_started").fill_null(0) / pl.col("draft_year").replace_strict(SEASONS_AVAILABLE))
        .alias("starts_per_season"),
        *[(pl.col("combine_position") == p).cast(pl.Float64).alias(f"pos_{p}") for p in pos[1:]],
        *[(pl.col("draft_year") == y).cast(pl.Float64).alias(f"year_{y}") for y in (2024, 2025)],
        (pl.col("combine_position") + "_" + pl.col("draft_year").cast(pl.Utf8)).alias("stratum"),
    ).sort("nfl_id")


# ---------- models ----------

def enet(seed: int) -> GridSearchCV:
    pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         TransformedTargetRegressor(ElasticNet(max_iter=50_000), transformer=StandardScaler()))
    grid = {"transformedtargetregressor__regressor__alpha": ALPHAS,
            "transformedtargetregressor__regressor__l1_ratio": L1_RATIOS}
    return GridSearchCV(pipe, grid, cv=KFold(INNER_FOLDS, shuffle=True, random_state=seed),
                        scoring="neg_mean_squared_error", n_jobs=-1)


def outer(d: pl.DataFrame, seed: int):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=seed)
    for k, (a, b) in enumerate(rskf.split(np.zeros(d.height), d["stratum"].to_numpy())):
        yield k // 5, a, b


def r2(y, p, m):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - m) ** 2)


def nested_r2(d: pl.DataFrame, y: str, sets: dict, seed: int) -> dict:
    """Pooled out-of-fold R² per repeat for each named column set, nested tuning."""
    X = d.to_pandas()
    yy = d[y].to_numpy()
    acc = {k: {} for k in sets}
    for rep, a, b in outer(d, seed):
        for k, cols in sets.items():
            p = enet(seed).fit(X.iloc[a][cols], yy[a]).predict(X.iloc[b][cols])
            s = acc[k].setdefault(rep, [0.0, 0.0])
            s[0] += np.sum((yy[b] - p) ** 2)
            s[1] += np.sum((yy[b] - yy[a].mean()) ** 2)
    return {k: np.array([1 - v[0] / v[1] for _, v in sorted(reps.items())]) for k, reps in acc.items()}


def _fixed_cv(est, X, yy, folds, cols, perm_cols=None, perm=None) -> float:
    X = X.copy()
    if perm_cols is not None:
        X.loc[:, perm_cols] = X[perm_cols].to_numpy()[perm]
    by = {}
    for rep, a, b in folds:
        p = clone(est).fit(X.iloc[a][cols], yy[a]).predict(X.iloc[b][cols])
        s = by.setdefault(rep, [0.0, 0.0])
        s[0] += np.sum((yy[b] - p) ** 2)
        s[1] += np.sum((yy[b] - yy[a].mean()) ** 2)
    return float(np.mean([1 - u / v for u, v in by.values()]))


def permutation_p(d: pl.DataFrame, y: str, cols: list[str], seed: int) -> dict:
    X = d.to_pandas()
    yy = d[y].to_numpy()
    est = clone(enet(seed).fit(X[cols], yy).best_estimator_)
    folds = list(outer(d, seed))
    obs = _fixed_cv(est, X, yy, folds, cols)
    rng = np.random.default_rng(seed)
    null = np.array(Parallel(n_jobs=-1)(delayed(_fixed_cv)(est, X, yy, folds, cols, T40, rng.permutation(len(yy)))
                                        for _ in range(N_PERM)))
    return dict(cv_r2_fixed=round(obs, 4), null_mean=round(float(null.mean()), 4),
                null_p95=round(float(np.percentile(null, 95)), 4),
                p=float((1 + np.sum(null >= obs)) / (1 + N_PERM)))


def compare(d: pl.DataFrame, y: str, base: list[str], seed: int) -> dict:
    d = d.drop_nulls(y)
    r = nested_r2(d, y, {"base": base, "base+T40": base + T40}, seed)
    g = r["base+T40"] - r["base"]
    return dict(n=d.height, r2_base=round(float(r["base"].mean()), 4), r2_base_t40=round(float(r["base+T40"].mean()), 4),
                gain_mean=round(float(g.mean()), 4), gain_sd=round(float(g.std(ddof=1)), 4),
                repeats_gain_gt0=int((g > 0).sum()), gain_per_repeat=[round(float(v), 4) for v in g],
                permutation=permutation_p(d, y, base + T40, seed))


# ---------- descriptive ----------

def spearman(a, b) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return None
    return float(pl.DataFrame(dict(a=a[ok], b=b[ok])).select(pl.corr("a", "b", method="spearman")).item())


def reliability(tr: pl.DataFrame, d: pl.DataFrame) -> dict:
    keep = d["nfl_id"].to_list()
    tr = tr.filter(pl.col("nfl_id").is_in(keep)).sort("nfl_id", "attempt")
    two = tr.group_by("nfl_id", maintain_order=True).head(2).with_columns(pl.int_range(pl.len()).over("nfl_id").alias("k"))
    w = two.pivot(on="k", index="nfl_id", values=T40).drop_nulls()
    out = {}
    for c in T40:
        a, b = w[f"{c}_0"].to_numpy().astype(float), w[f"{c}_1"].to_numpy().astype(float)
        ov = {s: spearman(d[c].to_numpy().astype(float), d[s].to_numpy().astype(float)) for s in STOPWATCH}
        top = max((k for k in ov if ov[k] is not None), key=lambda k: abs(ov[k]))
        out[c] = dict(retest_rho=round(spearman(a, b), 3), retest_n=w.height,
                      max_abs_rho_stopwatch=round(abs(ov[top]), 3), with_=top)
    return out


def main() -> None:
    t0 = time.time()
    seed = io.config()["seed"]
    tr = forty_traces()
    d = table(tr)
    pos = [c for c in d.columns if c.startswith("pos_")]
    yrs = ["year_2024", "year_2025"]
    base_draft = pos + yrs + SIZE_DRILLS
    res = dict(note="EXPLORATORY Study 3 (DECISIONS 2026-10-18). Repeated nested CV; no sealed test set.",
               n_prospects=d.height, by_position=dict(d.group_by("combine_position").len().sort("combine_position").iter_rows()),
               excluded_sealed_test=len(sealed_ids()))
    e1 = {}
    for y in ("forty", "ten_yd_split"):
        dd = d.drop_nulls(y)
        r = nested_r2(dd, y, {"T40": T40, "T40+position": T40 + pos}, seed)
        e1[y] = dict(n=dd.height, r2_t40=round(float(r["T40"].mean()), 4), r2_t40_sd=round(float(r["T40"].std(ddof=1)), 4),
                     r2_t40_position=round(float(r["T40+position"].mean()), 4))
    res["E1_validity"] = e1
    print("E1", e1, flush=True)
    res["E2_reliability"] = reliability(tr, d)
    print("E2 done", flush=True)
    res["E3_draft"] = compare(d, "log_pick", base_draft, seed)
    print("E3", {k: v for k, v in res["E3_draft"].items() if k != "gain_per_repeat"}, flush=True)
    res["E4_starts"] = compare(d, "starts_per_season", base_draft + ["log_pick", "undrafted"], seed)
    print("E4", {k: v for k, v in res["E4_starts"].items() if k != "gain_per_repeat"}, flush=True)
    adj = holm({"E3": res["E3_draft"]["permutation"]["p"], "E4": res["E4_starts"]["permutation"]["p"]})
    for e, k in (("E3", "E3_draft"), ("E4", "E4_starts")):
        r = res[k]
        r["permutation"]["p_holm"] = round(adj[e], 4)
        r["verdict"] = ("positive" if r["gain_mean"] > 0 and r["repeats_gain_gt0"] >= 9 and adj[e] < 0.05 else "null")
    res["runtime_s"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "explore.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k.startswith("E")}, indent=1))


if __name__ == "__main__":
    main()
