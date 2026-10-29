"""Exploratory Study 4: checks prompted by the proposal feedback (DECISIONS 2026-10-29; pre-specified, exploratory).

Training prospects only; both test sets stay sealed.
  A  baseline without draft position (B_nd, B_nd+C)
  B  B+C vs B gain by draft class, from the saved Phase 4 out-of-fold predictions
  C  raw vs time- and distance-scaled change-of-direction composite
  D  rookie-season outcome window (B, B+C)
  E  conformal interval widths, described from existing results (no new run)

Run: STUDY=dl uv run python -m src.explore_feedback; then STUDY=db (each merges into results/explore/feedback.json).
src.models.design reads the STUDY variable, so each study runs in its own process.
"""
import json
import time

import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src import io, outcomes
from src.features import DT, FAMILY, family_of, per_player
from src.models import ALPHAS, INNER_FOLDS, L1_RATIOS, FamilyComposite, design, oos_r2
from src.split import cv_folds
from src.study import STUDY, STUDIES

OUT = io.ROOT / "results" / "explore" / "feedback.json"
COD = FAMILY["cod"]
SCALE = {"peak_decel": 2, "cut_entry_speed": 1, "cut_exit_accel": 2}   # power of T in x * T^p / L
C_OUTCOME = {"dl": "first_step_accel", "db": "break_accel"}
MIN_PER_HALF, N_BOOT = 15, 2000


class Composite(FamilyComposite):
    """FamilyComposite restricted to the families present in `columns` (here: CoD only)."""

    def _families(self):
        fams = {f: [i for i, c in enumerate(self.columns) if family_of(c) == f] for f in FAMILY}
        return {f: idx for f, idx in fams.items() if idx}


def enet(transformers: list, seed: int) -> GridSearchCV:
    pipe = Pipeline([("pre", ColumnTransformer(transformers)),
                     ("en", TransformedTargetRegressor(ElasticNet(max_iter=50_000), transformer=StandardScaler()))])
    grid = {"en__regressor__alpha": ALPHAS, "en__regressor__l1_ratio": L1_RATIOS}
    return GridSearchCV(pipe, grid, cv=KFold(INNER_FOLDS, shuffle=True, random_state=seed),
                        scoring="neg_mean_squared_error", n_jobs=-1)


def builders(st, cols: dict) -> dict:
    num = list(st.base_num)
    years = ["year_2024", "year_2025"]
    numt = lambda c: ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), c)  # noqa: E731
    B = [numt(num), ("bin", StandardScaler(), ["undrafted"] + years)]
    Bnd = [numt([c for c in num if c != "log_pick"]), ("bin", StandardScaler(), years)]
    comp = lambda name, c: (name, make_pipeline(Composite(list(c)), StandardScaler()), c)  # noqa: E731
    miss = ("miss", StandardScaler(), cols["miss"])
    return {"B": B, "B_nd": Bnd, "B_nd+C": Bnd + [comp("comp", cols["trk"]), miss],
            "B+C": B + [comp("comp", cols["trk"]), miss],
            "B+CoD_raw": B + [comp("cod", cols["cod_raw"])], "B+CoD_scaled": B + [comp("cod", cols["cod_scaled"])]}


# ---------- data ----------

def scaled_cod(st, feats: pl.DataFrame) -> pl.DataFrame:
    """Per-player CoD features scaled per trace by T and L (T = frames * DT, L = path length), averaged as in per_player."""
    if st.name == "dl":
        from src.features import ALL_DRILLS as drills, COD_DRILLS as cod, START_DRILLS as start
    else:
        from src.db_features import COD as cod, DRILLS as drills, START as start
    tr = pl.read_parquet(st.interim / "features_per_trace.parquet")
    raw = (io.combine_tracking().filter(pl.col("event_id").is_in(tr["event_id"].implode()))
             .select("event_id", "time", "x", "y").sort("event_id", "time"))
    L = (raw.with_columns(pl.col("x").diff().over("event_id").alias("dx"), pl.col("y").diff().over("event_id").alias("dy"))
            .group_by("event_id").agg((pl.col("dx") ** 2 + pl.col("dy") ** 2).sqrt().sum().alias("L")))
    tr = tr.join(L, on="event_id", how="left").with_columns((pl.col("frames") * DT).alias("T"))
    # sanity: the raw per-player table rebuilt from per-trace rows matches features.parquet
    raw_wide = per_player(tr, start, cod, drills)
    rc = [c for c in raw_wide.columns if c != "nfl_id" and family_of(c) == "cod"]
    chk = raw_wide.select("nfl_id", *rc).join(feats.select("nfl_id", *rc), on="nfl_id", suffix="_f")
    for c in rc:
        a, b = chk[c].fill_nan(None).to_numpy().astype(float), chk[f"{c}_f"].fill_nan(None).to_numpy().astype(float)
        assert np.allclose(a, b, equal_nan=True), c
    sc = tr.with_columns([(pl.col(k) * pl.col("T") ** p / pl.when(pl.col("L") > 0).then(pl.col("L")))
                          .alias(k) for k, p in SCALE.items()])
    wide = per_player(sc, start, cod, drills)
    keep = [c for c in wide.columns if c != "nfl_id" and family_of(c) == "cod"]
    return wide.select("nfl_id", *[pl.col(c).fill_nan(None).alias(f"sc_{c}") for c in keep])


def fold_scores(plays: pl.DataFrame, st, outs, fit_ids, keep) -> dict:
    out = {}
    for o in outs:
        s = outcomes.player_scores(plays, o, fit_ids=fit_ids, min_plays=st.min_plays[o]).filter(pl.col("nfl_id").is_in(keep))
        out[o] = dict(zip(s["nfl_id"].to_list(), s["score"].to_list()))
    return out


def cv_run(st, p, Xpd, plays, plan: dict, seed: int) -> pl.DataFrame:
    """plan: {outcome: [feature sets]}. Same folds and per-fold outcome scores as Phase 4."""
    train_ids = p["nfl_id"].to_list()
    recs = []
    for rep, fold, tr, va in cv_folds(p, seed):
        ys = fold_scores(plays, st, list(plan), tr, train_ids)
        for o, sets in plan.items():
            tr_o = [i for i in tr if ys[o].get(i) is not None]
            va_o = [i for i in va if ys[o].get(i) is not None]
            ytr = np.array([ys[o][i] for i in tr_o])
            for fs in sets:
                gs = enet(BUILD[fs], seed).fit(Xpd.loc[tr_o], ytr)
                recs += [dict(outcome=o, feature_set=fs, repeat=rep, nfl_id=i, y=float(ys[o][i]), pred=float(q),
                              train_mean=float(ytr.mean())) for i, q in zip(va_o, gs.predict(Xpd.loc[va_o]))]
        print(f"{st.name} repeat {rep} fold {fold}", flush=True)
    return pl.DataFrame(recs)


# ---------- summaries ----------

def r2_by_repeat(oof: pl.DataFrame, keys=("outcome", "feature_set", "repeat")) -> pl.DataFrame:
    return oof.group_by(*keys).agg(
        pl.map_groups(["y", "pred", "train_mean"], lambda s: oos_r2(*(x.to_numpy() for x in s)),
                      returns_scalar=True, return_dtype=pl.Float64).alias("r2"), pl.col("nfl_id").n_unique().alias("n"))


def stats(v: np.ndarray) -> dict:
    return dict(mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4), min=round(float(v.min()), 4),
                max=round(float(v.max()), 4), repeats_gt0=int((v > 0).sum()),
                consistent=bool(v.mean() > 0 and (v > 0).sum() >= 8))


def contrast(r: pl.DataFrame, o: str, a: str, b: str, extra=()) -> dict:
    """R2(a) - R2(b), paired by repeat (and `extra` keys)."""
    keys = ["repeat", *extra]
    x = r.filter((pl.col("outcome") == o) & (pl.col("feature_set") == a)).select(*keys, pl.col("r2").alias("a"))
    y = r.filter((pl.col("outcome") == o) & (pl.col("feature_set") == b)).select(*keys, pl.col("r2").alias("b"))
    j = x.join(y, on=keys).sort(keys)
    return stats((j["a"] - j["b"]).to_numpy())


def r2_mean(r, o, fs) -> float:
    return round(float(r.filter((pl.col("outcome") == o) & (pl.col("feature_set") == fs))["r2"].mean()), 4)


def split_half(plays: pl.DataFrame, o: str, ids: list[int], seed: int) -> dict:
    d = plays.filter(pl.col("nfl_id").is_in(ids)).drop_nulls([o, "lined_up_position"])
    d = d.with_columns((pl.col(o) - pl.col(o).mean().over("lined_up_position")).alias("v"))
    h = (d.with_columns((pl.col("game_id") % 2).alias("half")).group_by("nfl_id", "half")
          .agg(pl.col("v").mean(), pl.len().alias("n")).filter(pl.col("n") >= MIN_PER_HALF)
          .pivot(on="half", index="nfl_id", values="v").drop_nulls())
    if h.height < 10:
        return dict(players=h.height, sb=None, ci=None)
    a, b = h["0"].to_numpy(), h["1"].to_numpy()
    rng = np.random.default_rng(seed)
    sb = lambda x: 2 * x / (1 + x)  # noqa: E731
    boots = [np.corrcoef(a[i], b[i])[0, 1] for i in (rng.integers(0, len(a), len(a)) for _ in range(N_BOOT))]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return dict(players=h.height, sb=round(float(sb(np.corrcoef(a, b)[0, 1])), 3), ci=[round(float(sb(lo)), 3), round(float(sb(hi)), 3)])


def widths(st) -> dict:
    d = json.loads((st.results / "conformal_val.json").read_text())["results"]
    out = {}
    for o, v in d.items():
        for learner, sets in v.items():
            for fs, r in sets.items():
                c = r["cvp_0.8"]
                out[f"{o} {learner} {fs}"] = dict(cvp80_width_mean=c["width_mean"],
                                                  cvp80_sd_over_mean=round(c["width_sd_across_players"] / c["width_mean"], 3),
                                                  spearman_width_vs_abs_error=r["abstention"]["spearman_width_vs_error"])
    return out


BUILD: dict = {}


def study(name: str) -> dict:
    global BUILD
    st = STUDIES[name]()
    seed = io.config()["seed"]
    allp = pl.read_parquet(st.prospects)
    test_ids = set(allp.filter(pl.col("split") == "test")["nfl_id"].to_list())
    p = allp.filter(pl.col("split") == "train")
    train_ids = p["nfl_id"].to_list()
    feats = pl.read_parquet(st.features)
    plays = pl.read_parquet(st.plays).filter(pl.col("nfl_id").is_in(train_ids))
    assert not test_ids & set(plays["nfl_id"].to_list()) and not test_ids & set(train_ids)
    sc = scaled_cod(st, feats)
    X = design(p, feats).join(sc, on="nfl_id", how="left")
    trk = [c for c in feats.columns if c != "nfl_id"]
    cols = {"trk": trk, "miss": [c for c in X.columns if c.startswith("miss__")],
            "cod_raw": [c for c in trk if family_of(c) == "cod"], "cod_scaled": [c for c in sc.columns if c != "nfl_id"]}
    BUILD = builders(st, cols)
    Xpd = X.to_pandas().set_index("nfl_id")
    assert not test_ids & set(Xpd.index)
    res = dict(n_train=len(train_ids), cod_features=len(cols["cod_raw"]))

    # A + C (full window)
    plan = {o: ["B", "B_nd", "B_nd+C"] for o in st.outcomes}
    plan[C_OUTCOME[name]] += ["B+CoD_raw", "B+CoD_scaled"]
    r = r2_by_repeat(cv_run(st, p, Xpd, plays, plan, seed))
    res["A_no_draft"] = {o: dict(r2_B=r2_mean(r, o, "B"), r2_B_nd=r2_mean(r, o, "B_nd"), r2_B_nd_C=r2_mean(r, o, "B_nd+C"),
                                 draft_value=contrast(r, o, "B", "B_nd"), tracking_gain_on_B_nd=contrast(r, o, "B_nd+C", "B_nd"))
                         for o in st.outcomes}
    o = C_OUTCOME[name]
    Z = X.select(cols["cod_raw"] + cols["cod_scaled"]).to_numpy().astype(float)
    k = len(cols["cod_raw"])
    zr = Composite(cols["cod_raw"]).fit(Z[:, :k]).transform(Z[:, :k])[:, 0]
    zs = Composite(cols["cod_scaled"]).fit(Z[:, k:]).transform(Z[:, k:])[:, 0]
    res["C_scaled_cod"] = dict(outcome=o, r2_B=r2_mean(r, o, "B"), r2_raw=r2_mean(r, o, "B+CoD_raw"),
                               r2_scaled=r2_mean(r, o, "B+CoD_scaled"),
                               gain_raw=contrast(r, o, "B+CoD_raw", "B"), gain_scaled=contrast(r, o, "B+CoD_scaled", "B"),
                               scaled_minus_raw=contrast(r, o, "B+CoD_scaled", "B+CoD_raw"),
                               spearman_raw_vs_scaled_composite=round(float(pl.DataFrame(dict(a=zr, b=zs)).select(
                                   pl.corr("a", "b", method="spearman")).item()), 3))

    # B: by draft class, from the saved Phase 4 OOF predictions
    oof = (pl.read_parquet(st.interim / "oof_val.parquet")
             .filter((pl.col("learner") == "enet") & pl.col("feature_set").is_in(["B", "B+C"]))
             .join(p.select("nfl_id", "draft_year"), on="nfl_id"))
    assert not test_ids & set(oof["nfl_id"].to_list())
    rc = r2_by_repeat(oof, ("outcome", "feature_set", "repeat", "draft_year"))
    res["B_by_class"] = {}
    for o in st.outcomes:
        per = {}
        for y in (2023, 2024, 2025):
            ry = rc.filter(pl.col("draft_year") == y)
            per[str(y)] = dict(n=int(ry.filter((pl.col("outcome") == o) & (pl.col("feature_set") == "B"))["n"].max()),
                               gain=contrast(ry, o, "B+C", "B"))
        per["consistent_all_classes"] = all(per[str(y)]["gain"]["repeats_gt0"] >= 8 for y in (2023, 2024, 2025))
        res["B_by_class"][o] = per

    # D: rookie season only
    rook = plays.join(p.select("nfl_id", "draft_year"), on="nfl_id").filter(pl.col("season") == pl.col("draft_year")).drop("draft_year")
    rr = r2_by_repeat(cv_run(st, p, Xpd, rook, {o: ["B", "B+C"] for o in st.outcomes}, seed))
    res["D_rookie"] = {}
    for o in st.outcomes:
        full = outcomes.player_scores(plays, o, fit_ids=train_ids, min_plays=st.min_plays[o])
        rk = outcomes.player_scores(rook, o, fit_ids=train_ids, min_plays=st.min_plays[o])
        j = full.select("nfl_id", pl.col("score").alias("f")).join(rk.select("nfl_id", pl.col("score").alias("r")), on="nfl_id")
        by = rk.join(p.select("nfl_id", "draft_year"), on="nfl_id").group_by("draft_year").len().sort("draft_year")
        byf = full.join(p.select("nfl_id", "draft_year"), on="nfl_id").group_by("draft_year").len().sort("draft_year")
        res["D_rookie"][o] = dict(
            n_eligible_by_class={str(a): b for a, b in by.iter_rows()},
            n_full_window_by_class={str(a): b for a, b in byf.iter_rows()},
            split_half_rookie=split_half(rook, o, train_ids, seed), split_half_full=split_half(plays, o, train_ids, seed),
            spearman_rookie_vs_full=round(float(j.select(pl.corr("f", "r", method="spearman")).item()), 3),
            r2_B=r2_mean(rr, o, "B"), r2_BC=r2_mean(rr, o, "B+C"), gain=contrast(rr, o, "B+C", "B"))

    res["E_widths"] = widths(st)
    return res


def main() -> None:
    t0 = time.time()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["note"] = ("Exploratory Study 4 (DECISIONS 2026-10-29). Training prospects only; test sets not read. "
                   "Gains are R^2 differences over 10 CV repeats; repeat SDs are not CIs. No multiplicity correction.")
    res[STUDY.name] = study(STUDY.name) | dict(runtime_s=round(time.time() - t0, 1))
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res[STUDY.name], indent=2))


if __name__ == "__main__":
    main()
