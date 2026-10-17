"""Phase 4: baseline and tracking models, validated by repeated CV inside the training prospects only.

PREREG "Models". Everything that learns from data is refit inside each outer training fold:
  - outcome scores (role means, empirical-Bayes prior) via outcomes.player_scores(fit_ids=fold train)
  - imputation, scaling, family composites (PCA), and the elastic-net / LightGBM hyperparameters
    (inner 5-fold grid search over the whole pipeline).
The test prospects are never read here.

Run: uv run python -m src.models   (writes results/models_val.json; OOF predictions to data/interim/)
"""
import json
import time

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src import io, outcomes
from src.features import FAMILY, SHORT, family_of
from src.study import STUDY
from src.split import cv_folds

BASE_NUM = list(STUDY.base_num)   # PREREG baseline (Study 2 drops bench: PREREG_DB Section 6)
BASE_BIN = ["undrafted", "year_2024", "year_2025"]
L1_RATIOS = [0.01, 0.1, 0.5, 0.9]
ALPHAS = np.logspace(-3, 2, 26)          # on standardized y
LGB_TREES = [5, 10, 25, 50, 100, 150, 200, 300]
INNER_FOLDS = 5
# "Higher = faster/sharper" direction of each feature, used only to orient each composite's sign.
DIRECTION = {"start_accel": 1, "t_2yd": -1, "t_5yd": -1, "peak_decel": 1, "cut_entry_speed": 1,
             "cut_speed_kept": 1, "cut_exit_accel": 1, "path_eff": 1, "peak_speed": 1, "duration": -1}
OOF_PATH = STUDY.interim / "oof_val.parquet"
EMB_PATH = STUDY.embeddings
EMB_PCA = 8


# ---------- design matrices (no fitting here) ----------

def baseline_frame(p: pl.DataFrame) -> pl.DataFrame:
    """PREREG baseline: log pick, undrafted flag, draft year (dummies), size, 40, 10-yd split, jumps, bench.
    3-cone and shuttle are excluded (PREREG)."""
    return p.select(
        "nfl_id",
        pl.col("draft_pick").cast(pl.Float64).log().alias("log_pick"),
        pl.col("undrafted").cast(pl.Float64),
        (pl.col("draft_year") == 2024).cast(pl.Float64).alias("year_2024"),
        (pl.col("draft_year") == 2025).cast(pl.Float64).alias("year_2025"),
        *[pl.col(c).cast(pl.Float64) for c in BASE_NUM if c != "log_pick"],
    )


def tracking_frame(ids: pl.DataFrame, feats: pl.DataFrame) -> pl.DataFrame:
    """Tracking features for `ids` plus one missing flag per drill (1 = no trace for that drill)."""
    t = ids.select("nfl_id").join(feats, on="nfl_id", how="left")
    cols = [c for c in feats.columns if c != "nfl_id"]
    by_drill = {SHORT[d]: [c for c in cols if c.startswith(SHORT[d] + "__")] for d in STUDY.drills}
    flags = [pl.all_horizontal([pl.col(c).is_null() for c in cs]).cast(pl.Float64).alias(f"miss__{d}")
             for d, cs in by_drill.items() if cs]
    return t.with_columns(flags).with_columns([pl.col(c).fill_nan(None) for c in cols])


def design(p: pl.DataFrame, feats: pl.DataFrame) -> pl.DataFrame:
    return baseline_frame(p).join(tracking_frame(p, feats), on="nfl_id", how="left").sort("nfl_id")


# ---------- transforms ----------

class FamilyComposite(BaseEstimator, TransformerMixin):
    """First principal component of each family's standardized features (median-imputed).
    `columns` are the tracking feature names, in the order of X's columns.
    Sign set so the component's loadings agree with DIRECTION (higher = faster/sharper)."""

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns

    def _families(self):
        return {f: [i for i, c in enumerate(self.columns) if family_of(c) == f] for f in FAMILY}

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.models_, self.signs_, self.loadings_, self.columns_ = {}, {}, {}, {}
        for fam, idx in self._families().items():
            m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                              PCA(n_components=1))
            m.fit(X[:, idx])
            w = m[-1].components_[0]
            d = np.array([DIRECTION[self.columns[i].split("__", 1)[1]] for i in idx])
            self.signs_[fam] = 1.0 if w @ d >= 0 else -1.0
            self.loadings_[fam] = self.signs_[fam] * w
            self.columns_[fam] = [self.columns[i] for i in idx]
            self.models_[fam] = m
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([self.signs_[f] * self.models_[f].transform(X[:, idx])[:, 0]
                                for f, idx in self._families().items()])


def make_composite(cols: list[str]) -> FamilyComposite:
    return FamilyComposite(list(cols))


def preprocessor(feature_set: str, cols: dict) -> ColumnTransformer:
    base = [("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), BASE_NUM),
            ("bin", StandardScaler(), BASE_BIN)]
    if feature_set == "B":
        return ColumnTransformer(base)
    if feature_set == "B+F":
        return ColumnTransformer(base + [
            ("trk", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), cols["trk"]),
            ("miss", StandardScaler(), cols["miss"])])
    if feature_set == "B+E":   # trace-encoder embeddings, reduced to 8 by PCA fit on the training fold
        emb = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(n_components=EMB_PCA), StandardScaler())
        return ColumnTransformer(base + [("emb", emb, cols["emb"])])
    if feature_set in ("B+C", "B+C_noflags"):
        extra = [("miss", StandardScaler(), cols["miss"])] if feature_set == "B+C" else []
        return ColumnTransformer(base + [("comp", make_pipeline(make_composite(cols["trk"]), StandardScaler()), cols["trk"])] + extra)
    raise ValueError(feature_set)


def elastic_net(feature_set: str, cols: dict, seed: int) -> GridSearchCV:
    pipe = Pipeline([("pre", preprocessor(feature_set, cols)),
                     ("en", TransformedTargetRegressor(ElasticNet(max_iter=50_000), transformer=StandardScaler()))])
    grid = {"en__regressor__alpha": ALPHAS, "en__regressor__l1_ratio": L1_RATIOS}
    return GridSearchCV(pipe, grid, cv=KFold(INNER_FOLDS, shuffle=True, random_state=seed),
                        scoring="neg_mean_squared_error", n_jobs=-1)


def lightgbm(feature_set: str, cols: dict, seed: int) -> GridSearchCV:
    from lightgbm import LGBMRegressor
    use = BASE_NUM + BASE_BIN + (cols["trk"] + cols["miss"] if feature_set == "B+F" else [])
    pre = ColumnTransformer([("keep", "passthrough", use)])   # LightGBM handles missing values itself
    m = LGBMRegressor(num_leaves=7, min_child_samples=8, learning_rate=0.05, n_jobs=1, random_state=seed,
                      deterministic=True, force_col_wise=True, verbose=-1)
    pipe = Pipeline([("pre", pre), ("lgb", m)])
    return GridSearchCV(pipe, {"lgb__n_estimators": LGB_TREES}, cv=KFold(INNER_FOLDS, shuffle=True, random_state=seed),
                        scoring="neg_mean_squared_error", n_jobs=-1)


MODELS = {("enet", "B"): elastic_net, ("enet", "B+F"): elastic_net, ("enet", "B+C"): elastic_net,
          ("enet", "B+C_noflags"): elastic_net, ("lgbm", "B"): lightgbm, ("lgbm", "B+F"): lightgbm}
ENCODER_MODELS = {("enet", "B+E"): elastic_net}


# ---------- metrics ----------

def oos_r2(y: np.ndarray, pred: np.ndarray, train_mean: np.ndarray) -> float:
    """Out-of-sample R^2 against predicting each fold's training mean."""
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - train_mean) ** 2))


def summarize(oof: pl.DataFrame) -> dict:
    """Per (outcome, model, set): mean/sd over repeats of pooled OOF R^2 and Spearman; paired gain vs same-learner B."""
    rows = (oof.group_by("outcome", "learner", "feature_set", "repeat")
               .agg(pl.map_groups(["y", "pred", "train_mean"], lambda s: oos_r2(*(x.to_numpy() for x in s)),
                                  returns_scalar=True, return_dtype=pl.Float64).alias("r2"),
                    pl.map_groups(["y", "pred"], lambda s: float(spearmanr(s[0], s[1]).statistic),
                                  returns_scalar=True, return_dtype=pl.Float64).alias("spearman")))
    base = rows.filter(pl.col("feature_set") == "B").select("outcome", "learner", "repeat",
                                                            pl.col("r2").alias("r2_B"), pl.col("spearman").alias("sp_B"))
    rows = rows.join(base, on=["outcome", "learner", "repeat"]).with_columns(
        (pl.col("r2") - pl.col("r2_B")).alias("d_r2"), (pl.col("spearman") - pl.col("sp_B")).alias("d_spearman"))
    out = {}
    for (o, l, f), g in sorted(rows.group_by("outcome", "learner", "feature_set"), key=lambda kv: kv[0]):
        r = lambda c: round(float(g[c].mean()), 4)
        sd = lambda c: round(float(g[c].std()), 4)
        out.setdefault(o, {}).setdefault(l, {})[f] = dict(
            r2_mean=r("r2"), r2_sd=sd("r2"), spearman_mean=r("spearman"), spearman_sd=sd("spearman"),
            **({} if f == "B" else dict(gain_r2_mean=r("d_r2"), gain_r2_sd=sd("d_r2"),
                                        gain_r2_min=round(float(g["d_r2"].min()), 4),
                                        gain_r2_max=round(float(g["d_r2"].max()), 4),
                                        repeats_gain_gt0=int((g["d_r2"] > 0).sum()),
                                        gain_spearman_mean=r("d_spearman"))),
            repeats=g.height)
    return out


# ---------- driver ----------

def fold_scores(plays: pl.DataFrame, fit_ids: list[int], keep: list[int]) -> dict:
    """Outcome scores with all parameters fit on `fit_ids`, for players in `keep`."""
    out = {}
    for o in STUDY.outcomes:
        s = outcomes.player_scores(plays, o, fit_ids=fit_ids, min_plays=STUDY.min_plays[o]).filter(pl.col("nfl_id").is_in(keep))
        out[o] = dict(zip(s["nfl_id"].to_list(), s["score"].to_list()))
    return out


def run(models=MODELS, n_repeats: int | None = None) -> tuple[pl.DataFrame, dict]:
    seed = io.config()["seed"]
    p = pl.read_parquet(STUDY.prospects).filter(pl.col("split") == "train")
    feats = pl.read_parquet(STUDY.features)
    train_ids = p["nfl_id"].to_list()
    plays = pl.read_parquet(STUDY.plays).filter(pl.col("nfl_id").is_in(train_ids))   # test players never read
    X = design(p, feats)
    cols = {"trk": [c for c in feats.columns if c != "nfl_id"], "miss": [c for c in X.columns if c.startswith("miss__")]}
    if EMB_PATH.exists():
        emb = pl.read_parquet(EMB_PATH)
        X = X.join(emb, on="nfl_id", how="left")
        cols["emb"] = [c for c in emb.columns if c != "nfl_id"]
    Xpd = X.to_pandas().set_index("nfl_id")

    recs, tuned = [], {}
    for rep, fold, tr, va in cv_folds(p, seed):
        if n_repeats is not None and rep >= n_repeats:
            break
        ys = fold_scores(plays, tr, train_ids)
        for o in STUDY.outcomes:
            tr_o = [i for i in tr if ys[o].get(i) is not None]
            va_o = [i for i in va if ys[o].get(i) is not None]
            ytr = np.array([ys[o][i] for i in tr_o])
            for (learner, fs), build in models.items():
                gs = build(fs, cols, seed).fit(Xpd.loc[tr_o], ytr)
                pred = gs.predict(Xpd.loc[va_o])
                tuned.setdefault((o, learner, fs), []).append(gs.best_params_)
                recs += [dict(outcome=o, learner=learner, feature_set=fs, repeat=rep, fold=fold, nfl_id=i,
                              y=float(ys[o][i]), pred=float(q), train_mean=float(ytr.mean()))
                         for i, q in zip(va_o, pred)]
        print(f"repeat {rep} fold {fold} done", flush=True)
    return pl.DataFrame(recs), tuned


def tuning_summary(tuned: dict) -> dict:
    out = {}
    for (o, l, f), ps in tuned.items():
        d = {}
        for k in ps[0]:
            vals = [float(p[k]) for p in ps]
            name = k.split("__")[-1]
            d[name] = {str(v): vals.count(v) for v in sorted(set(vals))}
        if l == "enet":
            d["at_grid_edge"] = sum(p["en__regressor__alpha"] in (ALPHAS[0], ALPHAS[-1]) for p in ps)
        if l == "lgbm":
            d["at_grid_edge"] = sum(p["lgb__n_estimators"] in (LGB_TREES[0], LGB_TREES[-1]) for p in ps)
        out.setdefault(o, {}).setdefault(l, {})[f] = d
    return out


def composite_loadings() -> dict:
    """Composite loadings fit on all 70 training prospects (for interpretation; uses no outcome)."""
    p = pl.read_parquet(STUDY.prospects).filter(pl.col("split") == "train")
    feats = pl.read_parquet(STUDY.features)
    X = design(p, feats)
    trk = [c for c in feats.columns if c != "nfl_id"]
    fc = make_composite(trk).fit(X.select(trk).to_numpy())
    out = {}
    for f, m in fc.models_.items():
        out[f] = dict(explained_variance=round(float(m[-1].explained_variance_ratio_[0]), 3),
                      loadings={c: round(float(w), 3) for c, w in zip(fc.columns_[f], fc.loadings_[f])})
    return out


def main(encoder_only: bool = False) -> None:
    """Default: all hand-built feature sets (and B+E if embeddings exist).
    --encoder: run only B+E and merge it into the existing OOF table and results."""
    t0 = time.time()
    out_json = STUDY.results / "models_val.json"
    models = dict(MODELS) if not encoder_only else {}
    if EMB_PATH.exists():
        models |= ENCODER_MODELS
    oof, tuned = run(models)
    tuning = tuning_summary(tuned)
    if encoder_only:
        prev = pl.read_parquet(OOF_PATH).filter(pl.col("feature_set") != "B+E")
        oof = pl.concat([prev, oof])
        old = json.loads(out_json.read_text())["tuning"]
        for o, d in tuning.items():
            for l, sets in d.items():
                old.setdefault(o, {}).setdefault(l, {}).update(sets)
        tuning = old
    oof.write_parquet(OOF_PATH)
    sets = sorted(set(oof["feature_set"].to_list()))
    n_tr = int(oof["nfl_id"].n_unique())
    res = dict(
        note=f"Repeated stratified 5-fold CV (10 repeats) inside the {n_tr} training prospects. Test set not used.",
        outcomes=({"first_step_accel": "primary", "player_get_off": "secondary (lower = quicker; R^2 and |Spearman| comparable)"}
                  if STUDY.name == "dl" else {o: "co-primary (Holm across outcomes)" for o in STUDY.outcomes}),
        primary_comparison=("enet B+C vs enet B, outcome first_step_accel" if STUDY.name == "dl"
                            else "enet B+C vs enet B, each outcome"),
        n_train=int(oof.filter(pl.col("outcome") == STUDY.outcomes[0])["nfl_id"].n_unique()),
        **({"n_train_secondary": int(oof.filter(pl.col("outcome") == "player_get_off")["nfl_id"].n_unique())}
           if STUDY.name == "dl" else {}),
        metrics=summarize(oof),
        tuning=tuning,
        composites=composite_loadings(),
        not_yet_run={} if "B+E" in sets else {"enet B+E": "trace encoder (src/encoder.py) not yet run"},
        runtime_s=round(time.time() - t0, 1),
    )
    out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res["metrics"], indent=2))


if __name__ == "__main__":
    import sys
    main(encoder_only="--encoder" in sys.argv)
