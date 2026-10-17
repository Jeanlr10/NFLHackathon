"""Phase 5: conformal prediction intervals, abstention, and the bust label (PREREG "Uncertainty", "Bust label").

Own implementation of CV+ [barber2021] and split conformal [angelopoulos2021]; tests check CV+ against MAPIE.

Validation (train only): inside each outer CV fold of src.models, the intervals are built from the outer
training players only and evaluated on the outer validation players. Outcome scores are rebuilt per outer fold.

Run: uv run python -m src.conformal   (writes results/conformal_val.json; per-player rows to data/interim/)
"""
import json
import time

import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from src import io
from src.models import EMB_PATH, design, elastic_net, fold_scores, lightgbm
from src.study import STUDY
from src.split import cv_folds

LEVELS = (0.8, 0.9)
K_CVPLUS = 5
CAL_SHARE = 1 / 3          # split conformal: share of training players used for calibration
KEEP = 0.70                # abstention keeps the 70% of prospects with the narrowest intervals
BUST_Q = 1 / 3             # bust = bottom third of the training score distribution
ABSTAIN_LEVEL = 0.8        # interval level whose width drives abstention
MODELS = {("enet", "B"): elastic_net, ("enet", "B+C"): elastic_net, ("lgbm", "B+F"): lightgbm}
ROWS_PATH = STUDY.interim / "conformal_val.parquet"


# ---------- interval math (pure functions) ----------

def _kth(v: np.ndarray, k: int) -> float:
    """k-th smallest (1-based) of v; -inf if k < 1, +inf if k > len(v)."""
    if k < 1:
        return -np.inf
    if k > len(v):
        return np.inf
    return float(np.partition(v, k - 1)[k - 1])


def cv_plus_interval(mu_loo: np.ndarray, resid: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """CV+ (Barber et al. 2021, Sec. 3). mu_loo[j, i] = prediction for new point j from the model fit without
    training point i's fold; resid[i] = |y_i - that model's prediction for i|. Returns (lower, upper)."""
    n = len(resid)
    a = 1 - level
    k_lo, k_hi = int(np.floor(a * (n + 1))), int(np.ceil((1 - a) * (n + 1)))
    lo = np.array([_kth(row - resid, k_lo) for row in mu_loo])
    hi = np.array([_kth(row + resid, k_hi) for row in mu_loo])
    return lo, hi


def split_interval(pred: np.ndarray, cal_resid: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Split conformal with absolute residuals: pred +/- the ceil((n+1) * level)-th smallest residual."""
    q = _kth(np.abs(cal_resid), int(np.ceil((len(cal_resid) + 1) * level)))
    return pred - q, pred + q


def p_below(mu_loo: np.ndarray, signed_resid: np.ndarray, cutoff: float) -> np.ndarray:
    """P(score < cutoff) from the CV+ predictive set {mu_loo[j, i] + e_i}."""
    return np.mean(mu_loo + signed_resid[None, :] < cutoff, axis=1)


# ---------- one outer fold ----------

def fold_intervals(est, Xtr, ytr, Xva, seed: int) -> dict:
    """est: an unfitted pipeline with fixed hyperparameters. Returns point predictions and intervals for Xva."""
    n = len(ytr)
    full = clone(est).fit(Xtr, ytr)
    pred = full.predict(Xva)
    # CV+
    mu_loo = np.empty((len(Xva), n))
    signed = np.empty(n)
    for a, b in KFold(K_CVPLUS, shuffle=True, random_state=seed).split(Xtr):
        m = clone(est).fit(Xtr.iloc[a], ytr[a])
        signed[b] = ytr[b] - m.predict(Xtr.iloc[b])
        mu_loo[:, b] = m.predict(Xva)[:, None]
    out = dict(pred=pred, mu_loo=mu_loo, signed=signed)
    for lv in LEVELS:
        out[f"cvp_lo_{lv}"], out[f"cvp_hi_{lv}"] = cv_plus_interval(mu_loo, np.abs(signed), lv)
    # split conformal
    perm = np.random.default_rng(seed).permutation(n)
    n_cal = int(round(n * CAL_SHARE))
    cal, prop = perm[:n_cal], perm[n_cal:]
    m = clone(est).fit(Xtr.iloc[prop], ytr[prop])
    sp_pred = m.predict(Xva)
    cal_resid = ytr[cal] - m.predict(Xtr.iloc[cal])
    for lv in LEVELS:
        out[f"spl_lo_{lv}"], out[f"spl_hi_{lv}"] = split_interval(sp_pred, cal_resid, lv)
    out["n_cal"] = n_cal
    return out


def run(models=MODELS, n_repeats: int | None = None) -> pl.DataFrame:
    seed = io.config()["seed"]
    p = pl.read_parquet(STUDY.prospects).filter(pl.col("split") == "train")
    train_ids = p["nfl_id"].to_list()
    feats = pl.read_parquet(STUDY.features)
    plays = pl.read_parquet(STUDY.plays).filter(pl.col("nfl_id").is_in(train_ids))   # test players never read
    X = design(p, feats)
    cols = {"trk": [c for c in feats.columns if c != "nfl_id"], "miss": [c for c in X.columns if c.startswith("miss__")]}
    if EMB_PATH.exists():
        emb = pl.read_parquet(EMB_PATH)
        X = X.join(emb, on="nfl_id", how="left")
        cols["emb"] = [c for c in emb.columns if c != "nfl_id"]
    Xpd = X.to_pandas().set_index("nfl_id")

    recs = []
    for rep, fold, tr, va in cv_folds(p, seed):
        if n_repeats is not None and rep >= n_repeats:
            break
        ys = fold_scores(plays, tr, train_ids)
        for o in STUDY.outcomes:
            tr_o = [i for i in tr if ys[o].get(i) is not None]
            va_o = [i for i in va if ys[o].get(i) is not None]
            ytr = np.array([ys[o][i] for i in tr_o])
            cutoff = float(np.quantile(ytr, BUST_Q))
            for (learner, fs), build in models.items():
                gs = build(fs, cols, seed).fit(Xpd.loc[tr_o], ytr)      # tuning on the outer training fold
                est = clone(gs.best_estimator_)                          # hyperparameters then held fixed
                r = fold_intervals(est, Xpd.loc[tr_o], ytr, Xpd.loc[va_o], seed + 1000 * rep + fold)
                pb = p_below(r["mu_loo"], r["signed"], cutoff)
                for j, i in enumerate(va_o):
                    rec = dict(outcome=o, learner=learner, feature_set=fs, repeat=rep, fold=fold, nfl_id=i,
                               y=float(ys[o][i]), pred=float(r["pred"][j]), cutoff=cutoff,
                               p_bust=float(pb[j]), n_train=len(tr_o), n_cal=r["n_cal"])
                    for lv in LEVELS:
                        for meth in ("cvp", "spl"):
                            rec[f"{meth}_lo_{lv}"] = float(r[f"{meth}_lo_{lv}"][j])
                            rec[f"{meth}_hi_{lv}"] = float(r[f"{meth}_hi_{lv}"][j])
                    recs.append(rec)
        print(f"repeat {rep} fold {fold} done", flush=True)
    return pl.DataFrame(recs)


# ---------- summaries ----------

# ---------- exploratory variant: normalized split conformal (DECISIONS 2026-10-17, post hoc) ----------

NORM_PATH = STUDY.interim / "conformal_normalized_val.parquet"
DIFF_COVS = ["log_n_plays", "year_2024", "year_2025", "undrafted", "log_pick", "n_missing_drills"]


def difficulty_frame(p: pl.DataFrame, X: pl.DataFrame, outcome: str):
    """Covariates for the difficulty model (no tracking features, no outcome values)."""
    n_col = f"n_{outcome}"
    miss = [c for c in X.columns if c.startswith("miss__")]
    z = (X.select("nfl_id", "year_2024", "year_2025", "undrafted", "log_pick",
                  pl.sum_horizontal(miss).alias("n_missing_drills"))
          .join(p.select("nfl_id", pl.col(n_col).cast(pl.Float64).log().alias("log_n_plays")), on="nfl_id"))
    return z.to_pandas().set_index("nfl_id")[DIFF_COVS]


def fit_difficulty(Z, abs_resid: np.ndarray, y_sd: float):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Z, np.log(abs_resid + 0.01 * y_sd))


def normalized_split(est, Xtr, ytr, Ztr, Xva, Zva, seed: int) -> dict:
    n = len(ytr)
    perm = np.random.default_rng(seed).permutation(n)
    n_cal = int(round(n * CAL_SHARE))
    cal, prop = perm[:n_cal], perm[n_cal:]
    Xp, yp, Zp = Xtr.iloc[prop], ytr[prop], Ztr.iloc[prop]
    oof = np.empty(len(prop))
    for a, b in KFold(K_CVPLUS, shuffle=True, random_state=seed).split(Xp):
        oof[b] = yp[b] - clone(est).fit(Xp.iloc[a], yp[a]).predict(Xp.iloc[b])
    diff = fit_difficulty(Zp, np.abs(oof), float(np.std(yp)))
    m = clone(est).fit(Xp, yp)
    sig_cal = np.exp(diff.predict(Ztr.iloc[cal]))
    scores = np.abs(ytr[cal] - m.predict(Xtr.iloc[cal])) / sig_cal
    pred, sig = m.predict(Xva), np.exp(diff.predict(Zva))
    out = dict(pred=pred, sigma=sig, n_cal=n_cal)
    for lv in LEVELS:
        q = _kth(scores, int(np.ceil((n_cal + 1) * lv)))
        out[f"nsp_lo_{lv}"], out[f"nsp_hi_{lv}"] = pred - q * sig, pred + q * sig
    return out


def run_normalized(models=MODELS, n_repeats: int | None = None) -> pl.DataFrame:
    seed = io.config()["seed"]
    p = pl.read_parquet(STUDY.prospects).filter(pl.col("split") == "train")
    train_ids = p["nfl_id"].to_list()
    feats = pl.read_parquet(STUDY.features)
    plays = pl.read_parquet(STUDY.plays).filter(pl.col("nfl_id").is_in(train_ids))
    X = design(p, feats)
    cols = {"trk": [c for c in feats.columns if c != "nfl_id"], "miss": [c for c in X.columns if c.startswith("miss__")]}
    Z = {o: difficulty_frame(p, X, o) for o in STUDY.outcomes}
    Xpd = X.to_pandas().set_index("nfl_id")
    recs = []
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
                r = normalized_split(clone(gs.best_estimator_), Xpd.loc[tr_o], ytr, Z[o].loc[tr_o],
                                     Xpd.loc[va_o], Z[o].loc[va_o], seed + 1000 * rep + fold)
                for j, i in enumerate(va_o):
                    rec = dict(outcome=o, learner=learner, feature_set=fs, repeat=rep, fold=fold, nfl_id=i,
                               y=float(ys[o][i]), pred=float(r["pred"][j]), sigma=float(r["sigma"][j]), n_cal=r["n_cal"])
                    for lv in LEVELS:
                        rec[f"nsp_lo_{lv}"], rec[f"nsp_hi_{lv}"] = float(r[f"nsp_lo_{lv}"][j]), float(r[f"nsp_hi_{lv}"][j])
                    recs.append(rec)
        print(f"repeat {rep} fold {fold} done", flush=True)
    return pl.DataFrame(recs)


def summarize_normalized(rows: pl.DataFrame) -> dict:
    out = {}
    for (o, l, f), g in sorted(rows.group_by("outcome", "learner", "feature_set"), key=lambda kv: kv[0]):
        y, pred = g["y"].to_numpy(), g["pred"].to_numpy()
        res = {}
        for lv in LEVELS:
            cov = lambda r: float(np.mean((r["y"].to_numpy() >= r[f"nsp_lo_{lv}"].to_numpy())
                                          & (r["y"].to_numpy() <= r[f"nsp_hi_{lv}"].to_numpy())))
            cm, cs = _per_repeat(g, cov)
            w = (g[f"nsp_hi_{lv}"] - g[f"nsp_lo_{lv}"]).to_numpy()
            res[f"nsp_{lv}"] = dict(coverage_mean=cm, coverage_sd=cs, target=lv,
                                    width_mean=round(float(np.mean(w[np.isfinite(w)])), 4),
                                    width_sd_across_players=round(float(np.std(w[np.isfinite(w)])), 4),
                                    infinite=int((~np.isfinite(w)).sum()))
        w = (g[f"nsp_hi_{ABSTAIN_LEVEL}"] - g[f"nsp_lo_{ABSTAIN_LEVEL}"]).to_numpy()
        thr = float(np.quantile(w, KEEP))
        keep = w <= thr
        err = np.abs(y - pred)
        inside = (y >= g[f"nsp_lo_{ABSTAIN_LEVEL}"].to_numpy()) & (y <= g[f"nsp_hi_{ABSTAIN_LEVEL}"].to_numpy())
        sp = lambda r: float(pl.DataFrame(dict(w=(r[f"nsp_hi_{ABSTAIN_LEVEL}"] - r[f"nsp_lo_{ABSTAIN_LEVEL}"]).to_numpy(),
                                               e=np.abs(r["y"].to_numpy() - r["pred"].to_numpy())))
                             .select(pl.corr("w", "e", method="spearman")).item())
        gap = lambda r: (lambda w_, e_: float(e_[w_ > np.quantile(w_, KEEP)].mean() - e_[w_ <= np.quantile(w_, KEEP)].mean()))(
            (r[f"nsp_hi_{ABSTAIN_LEVEL}"] - r[f"nsp_lo_{ABSTAIN_LEVEL}"]).to_numpy(), np.abs(r["y"].to_numpy() - r["pred"].to_numpy()))
        res["abstention"] = dict(
            interval=f"nsp_{ABSTAIN_LEVEL}", width_threshold=round(thr, 4), kept_share=round(float(keep.mean()), 3),
            mae_kept=round(float(err[keep].mean()), 4), mae_abstained=round(float(err[~keep].mean()), 4),
            coverage_kept=round(float(inside[keep].mean()), 3), coverage_abstained=round(float(inside[~keep].mean()), 3),
            spearman_width_vs_error=round(float(pl.DataFrame(dict(w=w, e=err)).select(pl.corr("w", "e", method="spearman")).item()), 3),
            spearman_per_repeat=_per_repeat(g, sp), mae_gap_abstained_minus_kept_per_repeat=_per_repeat(g, gap))
        out.setdefault(o, {}).setdefault(l, {})[f] = res
    return out


def _per_repeat(g: pl.DataFrame, fn) -> tuple[float, float]:
    vals = [fn(r) for _, r in g.group_by("repeat")]
    return round(float(np.mean(vals)), 4), round(float(np.std(vals, ddof=1)), 4)


def summarize(rows: pl.DataFrame) -> dict:
    out = {}
    for (o, l, f), g in sorted(rows.group_by("outcome", "learner", "feature_set"), key=lambda kv: kv[0]):
        y = g["y"].to_numpy()
        res = {}
        for meth in ("cvp", "spl"):
            for lv in LEVELS:
                lo, hi = g[f"{meth}_lo_{lv}"].to_numpy(), g[f"{meth}_hi_{lv}"].to_numpy()
                cov = lambda r: float(np.mean((r["y"].to_numpy() >= r[f"{meth}_lo_{lv}"].to_numpy())
                                              & (r["y"].to_numpy() <= r[f"{meth}_hi_{lv}"].to_numpy())))
                cm, cs = _per_repeat(g, cov)
                w = hi - lo
                res[f"{meth}_{lv}"] = dict(coverage_mean=cm, coverage_sd=cs, target=lv,
                                           width_mean=round(float(np.mean(w[np.isfinite(w)])), 4),
                                           width_sd_across_players=round(float(np.std(w[np.isfinite(w)])), 4),
                                           infinite=int((~np.isfinite(w)).sum()))
        # abstention on CV+ width at ABSTAIN_LEVEL; threshold = KEEP quantile of the pooled CV widths
        w = (g[f"cvp_hi_{ABSTAIN_LEVEL}"] - g[f"cvp_lo_{ABSTAIN_LEVEL}"]).to_numpy()
        thr = float(np.quantile(w, KEEP))
        keep = w <= thr
        err = np.abs(y - g["pred"].to_numpy())
        cov80 = (y >= g[f"cvp_lo_{ABSTAIN_LEVEL}"].to_numpy()) & (y <= g[f"cvp_hi_{ABSTAIN_LEVEL}"].to_numpy())
        res["abstention"] = dict(
            interval=f"cvp_{ABSTAIN_LEVEL}", width_threshold=round(thr, 4), kept_share=round(float(keep.mean()), 3),
            mae_kept=round(float(err[keep].mean()), 4), mae_abstained=round(float(err[~keep].mean()), 4),
            coverage_kept=round(float(cov80[keep].mean()), 3), coverage_abstained=round(float(cov80[~keep].mean()), 3),
            spearman_width_vs_error=round(float(pl.DataFrame(dict(w=w, e=err)).select(pl.corr("w", "e", method="spearman")).item()), 3))
        # bust label
        lab = lambda r: (r["y"] < r["cutoff"]).to_numpy()
        auc = lambda r: float(roc_auc_score(lab(r), r["p_bust"].to_numpy())) if 0 < lab(r).mean() < 1 else np.nan
        brier = lambda r: float(np.mean((r["p_bust"].to_numpy() - lab(r)) ** 2))
        ref = lambda r: float(np.mean((BUST_Q - lab(r)) ** 2))
        res["bust"] = dict(auc=_per_repeat(g, auc), brier=_per_repeat(g, brier),
                           brier_constant_one_third=_per_repeat(g, ref),
                           bust_share=round(float(np.mean(y < g["cutoff"].to_numpy())), 3),
                           note="(mean, sd) across repeats; p_bust from the CV+ predictive set")
        out.setdefault(o, {}).setdefault(l, {})[f] = res
    return out


def main(summarize_only: bool = False) -> None:
    """--summarize: rebuild results/conformal_val.json from the saved rows without refitting."""
    t0 = time.time()
    if summarize_only:
        rows = pl.read_parquet(ROWS_PATH)
    else:
        rows = run()
        rows.write_parquet(ROWS_PATH)
    res = dict(
        note=f"Validation inside the {rows['nfl_id'].n_unique()} training prospects (outer CV of src.models). Test set not used.",
        levels=list(LEVELS), cvplus_folds=K_CVPLUS, split_calibration_share=round(CAL_SHARE, 3),
        abstention=dict(keep=KEEP, level=ABSTAIN_LEVEL, method="CV+ width"), bust_quantile=round(BUST_Q, 3),
        n_cal_split=sorted(set(rows["n_cal"].to_list())),
        results=summarize(rows),
        runtime_s=round(time.time() - t0, 1),
    )
    (STUDY.results / "conformal_val.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["results"], indent=2))


def main_normalized() -> None:
    t0 = time.time()
    rows = run_normalized()
    rows.write_parquet(NORM_PATH)
    res = dict(
        note=("EXPLORATORY, post hoc (DECISIONS 2026-10-17). Normalized split conformal; difficulty model on "
              "non-tracking covariates. Validation inside the 70 training prospects. Test set not used."),
        covariates=DIFF_COVS, levels=list(LEVELS), keep=KEEP, abstention_level=ABSTAIN_LEVEL,
        success_criterion=("primary outcome, enet B+C: mae_abstained > mae_kept and "
                           "spearman_width_vs_error > 0"),
        results=summarize_normalized(rows),
        runtime_s=round(time.time() - t0, 1),
    )
    if STUDY.name == "dl":
        g = res["results"]["first_step_accel"]["enet"]["B+C"]["abstention"]
        res["success"] = bool(g["mae_abstained"] > g["mae_kept"] and g["spearman_width_vs_error"] > 0)
    else:
        res["note"] = ("Pre-registered secondary abstention rule (PREREG_DB Section 8). Validation inside the "
                       f"{rows['nfl_id'].n_unique()} training prospects. Test set not used.")
        res.pop("success_criterion")
    (STUDY.results / "conformal_normalized_val.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    import sys
    if "--normalized" in sys.argv:
        main_normalized()
    else:
        main(summarize_only="--summarize" in sys.argv)
