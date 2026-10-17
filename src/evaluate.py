"""Phase 6: the one final run on the sealed test prospects (PREREG "Metrics and tests").

Run once. Nothing here is tuned after the test set is seen; every threshold comes from the training CV files
(results/models_val.json, results/conformal_val.json, results/conformal_normalized_val.json).

  1. Fit each model on the 70 training prospects (hyperparameters by the Phase 4 grid search on train),
     predict the 18 test prospects. Outcome scores for test prospects use parameters fit on train only
     (src.prepare).
  2. Primary: test ΔR² (B+C − B, elastic net, first_step_accel), 95% bootstrap CI over test prospects (10,000).
  3. Family tests (train CV): permutation of each family composite (1,000), Holm across the 3 families.
  4. Conformal on test: CV+ and split intervals (80%, 90%), abstention with the train-CV threshold,
     the exploratory normalized variant, and the bust label.

Run: uv run python -m src.evaluate   (writes results/final.json; per-player rows to data/interim/)
"""
import json
import time

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src import conformal, io
from src.features import family_of
from src.models import EMB_PATH, ENCODER_MODELS, MODELS, design, fold_scores, oos_r2
from src.study import STUDY
from src.split import cv_folds, id_hash

N_BOOT = 10_000
N_PERM = 1_000
ROWS_PATH = STUDY.interim / "final_test_rows.parquet"
TEST_HASH = STUDY.test_hash


def load():
    p = pl.read_parquet(STUDY.prospects)
    feats = pl.read_parquet(STUDY.features)
    X = design(p, feats)
    cols = {"trk": [c for c in feats.columns if c != "nfl_id"], "miss": [c for c in X.columns if c.startswith("miss__")]}
    if EMB_PATH.exists():
        emb = pl.read_parquet(EMB_PATH)
        X = X.join(emb, on="nfl_id", how="left")
        cols["emb"] = [c for c in emb.columns if c != "nfl_id"]
    return p, X, cols


# ---------- bootstrap ----------

def boot_r2(y, preds: dict, train_mean: float, seed: int, n: int = N_BOOT) -> dict:
    """Percentile bootstrap over test prospects for R² of each model and ΔR² vs 'B'."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    out = {}
    def r2(yb, pb):
        return 1 - np.sum((yb - pb) ** 2, axis=1) / np.sum((yb - train_mean) ** 2, axis=1)
    yb = y[idx]
    base = r2(yb, preds["B"][idx])
    for k, pr in preds.items():
        rk = r2(yb, pr[idx])
        out[k] = dict(r2=round(oos_r2(y, pr, np.full(len(y), train_mean)), 4),
                      r2_ci=[round(float(v), 4) for v in np.percentile(rk, [2.5, 97.5])])
        if k != "B":
            d = rk - base
            out[k] |= dict(gain_r2=round(out[k]["r2"] - oos_r2(y, preds["B"], np.full(len(y), train_mean)), 4),
                           gain_ci=[round(float(v), 4) for v in np.percentile(d, [2.5, 97.5])],
                           p_one_sided=round(float((1 + np.sum(d <= 0)) / (1 + n)), 5),
                           boot_share_gain_gt0=round(float(np.mean(d > 0)), 4))
    return out


def spearman(a, b) -> float:
    return float(pl.DataFrame(dict(a=a, b=b)).select(pl.corr("a", "b", method="spearman")).item())


# ---------- permutation tests (train CV) ----------

def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get)
    m, adj, run_max = len(keys), {}, 0.0
    for r, k in enumerate(keys):
        run_max = max(run_max, min(1.0, (m - r) * pvals[k]))
        adj[k] = run_max
    return adj


def _cv_r2(est, Xpd, folds, ys, perm_cols=None, perm=None) -> float:
    """Mean over repeats of pooled out-of-sample R² with fixed hyperparameters. Optionally permute `perm_cols`
    jointly across the training prospects (equivalent to permuting that family's composite)."""
    X = Xpd.copy()
    if perm_cols is not None:
        X.loc[:, perm_cols] = X[perm_cols].to_numpy()[perm]
    by_rep = {}
    for (rep, _, tr, va), y in zip(folds, ys):
        tr_o = [i for i in tr if y.get(i) is not None]
        va_o = [i for i in va if y.get(i) is not None]
        ytr = np.array([y[i] for i in tr_o])
        m = clone(est).fit(X.loc[tr_o], ytr)
        yv = np.array([y[i] for i in va_o])
        s = by_rep.setdefault(rep, [0.0, 0.0])
        s[0] += np.sum((yv - m.predict(X.loc[va_o])) ** 2)
        s[1] += np.sum((yv - ytr.mean()) ** 2)
    return float(np.mean([1 - a / b for a, b in by_rep.values()]))


def family_permutation(p, X, cols, plays, seed: int, outcome: str) -> dict:
    train = p.filter(pl.col("split") == "train")
    ids = train["nfl_id"].to_list()
    Xpd = X.filter(pl.col("nfl_id").is_in(ids)).to_pandas().set_index("nfl_id").loc[ids]
    ytr = np.array(train[outcome].to_list())
    gs = MODELS[("enet", "B+C")]("B+C", cols, seed).fit(Xpd, ytr)          # hyperparameters fixed from full train
    est = clone(gs.best_estimator_)
    folds = list(cv_folds(train, seed))
    ys = [fold_scores(plays, tr, ids)[outcome] for _, _, tr, _ in folds]
    obs = _cv_r2(est, Xpd, folds, ys)
    rng = np.random.default_rng(seed)
    out, pvals = {}, {}
    for fam in ("start", "cod", "efficiency"):
        fcols = [c for c in cols["trk"] if family_of(c) == fam]
        perms = [rng.permutation(len(ids)) for _ in range(N_PERM)]
        null = Parallel(n_jobs=-1)(delayed(_cv_r2)(est, Xpd, folds, ys, fcols, pm) for pm in perms)
        null = np.array(null)
        pvals[fam] = float((1 + np.sum(null >= obs)) / (1 + N_PERM))
        out[fam] = dict(cv_r2_observed=round(obs, 4), null_mean=round(float(null.mean()), 4), p_raw=pvals[fam],
                        null_p95=round(float(np.percentile(null, 95)), 4),
                        gain_vs_null_mean=round(obs - float(null.mean()), 4), p=round(pvals[fam], 4))
    if STUDY.name == "dl":                       # Study 1: Holm across the 3 families (Study 2: across all 9, in main)
        for fam, a in holm(pvals).items():
            out[fam]["p_holm"] = round(a, 4)
    return dict(families=out, hyperparameters={k: float(v) for k, v in gs.best_params_.items()},
                cv_folds=len(folds), permutations=N_PERM,
                note="Train CV only. Each family's raw features permuted jointly across training prospects.")


# ---------- conformal on test ----------

def conformal_test(est, Xtr, ytr, Xte, yte, Zte_tr, Zte, cutoff, thr_cvp, thr_nsp, seed) -> tuple[dict, dict]:
    r = conformal.fold_intervals(est, Xtr, ytr, Xte, seed)
    ns = conformal.normalized_split(est, Xtr, ytr, Zte_tr, Xte, Zte, seed)
    res = {}
    for meth, src in (("cvp", r), ("spl", r), ("nsp", ns)):
        for lv in conformal.LEVELS:
            lo, hi = src[f"{meth}_lo_{lv}"], src[f"{meth}_hi_{lv}"]
            res[f"{meth}_{lv}"] = dict(coverage=round(float(np.mean((yte >= lo) & (yte <= hi))), 4),
                                       width_mean=round(float(np.mean(hi - lo)), 4), target=lv)
    err = np.abs(yte - r["pred"])
    w_c, w_n, e_n = r["cvp_hi_0.8"] - r["cvp_lo_0.8"], ns["nsp_hi_0.8"] - ns["nsp_lo_0.8"], np.abs(yte - ns["pred"])
    rules = [("cvp", w_c, thr_cvp, err), ("nsp_exploratory", w_n, thr_nsp, e_n)]
    if STUDY.name == "db":   # PREREG_DB Section 8: primary rule keeps the 70% of test prospects with the narrowest widths
        rules = [("cvp_test_width_primary", w_c, float(np.quantile(w_c, conformal.KEEP)), err),
                 ("cvp_train_cv_threshold", w_c, thr_cvp, err),
                 ("nsp_test_width", w_n, float(np.quantile(w_n, conformal.KEEP)), e_n),
                 ("nsp_train_cv_threshold", w_n, thr_nsp, e_n)]
    for name, w, thr, e in rules:
        keep = w <= thr
        res[f"abstention_{name}"] = dict(
            threshold=round(thr, 4), kept=int(keep.sum()), abstained=int((~keep).sum()),
            mae_kept=round(float(e[keep].mean()), 4) if keep.any() else None,
            mae_abstained=round(float(e[~keep].mean()), 4) if (~keep).any() else None)
    lab = yte < cutoff
    pb = conformal.p_below(r["mu_loo"], r["signed"], cutoff)
    res["bust"] = dict(n_bust=int(lab.sum()), n=len(lab),
                       auc=round(float(roc_auc_score(lab, pb)), 4) if 0 < lab.sum() < len(lab) else None,
                       brier=round(float(np.mean((pb - lab) ** 2)), 4),
                       brier_constant_one_third=round(float(np.mean((1 / 3 - lab) ** 2)), 4))
    # abstention curve: MAE of kept prospects as the widest are dropped one by one (CV+ 80%)
    order = np.argsort(r["cvp_hi_0.8"] - r["cvp_lo_0.8"])
    res["abstention_curve_cvp"] = [dict(abstained=k, mae_kept=round(float(err[order[:len(err) - k]].mean()), 4))
                                   for k in range(len(err) - 2)]
    per = dict(pred=r["pred"], cvp_lo_80=r["cvp_lo_0.8"], cvp_hi_80=r["cvp_hi_0.8"], p_bust=pb,
               nsp_lo_80=ns["nsp_lo_0.8"], nsp_hi_80=ns["nsp_hi_0.8"])
    return res, per


def db_primary(out: dict, cv: dict) -> dict:
    """PREREG_DB Section 8/10: per outcome, one-sided bootstrap p, Holm across outcomes, CV direction check."""
    res = {o: dict(gain_r2=out[o]["models"]["enet"]["B+C"]["gain_r2"], gain_ci95=out[o]["models"]["enet"]["B+C"]["gain_ci"],
                   p_one_sided=out[o]["models"]["enet"]["B+C"]["p_one_sided"],
                   r2_B=out[o]["models"]["enet"]["B"]["r2"], r2_BC=out[o]["models"]["enet"]["B+C"]["r2"],
                   cv_gain_r2_mean=cv[o]["enet"]["B+C"]["gain_r2_mean"]) for o in STUDY.primary}
    for o, a in holm({o: r["p_one_sided"] for o, r in res.items()}).items():
        r = res[o]
        r["p_holm"] = round(a, 5)
        r["verdict"] = "positive" if (a < 0.05 and r["cv_gain_r2_mean"] > 0) else "null"
    return dict(comparison="enet B+C vs enet B, each outcome; Holm across the 3 outcomes", outcomes=res,
                replicates_study1_null=all(r["verdict"] == "null" for r in res.values()))


# ---------- driver ----------

def main() -> None:
    t0 = time.time()
    seed = io.config()["seed"]
    p, X, cols = load()
    train, test = p.filter(pl.col("split") == "train"), p.filter(pl.col("split") == "test")
    tr_ids, te_ids = train["nfl_id"].to_list(), test["nfl_id"].to_list()
    assert id_hash(te_ids) == TEST_HASH, "test set changed"
    Xpd = X.to_pandas().set_index("nfl_id")
    cv_conf = json.loads((STUDY.results / "conformal_val.json").read_text())["results"]
    cv_norm = json.loads((STUDY.results / "conformal_normalized_val.json").read_text())["results"]
    models = dict(MODELS) | (ENCODER_MODELS if EMB_PATH.exists() else {})

    out, rows = {}, []
    for o in STUDY.outcomes:
        ytr = np.array(train[o].to_list())
        yte = np.array(test[o].to_list())
        preds, tuned, conf = {}, {}, {}
        Z = conformal.difficulty_frame(p, X, o)
        cutoff = float(np.quantile(ytr, conformal.BUST_Q))
        for (learner, fs), build in models.items():
            gs = build(fs, cols, seed).fit(Xpd.loc[tr_ids], ytr)
            key = f"{learner} {fs}"
            preds[key] = gs.predict(Xpd.loc[te_ids])
            tuned[key] = {k.split("__")[-1]: float(v) for k, v in gs.best_params_.items()}
            if (learner, fs) in conformal.MODELS:
                thr_c = cv_conf[o][learner][fs]["abstention"]["width_threshold"]
                thr_n = cv_norm[o][learner][fs]["abstention"]["width_threshold"]
                conf[key], per = conformal_test(clone(gs.best_estimator_), Xpd.loc[tr_ids], ytr, Xpd.loc[te_ids], yte,
                                                Z.loc[tr_ids], Z.loc[te_ids], cutoff, thr_c, thr_n, seed)
                rows += [dict(outcome=o, model=key, nfl_id=i, y=float(yte[j]), **{k: float(v[j]) for k, v in per.items()})
                         for j, i in enumerate(te_ids)]
        res = {}
        for learner in ("enet", "lgbm"):
            sub = {k.split(" ", 1)[1]: v for k, v in preds.items() if k.startswith(learner)}
            b = boot_r2(yte, sub, float(ytr.mean()), seed)
            for k in b:
                b[k]["spearman"] = round(spearman(yte, sub[k]), 4)
            res[learner] = b
        out[o] = dict(n_test=len(yte), train_mean=round(float(ytr.mean()), 4), bust_cutoff=round(cutoff, 4),
                      models=res, tuning=tuned, conformal=conf)
        print(f"{o} done", flush=True)

    plays = pl.read_parquet(STUDY.plays).filter(pl.col("nfl_id").is_in(tr_ids))
    if STUDY.name == "dl":
        perm = family_permutation(p, X, cols, plays, seed, STUDY.primary[0])
        pm = out[STUDY.primary[0]]["models"]["enet"]["B+C"]
        primary = dict(comparison="enet B+C vs enet B, first_step_accel", gain_r2=pm["gain_r2"], gain_ci95=pm["gain_ci"],
                       r2_B=out[STUDY.primary[0]]["models"]["enet"]["B"]["r2"], r2_BC=pm["r2"],
                       verdict=("positive" if pm["gain_ci"][0] > 0 else "null (CI includes 0)" if pm["gain_ci"][1] >= 0
                                else "negative (CI below 0)"))
    else:
        perm = {o: family_permutation(p, X, cols, plays, seed, o) for o in STUDY.primary}
        adj = holm({(o, f): v["p_raw"] for o, d in perm.items() for f, v in d["families"].items()})
        for (o, f), a in adj.items():
            perm[o]["families"][f]["p_holm_9"] = round(a, 4)
        primary = db_primary(out, json.loads((STUDY.results / "models_val.json").read_text())["metrics"])
    final = dict(
        note=(f"Phase 6 ({STUDY.name.upper()}), run once on the {len(te_ids)} sealed test prospects. "
              "Thresholds and hyperparameters from train only" + ("" if STUDY.name == "dl" else
              ", except the primary abstention threshold, which uses only test interval widths (PREREG_DB 8)") + "."),
        test_hash=id_hash(te_ids), n_train=len(tr_ids), n_test=len(te_ids),
        primary=primary, outcomes=out, family_permutation=perm, bootstrap_draws=N_BOOT,
        runtime_s=round(time.time() - t0, 1))
    pl.DataFrame(rows).write_parquet(ROWS_PATH)
    (STUDY.results / "final.json").write_text(json.dumps(final, indent=2))
    print(json.dumps(final["primary"], indent=2))


if __name__ == "__main__":
    main()
