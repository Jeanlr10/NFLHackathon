"""Exploratory sweep of alternative architectures, representations, and targets.

Strictly exploratory: uses only training prospects (Studies 1 & 2) or non-test prospects
(all 5 positions excluding the 33 sealed test prospects). Never touches sealed test sets.

Experiments:
  1. Alternative tabular architectures on DL (n=70) and DB (n=57) training CV:
     PLSRegression, SVR (RBF), KernelRidge (RBF), RandomForest, ExtraTrees, MLPRegressor,
     with flag-free tracking features and day-demeaned tracking features.
  2. MiniRocket-style random 1D convolutional kernels on normalized 10 Hz drill traces
     (DL and DB training CV), with RidgeCV on top.
  3. Larger-n targets across all non-test prospects (excluding 33 sealed test IDs):
     - Predict missing Combine 3-cone & short shuttle from position-drill tracking + baseline.
     - Predict NGS athleticism score, log draft pick, and career games active/started.

Run: uv run python -m src.explore_methods
"""
import json
import time

import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, RepeatedStratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src import io, outcomes
from src.encoder import normalize_trace
from src.features import MIN_FRAMES
from src.models import ALPHAS, L1_RATIOS, FamilyComposite, oos_r2
from src.split import cv_folds
from src.study import STUDIES

OUT = io.ROOT / "results" / "explore" / "methods_sweep.json"


def sealed_test_ids() -> set[int]:
    ids = set()
    for fn in STUDIES.values():
        st = fn()
        p = pl.read_parquet(st.prospects)
        ids.update(int(x) for x in p.filter(pl.col("split") == "test")["nfl_id"].to_list())
    return ids


def _add_base_cols(p: pl.DataFrame) -> pl.DataFrame:
    return p.with_columns([
        pl.col("draft_pick").cast(pl.Float64).log().alias("log_pick"),
        (pl.col("draft_year") == 2024).cast(pl.Float64).alias("year_2024"),
        (pl.col("draft_year") == 2025).cast(pl.Float64).alias("year_2025"),
    ])


def eval_dl_db_architectures() -> dict:
    """Compare architectures on DL (n=70) and DB (n=57) training CV (flag-free)."""
    seed_cfg = io.config()["seed"]
    results = {}
    for name, fn in STUDIES.items():
        st = fn()
        pr = _add_base_cols(pl.read_parquet(st.prospects).filter(pl.col("split") == "train"))
        fe = pl.read_parquet(st.features)
        df = pr.join(fe, on="nfl_id", how="left")
        plays = pl.read_parquet(st.plays)

        outcome_name = st.primary[0] if isinstance(st.primary, tuple) else st.primary
        base_num = list(st.base_num)
        base_bin = ["undrafted", "year_2024", "year_2025"]
        base_cols = base_num + base_bin

        # Flag-free tracking features (drop missing_* flags which caused DL test loss)
        trk_cols = [c for c in fe.columns if c != "nfl_id" and not c.startswith("missing_")]

        folds = cv_folds(df, seed_cfg)
        train_ids = df["nfl_id"].to_list()
        id_to_row = {nid: i for i, nid in enumerate(train_ids)}

        # Precompute outer-fold outcomes once
        fold_y = {}
        for rep, fld, tr_nids, va_nids in folds:
            s = outcomes.player_scores(plays, outcome_name, fit_ids=tr_nids, min_plays=st.min_plays[outcome_name])
            ymap = dict(zip(s["nfl_id"].to_list(), s["score"].to_list()))
            tr_idx = [id_to_row[i] for i in tr_nids if ymap.get(i) is not None]
            va_idx = [id_to_row[i] for i in va_nids if ymap.get(i) is not None]
            fold_y[(rep, fld)] = (
                tr_idx,
                va_idx,
                np.array([ymap[train_ids[i]] for i in tr_idx]),
                np.array([ymap[train_ids[i]] for i in va_idx]),
            )

        X_base_df = df.select(base_cols).to_pandas()
        X_full_df = df.select(base_cols + trk_cols).to_pandas()

        def make_pre(cols):
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())

        models = {
            "ElasticNet_B": ("B", lambda seed: TransformedTargetRegressor(
                ElasticNet(alpha=1.0, l1_ratio=0.1, max_iter=20000, random_state=seed), transformer=StandardScaler())),
            "Ridge_B": ("B", lambda seed: RidgeCV(alphas=np.logspace(-2, 4, 25))),
            "Ridge_B+F_noflag": ("BF", lambda seed: RidgeCV(alphas=np.logspace(-2, 4, 25))),
            "PLS2_B+F_noflag": ("BF", lambda seed: PLSRegression(n_components=2)),
            "PLS3_B+F_noflag": ("BF", lambda seed: PLSRegression(n_components=3)),
            "SVR_RBF_B+F_noflag": ("BF", lambda seed: SVR(C=1.0, epsilon=0.1)),
            "KernelRidge_RBF_B+F_noflag": ("BF", lambda seed: KernelRidge(alpha=10.0, kernel="rbf")),
            "ExtraTrees_B+F_noflag": ("BF", lambda seed: ExtraTreesRegressor(
                n_estimators=200, max_depth=3, min_samples_leaf=5, random_state=seed, n_jobs=4)),
            "RandomForest_B+F_noflag": ("BF", lambda seed: RandomForestRegressor(
                n_estimators=200, max_depth=3, min_samples_leaf=5, random_state=seed, n_jobs=4)),
            "MLP_B+F_noflag": ("BF", lambda seed: MLPRegressor(
                hidden_layer_sizes=(16,), alpha=5.0, max_iter=1000, early_stopping=True, random_state=seed)),
        }

        study_res = {}
        for mname, (fset, ctor) in models.items():
            X_df = X_base_df if fset == "B" else X_full_df
            X_np = X_df.to_numpy(dtype=float)
            rep_r2 = []
            for rep in range(10):
                oof_pred = np.full(len(df), np.nan)
                oof_true = np.full(len(df), np.nan)
                for fld in range(5):
                    tr_idx, va_idx, y_tr, y_va = fold_y[(rep, fld)]
                    pre = make_pre(X_df.columns)
                    X_tr = pre.fit_transform(X_np[tr_idx])
                    X_va = pre.transform(X_np[va_idx])
                    est = ctor(seed_cfg + rep * 10 + fld)
                    est.fit(X_tr, y_tr)
                    pred = np.asarray(est.predict(X_va)).ravel()
                    oof_pred[va_idx] = pred
                    oof_true[va_idx] = y_va
                ok = ~np.isnan(oof_true)
                rep_r2.append(float(r2_score(oof_true[ok], oof_pred[ok])))
            study_res[mname] = {
                "mean_r2": round(float(np.mean(rep_r2)), 4),
                "sd_r2": round(float(np.std(rep_r2)), 4),
                "pos_repeats": int(sum(r > 0 for r in rep_r2)),
            }

        # Paired delta vs Ridge_B
        results[f"{name}_{outcome_name}"] = study_res
    return results


def eval_minirocket_traces() -> dict:
    """MiniRocket-style random 1D dilated convolutions on normalized 10 Hz drill traces."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(2027)
    rng = np.random.default_rng(2027)
    T = io.combine_tracking()

    # Build normalized traces (N, 7, 64) for all study prospects (train only)
    seed_cfg = io.config()["seed"]
    out = {}
    for name, fn in STUDIES.items():
        st = fn()
        pr = _add_base_cols(pl.read_parquet(st.prospects).filter(pl.col("split") == "train"))
        plays = pl.read_parquet(st.plays)
        outcome_name = st.primary[0] if isinstance(st.primary, tuple) else st.primary
        train_ids = pr["nfl_id"].to_list()
        train_set = set(train_ids)

        # Extract traces for train_set
        sub = T.filter(pl.col("nfl_id").is_in(list(train_set)))
        arrs, nids = [], []
        for (ev,), g in sub.group_by("event_id", maintain_order=True):
            if g.height < MIN_FRAMES:
                continue
            arrs.append(normalize_trace(*(g[c].to_numpy().astype(float) for c in ("x", "y", "s", "a"))))
            nids.append(int(g["nfl_id"][0]))
        X_tr_all = torch.from_numpy(np.stack(arrs))  # (M, 7, 64)

        # Random dilated 1D conv kernels (PPV + Max pooling -> 2 * n_kernels features)
        n_kernels = 256
        dilations = [1, 2, 4, 8]
        feats_list = []
        with torch.no_grad():
            for d in dilations:
                k_per_d = n_kernels // len(dilations)
                w = torch.randn(k_per_d, 7, 5)
                w = w - w.mean(dim=(1, 2), keepdim=True)
                b = torch.empty(k_per_d).uniform_(-1.0, 1.0)
                conv = F.conv1d(X_tr_all, w, bias=b, dilation=d, padding=2 * d)
                ppv = (conv > 0).float().mean(dim=2)
                mx = conv.max(dim=2).values
                feats_list.append(torch.cat([ppv, mx], dim=1))
        trace_feats = torch.cat(feats_list, dim=1).numpy()  # (M, 2*n_kernels)

        # Average per player
        p_feats = {}
        nid_arr = np.array(nids)
        for nid in train_ids:
            mask = nid_arr == nid
            p_feats[nid] = trace_feats[mask].mean(axis=0) if mask.any() else np.zeros(trace_feats.shape[1])
        X_mr = np.vstack([p_feats[nid] for nid in train_ids])

        # Baseline
        base_cols = list(st.base_num) + ["undrafted", "year_2024", "year_2025"]
        X_b = pr.select(base_cols).to_numpy().astype(float)

        id_to_row = {nid: i for i, nid in enumerate(train_ids)}
        folds = list(cv_folds(pr, seed_cfg))
        r2_b, r2_mr, r2_bmr = [], [], []
        for rep in range(10):
            pb, pmr, pbmr, ytrue = (np.full(len(pr), np.nan) for _ in range(4))
            for fld in range(5):
                _, _, tr_nids, va_nids = folds[rep * 5 + fld]
                s = outcomes.player_scores(plays, outcome_name, fit_ids=tr_nids, min_plays=st.min_plays[outcome_name])
                ymap = dict(zip(s["nfl_id"].to_list(), s["score"].to_list()))
                tr_idx = [id_to_row[i] for i in tr_nids if ymap.get(i) is not None]
                va_idx = [id_to_row[i] for i in va_nids if ymap.get(i) is not None]
                y_tr = np.array([ymap[train_ids[i]] for i in tr_idx])
                y_va = np.array([ymap[train_ids[i]] for i in va_idx])
                ytrue[va_idx] = y_va

                pre_b = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
                Xb_tr, Xb_va = pre_b.fit_transform(X_b[tr_idx]), pre_b.transform(X_b[va_idx])
                pre_m = StandardScaler()
                Xm_tr, Xm_va = pre_m.fit_transform(X_mr[tr_idx]), pre_m.transform(X_mr[va_idx])

                mb = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(Xb_tr, y_tr)
                mm = RidgeCV(alphas=np.logspace(0, 5, 20)).fit(Xm_tr, y_tr)
                mbm = RidgeCV(alphas=np.logspace(0, 5, 20)).fit(np.hstack([Xb_tr, Xm_tr]), y_tr)

                pb[va_idx] = mb.predict(Xb_va)
                pmr[va_idx] = mm.predict(Xm_va)
                pbmr[va_idx] = mbm.predict(np.hstack([Xb_va, Xm_va]))
            ok = ~np.isnan(ytrue)
            r2_b.append(float(r2_score(ytrue[ok], pb[ok])))
            r2_mr.append(float(r2_score(ytrue[ok], pmr[ok])))
            r2_bmr.append(float(r2_score(ytrue[ok], pbmr[ok])))

        out[f"{name}_{outcome_name}"] = {
            "Ridge_B_mean_r2": round(float(np.mean(r2_b)), 4),
            "MiniRocket_only_mean_r2": round(float(np.mean(r2_mr)), 4),
            "MiniRocket_plus_B_mean_r2": round(float(np.mean(r2_bmr)), 4),
            "delta_bmr_minus_b": round(float(np.mean(np.array(r2_bmr) - np.array(r2_b))), 4),
        }
    return out


def eval_larger_n_targets() -> dict:
    """Test larger-n targets across all non-test prospects (excluding 33 sealed test IDs)."""
    test_ids = sealed_test_ids()
    comb = io.combine_results().filter(~pl.col("nfl_id").is_in(list(test_ids)))
    players = io.players().filter(~pl.col("nfl_id").is_in(list(test_ids)))
    career = io.career().filter(~pl.col("nfl_id").is_in(list(test_ids)))
    T = io.combine_tracking().filter(~pl.col("nfl_id").is_in(list(test_ids)))

    # Compute simple universal per-player tracking summaries (mean/max s, max a, mean duration, path_eff)
    # excluding FORTY_YARD_DASH so we test whether position drills add to 40/10-yd/size!
    pos_drills = T.filter(pl.col("drill_type") != "FORTY_YARD_DASH")
    agg = (
        pos_drills.sort(["event_id", "time"])
        .group_by("event_id")
        .agg([
            pl.col("nfl_id").first(),
            pl.col("s").max().alias("peak_s"),
            pl.col("s").mean().alias("mean_s"),
            pl.col("a").max().alias("peak_a"),
            pl.col("a").min().alias("min_a"),
            (pl.len() * 0.1).alias("dur"),
            (((pl.col("x").last() - pl.col("x").first()) ** 2 + (pl.col("y").last() - pl.col("y").first()) ** 2).sqrt()
             / pl.col("dis").sum().clip(lower_bound=1e-6)).alias("path_eff"),
        ])
        .group_by("nfl_id")
        .agg([
            pl.col("peak_s").mean().alias("pos_peak_s_mean"),
            pl.col("peak_s").max().alias("pos_peak_s_max"),
            pl.col("mean_s").mean().alias("pos_mean_s"),
            pl.col("peak_a").mean().alias("pos_peak_a_mean"),
            pl.col("peak_a").max().alias("pos_peak_a_max"),
            pl.col("min_a").mean().alias("pos_min_a_mean"),
            pl.col("dur").mean().alias("pos_dur_mean"),
            pl.col("path_eff").mean().alias("pos_path_eff"),
        ])
    )

    df = (
        comb.join(players.select("nfl_id", "draft_overall_pick"), on="nfl_id", how="left")
        .join(career.select("nfl_id", "career_games_started", "career_games_active"), on="nfl_id", how="left")
        .join(agg, on="nfl_id", how="left")
        .with_columns([
            pl.col("draft_overall_pick").is_null().cast(pl.Float64).alias("undrafted"),
            pl.col("draft_overall_pick").fill_null(300).log().alias("log_pick"),
        ])
    )

    # One-hot position
    pos_dummies = df.select("combine_position").to_dummies()
    df = pl.concat([df, pos_dummies], how="horizontal")
    pos_cols = pos_dummies.columns

    base_cols = ["combine_height", "combine_weight", "arm_length", "forty", "ten_yd_split", "vertical", "broad_jump"] + pos_cols
    trk_cols = ["pos_peak_s_mean", "pos_peak_s_max", "pos_mean_s", "pos_peak_a_mean", "pos_peak_a_max", "pos_min_a_mean", "pos_dur_mean", "pos_path_eff"]

    targets = {
        "three_cone": df.filter(pl.col("three_cone").is_not_null()),
        "short_shuttle": df.filter(pl.col("short_shuttle").is_not_null()),
        "ngs_athleticism_score": df.filter(pl.col("ngs_athleticism_score").is_not_null()),
        "log_pick": df.filter(pl.col("draft_overall_pick").is_not_null()),
        "career_games_started": df,
    }

    out = {}
    for tname, sub in targets.items():
        y = sub[tname].to_numpy().astype(float)
        Xb = sub.select(base_cols).to_numpy().astype(float)
        Xf = sub.select(base_cols + trk_cols).to_numpy().astype(float)
        kf = KFold(n_splits=5, shuffle=True, random_state=2027)
        oof_b, oof_f, oof_gb_b, oof_gb = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
        for tr, va in kf.split(Xb):
            pre_b = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
            pre_f = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
            Xb_tr, Xb_va = pre_b.fit_transform(Xb[tr]), pre_b.transform(Xb[va])
            Xf_tr, Xf_va = pre_f.fit_transform(Xf[tr]), pre_f.transform(Xf[va])

            oof_b[va] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Xb_tr, y[tr]).predict(Xb_va)
            oof_f[va] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Xf_tr, y[tr]).predict(Xf_va)
            oof_gb_b[va] = ExtraTreesRegressor(n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=2027, n_jobs=4).fit(Xb_tr, y[tr]).predict(Xb_va)
            oof_gb[va] = ExtraTreesRegressor(n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=2027, n_jobs=4).fit(Xf_tr, y[tr]).predict(Xf_va)

        out[tname] = {
            "n": int(len(y)),
            "Ridge_B_r2": round(float(r2_score(y, oof_b)), 4),
            "Ridge_B+pos_drills_r2": round(float(r2_score(y, oof_f)), 4),
            "delta_ridge": round(float(r2_score(y, oof_f) - r2_score(y, oof_b)), 4),
            "ExtraTrees_B_r2": round(float(r2_score(y, oof_gb_b)), 4),
            "ExtraTrees_B+pos_drills_r2": round(float(r2_score(y, oof_gb)), 4),
            "delta_extratrees": round(float(r2_score(y, oof_gb) - r2_score(y, oof_gb_b)), 4),
        }
    return out


def main() -> None:
    t0 = time.time()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "dl_db_architectures": eval_dl_db_architectures(),
        "minirocket_traces": eval_minirocket_traces(),
        "larger_n_targets": eval_larger_n_targets(),
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
