"""Phase 7 figures and the writeup changes (DECISIONS 2026-10-17, two entries). One function per figure. Grayscale styling throughout.

Run: uv run python -m src.figures   (writes figures/fig*.png and figures/alt_text.json)
"""
import json

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import io  # noqa: E402
from src.features import FAMILY, load_traces  # noqa: E402
from src.prepare import PRIMARY  # noqa: E402

OUT = io.ROOT / "figures"
RES = io.ROOT / "results"
INTERIM = io.ROOT / "data" / "interim"
Y_LABEL = "first-step score (yd/s², role-adjusted)"
ONSET = 0.3          # yd/s, same as src.features.Params.onset_speed
HORIZON = 2.5        # s shown in the trace figure
N_BINS = 7           # quantile bins in figure 4a (about 10 of the 70 training prospects each)
UNITS = {"start_accel": "yd/s²", "t_2yd": "s", "t_5yd": "s", "peak_decel": "yd/s²", "cut_entry_speed": "yd/s",
         "cut_speed_kept": "ratio", "cut_exit_accel": "yd/s²", "path_eff": "ratio", "peak_speed": "yd/s",
         "duration": "s"}
DRILL_NAME = {"forty": "40-yd dash", "wave": "wave drill", "bag": "four-bag drill", "rush": "pass-rush drill",
              "club": "run-and-club drill", "hoop": "run-the-hoop drill", "body": "body-control drill"}
FAM_NAME = {"start": "start", "cod": "change of direction", "efficiency": "efficiency"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def feature_label(col: str) -> str:
    drill, k = col.split("__", 1)
    name = {"path_eff": "path efficiency", "t_2yd": "time to 2 yd", "t_5yd": "time to 5 yd"}.get(k, k.replace("_", " "))
    return f"{DRILL_NAME[drill]}: {name} ({UNITS[k]})"


# ---------- figure 1: abstention curve ----------

def kept_mae_curve(width: np.ndarray, err: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """MAE of the kept prospects when the widest `rate` share is abstained on."""
    order = np.argsort(width, kind="stable")
    n = len(width)
    return np.array([err[order[:max(1, n - int(round(r * n)))]].mean() for r in rates])


def _cv_curve(path, lo, hi, rates):
    d = pl.read_parquet(path).filter((pl.col("outcome") == PRIMARY) & (pl.col("learner") == "enet")
                                     & (pl.col("feature_set") == "B+C"))
    curves = []
    for _, g in d.group_by("repeat"):
        w = (g[hi] - g[lo]).to_numpy()
        curves.append(kept_mae_curve(w, np.abs((g["y"] - g["pred"]).to_numpy()), rates))
    return np.mean(curves, axis=0)


def fig_abstention() -> str:
    rates = np.linspace(0, 0.6, 31)
    cvp = _cv_curve(INTERIM / "conformal_val.parquet", "cvp_lo_0.8", "cvp_hi_0.8", rates)
    nsp = _cv_curve(INTERIM / "conformal_normalized_val.parquet", "nsp_lo_0.8", "nsp_hi_0.8", rates)
    t = pl.read_parquet(INTERIM / "final_test_rows.parquet").filter((pl.col("outcome") == PRIMARY)
                                                                     & (pl.col("model") == "enet B+C"))
    y = t["y"].to_numpy()
    tr = np.arange(0, 11) / len(y)
    t_cvp = kept_mae_curve((t["cvp_hi_80"] - t["cvp_lo_80"]).to_numpy(), np.abs(y - t["pred"].to_numpy()), tr)
    mid = ((t["nsp_lo_80"] + t["nsp_hi_80"]) / 2).to_numpy()
    t_nsp = kept_mae_curve((t["nsp_hi_80"] - t["nsp_lo_80"]).to_numpy(), np.abs(y - mid), tr)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (c1, c2, x), title in ((a, (cvp, nsp, rates), "Train CV (70 prospects, 10 repeats)"),
                                   (b, (t_cvp, t_nsp, tr), "Test (18 prospects)")):
        mk = dict(marker="o", ms=4) if ax is b else {}
        ax.plot(100 * x, c1, "k-", label="CV+ width (pre-registered)", **mk)
        ax.plot(100 * x, c2, color="0.45", ls="--", label="normalized width (exploratory)",
                **(dict(marker="s", ms=4, mfc="white") if ax is b else {}))
        ax.axvline(30, color="0.7", lw=0.8, ls=":")
        ax.text(30.5, ax.get_ylim()[1], "30% target", va="top", fontsize=8, color="0.4")
        ax.set_xlabel("abstention rate (%; widest intervals first)")
        ax.set_title(title, fontsize=10)
    a.set_ylabel(f"MAE of kept prospects\n({Y_LABEL})")
    a.legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(OUT / "fig1_abstention.png")
    plt.close(fig)
    return ("Two panels plotting the mean absolute error of kept prospects against the abstention rate for the "
            "B+C elastic net on the primary outcome. In train cross-validation the pre-registered CV+ width curve "
            "rises as wide intervals are dropped (abstaining removes easy prospects), while the exploratory "
            "normalized width curve falls slightly. On the 18 test prospects the same pattern appears more sharply: "
            "abstaining by CV+ width raises the kept error from 0.33 to about 0.46 at 33%, while abstaining by normalized width "
            "lowers it. The test curve moves in steps of one prospect (5.6%).")


# ---------- figure 2: gain over baseline ----------

def _forest(ax, rows, cv, te):
    """rows: (cv metrics dict, test dict, label). Open circle = train CV mean ± 1 sd; square = test with 95% CI."""
    for i, (c, t, name) in enumerate(rows):
        yy = len(rows) - 1 - i
        ax.errorbar(c["gain_r2_mean"], yy + 0.15, xerr=c["gain_r2_sd"], fmt="o", color="0.4", mfc="white", capsize=3,
                    label="train CV: mean ± 1 sd over repeats" if i == 0 else None)
        lo, hi = t["gain_ci"]
        ax.errorbar(t["gain_r2"], yy - 0.15, xerr=[[t["gain_r2"] - lo], [hi - t["gain_r2"]]], fmt="s", color="k",
                    capsize=3, label="test: value and 95% bootstrap CI" if i == 0 else None)
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_yticks(range(len(rows)), [r[2] for r in rows][::-1])
    ax.set_xlabel("ΔR² vs baseline B (same learner)")


DB_NAME = {"break_speed": "break speed", "break_accel": "break accel.", "tackle_any": "tackle rate"}


def fig_gain() -> str:
    cv = json.loads((RES / "models_val.json").read_text())["metrics"][PRIMARY]
    fin = json.loads((RES / "final.json").read_text())
    te = fin["outcomes"][PRIMARY]["models"]
    spec = [("enet", "B+C", "B+C, elastic net (primary)"), ("enet", "B+C_noflags", "B+C without missing flags"),
            ("enet", "B+F", "B+F (all 50 features)"), ("enet", "B+E", "B+E (trace encoder)"),
            ("lgbm", "B+F", "B+F, LightGBM")]
    fig, (a, d, b) = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1.4, 1], wspace=0.75))
    _forest(a, [(cv[l][f], te[l][f], name) for l, f, name in spec], cv, te)
    a.set_title("(a) Study 1 (DL), first step, 18 test prospects", fontsize=10)
    a.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)

    dcv = json.loads((RES / "db" / "models_val.json").read_text())["metrics"]
    dte = json.loads((RES / "db" / "final.json").read_text())["outcomes"]
    rows = [(dcv[o]["enet"][f], dte[o]["models"]["enet"][f], f"{DB_NAME[o]}: {f}{' (primary)' if f == 'B+C' else ''}")
            for o in DB_NAME for f in ("B+C", "B+E")]
    _forest(d, rows, dcv, dte)
    d.set_title("(b) Study 2 (DB), three outcomes, 15 test prospects", fontsize=10)

    fam = fin["family_permutation"]["families"]
    obs = next(iter(fam.values()))["cv_r2_observed"]
    for i, k in enumerate(FAMILY):
        v = fam[k]
        b.plot([v["null_mean"], v["null_p95"]], [i, i], color="0.6", lw=3, solid_capstyle="butt",
               label="null: mean to 95th percentile" if i == 0 else None)
        b.plot(v["null_mean"], i, "o", color="0.4", mfc="white")
        b.text(max(obs, v["null_p95"]) + 0.001, i, f"Holm p = {v['p_holm']:.2f}", va="center", fontsize=8)
    b.axvline(obs, color="k", lw=1.2, label=f"observed B+C (CV R² {obs:.3f})")
    b.set_yticks(range(3), [FAM_NAME[k] for k in FAMILY])
    b.set_ylim(-0.6, 2.9)
    b.set_xlabel("train-CV R² of B+C (fixed hyperparameters)")
    b.set_title("(c) Study 1 family permutation tests", fontsize=10)
    b.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16))
    b.margins(x=0.25)
    fig.savefig(OUT / "fig2_gain.png")
    plt.close(fig)
    return ("Three panels. Panel a: forest plot of the change in R² over the baseline for five tracking feature sets "
            "on the Study 1 (defensive line) primary outcome, with train cross-validation means and test values with "
            "95% bootstrap intervals. Only LightGBM B+F gained in cross-validation; on test every interval includes "
            "or lies below zero, and the primary B+C interval lies below zero. Panel b: the same for Study 2 "
            "(defensive backs), B+C and B+E on each of three outcomes. Cross-validation gains are near zero; every "
            "test interval includes zero except B+E on break acceleration, a secondary comparison treated as likely "
            "chance. The break-speed B+C interval is a single point at zero because the model predicted a constant. "
            "Panel c: for each Study 1 feature family, the observed cross-validated R² sits inside the permutation "
            "null; no family is significant.")


# ---------- figure 3: average drill trace ----------

def onset_speed_curve(s: np.ndarray, n: int) -> np.ndarray:
    """Speed from movement onset for n frames (NaN-padded if the trace ends earlier)."""
    on = np.flatnonzero(s > ONSET)
    out = np.full(n, np.nan)
    if len(on):
        seg = s[on[0]:on[0] + n]
        out[:len(seg)] = seg
    return out


def fig_traces() -> str:
    p = pl.read_parquet(INTERIM / "prospects.parquet").filter(pl.col("split") == "train")
    q1, q2 = np.quantile(p[PRIMARY].to_numpy(), [1 / 3, 2 / 3])
    grp = {i: ("low" if v <= q1 else "high" if v >= q2 else None) for i, v in zip(p["nfl_id"], p[PRIMARY])}
    T = load_traces().filter(pl.col("nfl_id").is_in(p["nfl_id"].to_list()))
    n = int(round(HORIZON / 0.1)) + 1
    t = np.arange(n) * 0.1
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    counts = {}
    for ax, drill in zip(axes, ("FORTY_YARD_DASH", "PASS_RUSH_DRILL")):
        per = {}
        for (ev, nid), g in T.filter(pl.col("drill_name") == drill).group_by("event_id", "nfl_id"):
            if grp.get(nid):
                per.setdefault(nid, []).append(onset_speed_curve(g.sort("time")["s"].to_numpy(), n))
        for label, style in (("high", dict(color="k", ls="-")), ("low", dict(color="0.4", ls="--"))):
            m = np.array([np.nanmean(v, axis=0) for k, v in per.items() if grp[k] == label])
            mu, se = np.nanmean(m, axis=0), np.nanstd(m, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(m), axis=0))
            ax.fill_between(t, mu - 1.96 * se, mu + 1.96 * se, color="0.85" if label == "high" else "0.7",
                            alpha=0.6, lw=0)
            ax.plot(t, mu, lw=1.6, label=f"{label} third of first-step score (n = {len(m)})", **style)
            counts[(drill, label)] = len(m)
        ax.set_title({"FORTY_YARD_DASH": "40-yd dash", "PASS_RUSH_DRILL": "pass-rush drill"}[drill], fontsize=10)
        ax.set_xlabel("time since movement onset (s)")
    axes[0].set_ylabel("speed (yd/s)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(OUT / "fig3_traces.png")
    plt.close(fig)
    return ("Two panels of average speed against time since movement onset in the 40-yard dash and the pass-rush "
            "drill, for training prospects in the top and bottom thirds of the in-game first-step score, with 95% "
            "bands. The two groups' curves largely overlap in both drills.")


# ---------- figure 4: partial dependence ----------

def fig_partial_dependence() -> tuple[str, dict]:
    from src.evaluate import load
    from src.models import MODELS
    p, X, cols = load()
    seed = io.config()["seed"]
    train = p.filter(pl.col("split") == "train")
    ids = train["nfl_id"].to_list()
    Xpd = X.to_pandas().set_index("nfl_id").loc[ids]
    y = train[PRIMARY].to_numpy()
    gs = MODELS[("lgbm", "B+F")]("B+F", cols, seed).fit(Xpd, y)
    tuned = json.loads((RES / "final.json").read_text())["outcomes"][PRIMARY]["tuning"]["lgbm B+F"]["n_estimators"]
    assert gs.best_params_["lgb__n_estimators"] == tuned, "refit does not match Phase 6 tuning"
    est = gs.best_estimator_
    names = list(est["pre"].get_feature_names_out())
    gain = est["lgb"].booster_.feature_importance(importance_type="gain")
    imp = {n.split("__", 1)[1]: float(g) for n, g in zip(names, gain)}
    trk = {k: v for k, v in imp.items() if k in cols["trk"]}
    top = max(trk, key=trk.get)
    x = Xpd[top].to_numpy(dtype=float)
    grid = np.linspace(*np.nanpercentile(x, [5, 95]), 40)
    ice = np.empty((len(Xpd), len(grid)))
    for j, g in enumerate(grid):
        Xg = Xpd.copy()
        Xg[top] = g
        ice[:, j] = est.predict(Xg)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    edges = np.nanquantile(x, np.linspace(0, 1, N_BINS + 1))
    k = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, N_BINS - 1)
    bx = np.array([np.nanmean(x[k == i]) for i in range(N_BINS)])
    by = np.array([y[k == i].mean() for i in range(N_BINS)])
    be = np.array([1.96 * y[k == i].std(ddof=1) / np.sqrt((k == i).sum()) for i in range(N_BINS)])
    a.errorbar(bx, by, yerr=be, fmt="o", color="0.3", mfc="white", capsize=3,
               label=f"binned training means ± 1.96 SE ({N_BINS} bins of ~{len(x) // N_BINS})")
    a.plot(grid, ice.mean(axis=0), "k-", lw=2, label="partial dependence")
    a.set_xlabel(feature_label(top))
    a.set_ylabel(Y_LABEL)
    a.legend(frameon=False, fontsize=8, loc="lower left")
    a.set_title("(a) Binned data and model", fontsize=10)
    for r in ice:
        b.plot(grid, r - r[0], color="0.75", lw=0.6)
    b.plot(grid, ice.mean(axis=0) - ice.mean(axis=0)[0], "k-", lw=2)
    b.set_xlabel(feature_label(top))
    b.set_ylabel("change in prediction (yd/s²)")
    b.set_title("(b) Partial dependence and ICE lines (zoomed)", fontsize=10)
    fig.savefig(OUT / "fig4_partial_dependence.png")
    plt.close(fig)
    pd_range = float(np.ptp(ice.mean(axis=0)))
    info = dict(model="lgbm B+F, refit on 70 training prospects", n_estimators=int(tuned), top_feature=top,
                top_gain_share_of_tracking=round(trk[top] / sum(trk.values()), 4) if sum(trk.values()) else None,
                tracking_gain_share_of_total=round(sum(trk.values()) / sum(imp.values()), 4),
                pd_range=round(pd_range, 4), outcome_sd=round(float(np.std(y, ddof=1)), 4),
                grid=[round(float(grid[0]), 4), round(float(grid[-1]), 4)])
    alt = (f"Partial dependence of the LightGBM B+F prediction on {feature_label(top)}, its most-used tracking "
           f"feature. Panel a overlays the partial dependence on binned means of the training outcome; the curve "
           f"moves by {pd_range:.3f} yd/s² across the 5th to 95th percentile, small next to the outcome's spread "
           f"(sd {info['outcome_sd']:.3f}). Panel b zooms in, with one gray line per prospect.")
    return alt, info


# ---------- figure 5: reliability vs overlap ----------

FEAT_FAMILY = {f: fam for fam, fs in FAMILY.items() for f in fs}
LEAD_NAME = {  # label and its (x, y) position in data units
    "DB|BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION|duration": ("DB backpedal-45 duration", (0.52, 0.95)),
    "DB|BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION|path_eff": ("DB backpedal-45 path efficiency", (0.52, 1.02)),
    "DB|BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION|peak_decel": ("DB backpedal-45 peak deceleration", (0.03, 0.80)),
    "TE|GAUNTLET_DRILL|duration": ("TE gauntlet duration", (0.12, 0.92))}


def fig_reliability() -> str:
    rr = json.loads((RES / "explore" / "reliability_overlap.json").read_text())
    leads = json.loads((RES / "explore" / "leads.json").read_text())["leads"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.fill_between([0, 0.5], 0.7, 1.1, color="0.93", lw=0)
    ax.axhline(0.7, color="0.6", lw=0.8, ls="--")
    ax.axvline(0.5, color="0.6", lw=0.8, ls="--")
    style = {"start": dict(marker="^"), "cod": dict(marker="s"), "efficiency": dict(marker="o")}
    seen = set()
    for cell, v in rr["cells"].items():
        for f, r in v["features"].items():
            if "retest" not in r or "overlap" not in r:
                continue
            fam = FEAT_FAMILY[f]
            ax.scatter(r["overlap"], r["retest"], s=22, facecolors="white", edgecolors="0.25", lw=0.8,
                       label=f"{FAM_NAME[fam]} feature" if fam not in seen else None, **style[fam])
            seen.add(fam)
    for i, (key, (name, (tx, ty))) in enumerate(LEAD_NAME.items()):
        pos, drill, f = key.split("|")
        r = rr["cells"][f"{pos}|{drill}"]["features"][f]
        dm = leads[key]["retest_day_demeaned"]
        x = r["overlap"] + (i - 1.5) * 0.008
        ax.annotate("", xy=(x, dm), xytext=(x, r["retest"]),
                    arrowprops=dict(arrowstyle="->", color="k", lw=0.9))
        ax.plot(x, dm, "o", color="k", ms=4, label="four 3b leads: retest within combine day" if i == 0 else None)
        ax.annotate(name, xy=(r["overlap"], r["retest"]), xytext=(tx, ty), fontsize=7, va="center",
                    arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))
    ax.text(0.01, 1.07, "reliable and new", fontsize=8, color="0.35", va="top")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.65, 1.1)
    ax.set_xlabel("largest |Spearman ρ| with a stopwatch or size measure (overlap)")
    ax.set_ylabel("test-retest Spearman ρ (attempt 1 vs 2)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(OUT / "fig5_reliability_overlap.png")
    plt.close(fig)
    n = rr["n_pairs_retest_and_overlap"]
    return (f"Scatter plot of test-retest reliability against overlap with stopwatch and size measures for {n} "
            f"tracking features across {rr['cells_with_retest']} position-and-drill combinations. Most points sit in the lower part of the "
            f"plot: features that add new information do not repeat between attempts. The few reliable features, "
            f"led by peak speed in the 40-yard dash, sit at the upper right, overlapping strongly with the stopwatch "
            f"40. Four features first appeared reliable and new; arrows show that their reliability falls to between "
            f"-0.02 and 0.36 once each combine day's mean is removed, so they reflect year-to-year differences in setup or recording rather than the "
            f"athlete.")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    alt = {"fig1_abstention.png": fig_abstention(), "fig2_gain.png": fig_gain(), "fig3_traces.png": fig_traces()}
    alt["fig4_partial_dependence.png"], info = fig_partial_dependence()
    alt["fig5_reliability_overlap.png"] = fig_reliability()
    (OUT / "alt_text.json").write_text(json.dumps(alt, indent=2))
    (RES / "figures_summary.json").write_text(json.dumps(dict(partial_dependence=info), indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
