"""Exploratory Study 3c: are the four Study 3b leads driven by the athlete or by the drill setup?
(DECISIONS 2026-10-17; descriptive, no outcomes.)

  C1 day effect     eta² of day and draft year; retest after removing each day's mean
  C2 duration parts retest of pre-onset, active, and post-stop time (duration leads only)
  C3 break side     backpedal-45 only: same vs opposite break direction between attempts (descriptive)
  C4 overlap        CV R² of the player value from all nine stopwatch and size measures together

Run: uv run python -m src.explore_leads   (writes results/explore/leads.json)
"""
import json

import numpy as np
import polars as pl
from sklearn.model_selection import RepeatedKFold

from src import io
from src.explore import OUT, enet, sealed_ids
from src.explore_rr import MEASURES, rho
from src.features import DT, Params, per_trace

BP45, GAUNTLET = "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION", "GAUNTLET_DRILL"
LEADS = [("DB", BP45, "duration"), ("DB", BP45, "path_eff"), ("DB", BP45, "peak_decel"), ("TE", GAUNTLET, "duration")]
ONSET = Params().onset_speed
MIN_SIDE = 15


def trace_extras(T: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for (ev,), g in T.sort("event_id", "time").group_by("event_id", maintain_order=True):
        s, x, y = g["s"].to_numpy(), g["x"].to_numpy(), g["y"].to_numpy()
        mv = np.flatnonzero(s > ONSET)
        on, off = (int(mv[0]), int(mv[-1])) if len(mv) else (0, len(s) - 1)
        k = min(on + round(1.0 / DT), len(s) - 1)
        v1 = np.array([x[k] - x[on], y[k] - y[on]])
        v2 = np.array([x[-1] - x[on], y[-1] - y[on]])
        rows.append(dict(event_id=ev, day=g["time"][0].date(), pre_onset=on * DT, active=(off - on + 1) * DT,
                         post_stop=(len(s) - 1 - off) * DT, side=float(np.sign(v1[0] * v2[1] - v1[1] * v2[0]))))
    return pl.DataFrame(rows)


def pairs(tr: pl.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    two = (tr.drop_nulls(col).sort("nfl_id", "attempt").group_by("nfl_id", maintain_order=True).head(2)
             .with_columns(pl.int_range(pl.len()).over("nfl_id").alias("k")))
    w = two.pivot(on="k", index="nfl_id", values=[col, "side"]).drop_nulls()
    return w[f"{col}_0"].to_numpy(), w[f"{col}_1"].to_numpy(), w


def eta2(v: np.ndarray, g: np.ndarray) -> float:
    df = pl.DataFrame(dict(v=v, g=g))
    m = df.with_columns(pl.col("v").mean().over("g").alias("gm"))
    v, gm = m["v"].to_numpy(), m["gm"].to_numpy()
    return float(np.sum((gm - v.mean()) ** 2) / np.sum((v - v.mean()) ** 2))


def cv_r2(X, y, seed: int) -> float:
    by = []
    for rep, (a, b) in enumerate(RepeatedKFold(n_splits=5, n_repeats=10, random_state=seed).split(X)):
        if rep % 5 == 0:
            by.append([0.0, 0.0])
        p = enet(seed).fit(X.iloc[a], y[a]).predict(X.iloc[b])
        by[-1][0] += np.sum((y[b] - p) ** 2)
        by[-1][1] += np.sum((y[b] - y[a].mean()) ** 2)
    return float(np.mean([1 - u / v for u, v in by]))


def main() -> None:
    seed = io.config()["seed"]
    sealed = list(sealed_ids())
    c = io.combine_results().filter(~pl.col("nfl_id").is_in(sealed))
    T = io.combine_tracking().filter(pl.col("drill_name").is_in([BP45, GAUNTLET]) & ~pl.col("nfl_id").is_in(sealed))
    tr = (per_trace(T).join(trace_extras(T), on="event_id")
          .join(c.select("nfl_id", "combine_position", "draft_year"), on="nfl_id")
          .with_columns(pl.col(pl.Float64).fill_nan(None)))
    res = dict(note="EXPLORATORY Study 3c (DECISIONS 2026-10-17). Descriptive; no outcomes used.", leads={})
    for pos, drill, f in LEADS:
        d = tr.filter((pl.col("combine_position") == pos) & (pl.col("drill_name") == drill)).drop_nulls(f)
        a, b, w = pairs(d, f)
        r = dict(n_traces=d.height, retest=round(rho(a, b), 3), retest_n=len(a),
                 eta2_day=round(eta2(d[f].to_numpy(), d["day"].cast(pl.Utf8).to_numpy()), 3),
                 eta2_year=round(eta2(d[f].to_numpy(), d["draft_year"].to_numpy()), 3),
                 n_days=d["day"].n_unique())
        dm = d.with_columns((pl.col(f) - pl.col(f).mean().over("day")).alias("dm"))
        a2, b2, _ = pairs(dm, "dm")
        r["retest_day_demeaned"] = round(rho(a2, b2), 3)
        if f == "duration":
            r["parts"] = {}
            for part in ("pre_onset", "active", "post_stop"):
                pa, pb, _ = pairs(d, part)
                r["parts"][part] = dict(mean_s=round(float(d[part].mean()), 2),
                                        share=round(float(d[part].mean() / d["duration"].mean()), 3),
                                        retest=round(rho(pa, pb), 3) if np.std(pa) > 0 and np.std(pb) > 0 else None)
        if drill == BP45:
            same = (w["side_0"] == w["side_1"]).to_numpy()
            r["side"] = dict(opposite_share=round(float(1 - same.mean()), 3), n_same=int(same.sum()),
                             n_opposite=int((~same).sum()))
            for name, m in (("same", same), ("opposite", ~same)):
                if m.sum() >= MIN_SIDE:
                    r["side"][f"retest_{name}"] = round(rho(a[m], b[m]), 3)
        pv = d.group_by("nfl_id").agg(pl.col(f).mean()).join(c.select("nfl_id", *MEASURES), on="nfl_id")
        r["c4_n"] = pv.height
        r["c4_cv_r2_all_measures"] = round(cv_r2(pv.select(MEASURES).to_pandas(), pv[f].to_numpy(), seed), 3)
        fails = [k for k, ok in (("C1 day-demeaned retest < 0.70", r["retest_day_demeaned"] >= 0.70),
                                 ("C2 active-part retest < 0.70", f != "duration" or
                                  (r["parts"]["active"]["retest"] or 0) >= 0.70),
                                 ("C4 R² >= 0.25", r["c4_cv_r2_all_measures"] < 0.25)) if not ok]
        r["verdict"] = "athlete-driven and new" if not fails else "not confirmed"
        r["failed"] = fails
        res["leads"][f"{pos}|{drill}|{f}"] = r
        print(f"{pos} {drill[:20]} {f}: {r}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "leads.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
