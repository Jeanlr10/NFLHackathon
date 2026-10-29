"""Exploratory Study 3d: split-half consistency of per-cut features in single-attempt drills
(DECISIONS 2026-10-29; pre-specified, descriptive, no outcomes).

Per prospect: first attempt with >= 2 cuts; cuts split odd vs even in time order; Spearman between halves across
prospects, Spearman-Brown corrected, bootstrap CI. Primary: each half demeaned by combine day within the cell.
Calibration: the four Study 3b cells with a cut-feature retest, where split-half is compared with retest.
Excludes the 33 sealed test prospects of Studies 1 and 2.

Run: uv run python -m src.explore_split   (writes results/explore/split_half.json)
"""
import json
import time

import numpy as np
import polars as pl
from joblib import Parallel, delayed

from src import io
from src.explore import OUT, sealed_ids
from src.explore_rr import MIN_PAIRS, N_BOOT, NEW, rho
from src.features import DT, MIN_FRAMES, Params, find_cuts, trace_features

CUT = ["cut_entry_speed", "cut_speed_kept", "cut_exit_accel"]
PRIMARY = [("DL", d) for d in ("FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION", "FOUR_BAG_AGILITY_DRILL", "RUN_THE_HOOP_DRILL",
                                "BODY_CONTROL_DRILL", "RUN_AND_CLUB_DRILL")] + \
          [("DB", d) for d in ("BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL", "W_DRILL", "BOX_DRILL", "GAUNTLET_DRILL",
                                "TERYL_AUSTIN_DRILL_1", "TERYL_AUSTIN_DRILL_2")]
CALIB = [("DB", "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"), ("DL", "PASS_RUSH_DRILL"), ("DL", "SHORT_ZONE_BREAKS"),
         ("OL", "PASS_RUSH_DROP")]
CONSISTENT, CI_LOW = 0.70, 0.50
sb = lambda r: 2 * r / (1 + r)  # noqa: E731


def per_cut(x, y, s, p: Params = Params()) -> list[dict]:
    """The three cut features for each cut, with the features.py definitions."""
    if len(s) < MIN_FRAMES:
        return []
    ds = np.gradient(s, DT)
    cw = max(1, round(p.cut_window / DT))
    out = []
    for k, i in enumerate(find_cuts(x, y, s, p)):
        entry = s[max(0, i - cw):i + 1].max()
        out.append(dict(k=k, cut_entry_speed=float(entry),
                        cut_speed_kept=float(s[max(0, i - cw):i + cw + 1].min() / max(entry, 1e-6)),
                        cut_exit_accel=float(ds[i:i + cw + 1].max())))
    return out


def traces(T: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for (ev,), g in T.sort("event_id", "time").group_by("event_id", maintain_order=True):
        x, y, s = g["x"].to_numpy(), g["y"].to_numpy(), g["s"].to_numpy()
        cuts = per_cut(x, y, s)
        tf = trace_features(x, y, s)
        if cuts:   # sanity: the per-cut mean equals the trace feature
            for f in CUT:
                assert np.isclose(np.mean([c[f] for c in cuts]), tf[f]), (ev, f)
        base = dict(event_id=ev, nfl_id=g["nfl_id"][0], attempt=g["attempt"][0], day=g["time"][0].date())
        rows += [base | c for c in cuts]
        if not cuts:
            rows.append(base | dict(k=None, **{f: None for f in CUT}))
    return pl.DataFrame(rows)


def boot_sb(a: np.ndarray, b: np.ndarray, rng) -> list[float]:
    bs = [sb(rho(a[i], b[i])) for i in (rng.integers(0, len(a), len(a)) for _ in range(N_BOOT))]
    return [round(float(np.nanpercentile(bs, q)), 3) for q in (2.5, 97.5)]


def demean(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    return df.with_columns([(pl.col(c) - pl.col(c).mean().over("day")).alias(c) for c in cols])


def split_half(cuts: pl.DataFrame, rng) -> dict:
    """cuts: one row per cut (cell already filtered). Uses each prospect's first attempt with >= 2 cuts."""
    c = cuts.drop_nulls("k")
    n_cuts = c.group_by("nfl_id", "attempt").agg(pl.len().alias("n"), pl.col("day").first())
    first = (n_cuts.filter(pl.col("n") >= 2).sort("nfl_id", "attempt").group_by("nfl_id").first()
               .select("nfl_id", "attempt"))
    c = c.join(first, on=["nfl_id", "attempt"]).with_columns((pl.col("k") % 2).alias("half"))
    h = c.group_by("nfl_id", "half").agg(*[pl.col(f).mean() for f in CUT], pl.col("day").first())
    out = dict(n_prospects_2plus_cuts=first.height,
               median_cuts=float(n_cuts.join(first, on=["nfl_id", "attempt"])["n"].median()) if first.height else None,
               n_days=int(h["day"].n_unique()), features={})
    for f in CUT:
        r = {}
        for name, hh in (("raw", h), ("day_demeaned", demean(h, [f]))):
            w = hh.pivot(on="half", index="nfl_id", values=f).drop_nulls().sort("nfl_id")   # fixed order: reproducible bootstrap
            if w.height < MIN_PAIRS or "1" not in w.columns:
                r[name] = None
                continue
            a, b = w["0"].to_numpy().astype(float), w["1"].to_numpy().astype(float)
            r[name] = dict(n=w.height, rho=round(rho(a, b), 3), sb=round(sb(rho(a, b)), 3), sb_ci=boot_sb(a, b, rng))
        out["features"][f] = r
    return out


def retest(cuts: pl.DataFrame) -> dict:
    """First-two-attempt retest of the trace-level cut features (3b definition), raw and day-demeaned (3c)."""
    tv = cuts.group_by("nfl_id", "attempt").agg(*[pl.col(f).mean() for f in CUT], pl.col("day").first())
    two = (tv.sort("nfl_id", "attempt").group_by("nfl_id", maintain_order=True).head(2)
             .with_columns(pl.int_range(pl.len()).over("nfl_id").alias("k")))
    out = {}
    for f in CUT:
        r = {}
        for name, t in (("raw", two), ("day_demeaned", demean(two.drop_nulls(f), [f]))):
            w = t.pivot(on="k", index="nfl_id", values=f).drop_nulls().sort("nfl_id")
            r[name] = (dict(n=w.height, rho=round(rho(w["0"].to_numpy(), w["1"].to_numpy()), 3))
                       if "1" in w.columns and w.height >= MIN_PAIRS else None)
        out[f] = r
    return out


def cut_index_profile(cuts: pl.DataFrame) -> dict:
    """Post hoc, descriptive, aggregates only (DECISIONS 2026-10-29): for the cell's first attempt with >= 2 cuts,
    the distribution of cut counts and the mean of each feature by cut index."""
    c = cuts.drop_nulls("k")
    n = c.group_by("nfl_id", "attempt").agg(pl.len().alias("n"))
    first = n.filter(pl.col("n") >= 2).sort("nfl_id", "attempt").group_by("nfl_id").first()
    if first.height == 0:
        return dict(prospects=0)
    c = c.join(first.select("nfl_id", "attempt", "n"), on=["nfl_id", "attempt"])
    counts = first["n"].value_counts().sort("n")
    return dict(prospects=first.height, cut_count_distribution={int(a): int(b) for a, b in counts.iter_rows()},
                share_odd_cut_count=round(float((first["n"] % 2 == 1).mean()), 3),
                mean_by_cut_index=_by_index(c))


def _by_index(c: pl.DataFrame) -> dict:
    g = (c.filter(pl.col("k") < 6).group_by("k").agg(pl.len().alias("n"), *[pl.col(f).mean() for f in CUT]).sort("k"))
    return {int(r["k"]) + 1: dict(n=int(r["n"]), **{f: round(float(r[f]), 3) for f in CUT}) for r in g.iter_rows(named=True)}


def main_cut_index() -> None:
    sealed = list(sealed_ids())
    pos = io.combine_results().filter(~pl.col("nfl_id").is_in(sealed)).select("nfl_id", "combine_position")
    drills = [d for _, d in PRIMARY]
    T = io.combine_tracking().filter(pl.col("drill_name").is_in(drills) & ~pl.col("nfl_id").is_in(sealed)).join(pos, on="nfl_id")
    T = T.filter(pl.struct("combine_position", "drill_name").is_in([dict(combine_position=p, drill_name=d) for p, d in PRIMARY]))
    meta = T.select("event_id", "combine_position", "drill_name").unique()
    parts = T.partition_by("event_id")
    del T
    cuts = pl.concat(Parallel(n_jobs=14)(delayed(traces)(pl.concat(parts[i::14])) for i in range(14))).join(meta, on="event_id")
    res = {f"{p}|{d}": cut_index_profile(cuts.filter((pl.col("combine_position") == p) & (pl.col("drill_name") == d)))
           for p, d in PRIMARY}
    (OUT / "split_half_cutindex.json").write_text(json.dumps(
        dict(note="POST HOC, descriptive, aggregates only (DECISIONS 2026-10-29).", cells=res), indent=2))
    print(json.dumps(res, indent=1))


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(io.config()["seed"])
    sealed = list(sealed_ids())
    cells = PRIMARY + CALIB
    pos = io.combine_results().filter(~pl.col("nfl_id").is_in(sealed)).select("nfl_id", "combine_position")
    T = (io.combine_tracking().filter(pl.col("drill_name").is_in([d for _, d in cells]) & ~pl.col("nfl_id").is_in(sealed))
           .join(pos, on="nfl_id"))
    T = T.filter(pl.struct("combine_position", "drill_name").is_in(
        [dict(combine_position=p, drill_name=d) for p, d in cells]))
    parts = T.partition_by("event_id")
    meta = T.select("event_id", "combine_position", "drill_name").unique()
    del T
    chunks = [pl.concat(parts[i::14]) for i in range(14)]
    cuts = pl.concat(Parallel(n_jobs=14)(delayed(traces)(ch) for ch in chunks)).join(meta, on="event_id")
    assert not set(sealed) & set(cuts["nfl_id"].to_list())
    ov = json.loads((OUT / "reliability_overlap.json").read_text())["cells"]
    res = dict(note="EXPLORATORY Study 3d (DECISIONS 2026-10-29). Descriptive; no outcomes used.",
               excluded_sealed_test=len(sealed), primary={}, calibration={})
    for group, lst in (("primary", PRIMARY), ("calibration", CALIB)):
        for p, d in lst:
            c = cuts.filter((pl.col("combine_position") == p) & (pl.col("drill_name") == d))
            key = f"{p}|{d}"
            r = split_half(c, rng)
            for f, v in r["features"].items():
                o = ov.get(key, {}).get("features", {}).get(f, {})
                v["overlap"], v["overlap_with"] = o.get("overlap"), o.get("overlap_with")
                dd = v["day_demeaned"]
                if dd is not None:
                    v["consistent"] = bool(dd["sb"] >= CONSISTENT and dd["sb_ci"][0] >= CI_LOW)
                    v["new"] = None if v["overlap"] is None else bool(v["overlap"] < NEW)
                    v["consistent_and_new"] = bool(v["consistent"] and v["new"])
            if group == "calibration":
                rt = retest(c)
                for f in CUT:
                    r["features"][f]["retest"] = rt[f]
            res[group][key] = r
    prim = [(k, f, v) for k, r in res["primary"].items() for f, v in r["features"].items()]
    testable = [(k, f, v) for k, f, v in prim if v["day_demeaned"] is not None]
    res["summary"] = dict(
        primary_cell_features=len(prim), testable=len(testable),
        cells_testable=sorted({k for k, _, _ in testable}),
        consistent=[f"{k}|{f}" for k, f, v in testable if v["consistent"]],
        consistent_and_new=[f"{k}|{f}" for k, f, v in testable if v["consistent_and_new"]],
        explanation_extends_to=sorted({k for k, _, _ in testable} - {k for k, f, v in testable if v["consistent_and_new"]}),
    )
    # like with like: day-demeaned split-half minus day-demeaned retest (raw minus raw also reported)
    cal = [v for r in res["calibration"].values() for v in r["features"].values()]
    gaps = [v["day_demeaned"]["sb"] - v["retest"]["day_demeaned"]["rho"] for v in cal
            if v["day_demeaned"] and v["retest"]["day_demeaned"]]
    res["summary"]["calibration_split_minus_retest_raw"] = [round(v["raw"]["sb"] - v["retest"]["raw"]["rho"], 3)
                                                            for v in cal if v["raw"] and v["retest"]["raw"]]
    res["summary"]["calibration_split_minus_retest"] = [round(g, 3) for g in gaps]
    res["summary"]["calibration_most_gaps_over_0.30"] = bool(gaps) and sum(g > 0.30 for g in gaps) > len(gaps) / 2
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "split_half.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    import sys
    main_cut_index() if "--cut-index" in sys.argv else main()
