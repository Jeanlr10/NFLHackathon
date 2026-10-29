"""Exploratory Study 3b: reliability vs overlap for every drill and position (DECISIONS 2026-10-17; descriptive).

For each (Combine position, drill) with >= 30 tracked prospects, and each of the ten Study 1 trace features:
  retest   Spearman between a prospect's first two attempts (>= 30 pairs), with a 1,000-draw bootstrap CI
  overlap  largest |Spearman| of the player value with a stopwatch or size measure (>= 20 prospects each)
No outcome is used. Excludes the 33 sealed test prospects of Studies 1 and 2.

Run: uv run python -m src.explore_rr   (writes results/explore/reliability_overlap.json)
"""
import json
import time

import numpy as np
import polars as pl
from joblib import Parallel, delayed

from src import io
from src.explore import OUT, sealed_ids
from src.features import FAMILY, per_trace

FEATURES = [f for fam in FAMILY.values() for f in fam]
MEASURES = ["forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical", "broad_jump", "bench_reps",
            "combine_height", "combine_weight"]
MIN_CELL, MIN_PAIRS, MIN_MEASURE, N_BOOT = 30, 30, 20, 1000
RELIABLE, NEW, CI_LOW = 0.70, 0.50, 0.50


def rho(a: np.ndarray, b: np.ndarray) -> float:
    ra = pl.Series(a).rank().to_numpy()
    rb = pl.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def player_values(tr: pl.DataFrame, drill: str) -> pl.DataFrame:
    tr = tr.with_columns([pl.col(c).fill_nan(None) for c in FEATURES])
    if drill == "FORTY_YARD_DASH":
        return tr.sort("peak_speed", descending=True, nulls_last=True).group_by("nfl_id").first().select("nfl_id", *FEATURES)
    return tr.group_by("nfl_id").agg([pl.col(c).mean() for c in FEATURES])


def cell(tr: pl.DataFrame, c: pl.DataFrame, rng: np.random.Generator) -> dict:
    # Undefined features are NaN (e.g. no cuts). Turn them into nulls first, so retest pairs drop them
    # (fixed 2026-10-29; before, zero-cut attempts entered the retest as tied extreme ranks).
    tr = tr.with_columns([pl.col(c_).fill_nan(None) for c_ in FEATURES])
    pv = player_values(tr, tr["drill_name"][0]).join(c, on="nfl_id")
    two = (tr.sort("nfl_id", "attempt").group_by("nfl_id", maintain_order=True).head(2)
             .with_columns(pl.int_range(pl.len()).over("nfl_id").alias("k")))
    out = {"n_prospects": pv.height, "n_two_attempts": int(two.filter(pl.col("k") == 1).height), "features": {}}
    for f in FEATURES:
        v = pv.drop_nulls(f)
        if v.height < MIN_CELL:
            continue
        r = {"n": v.height}
        ov = {}
        for m in MEASURES:
            w = v.drop_nulls(m)
            if w.height >= MIN_MEASURE and w[m].n_unique() > 1 and w[f].n_unique() > 1:
                ov[m] = rho(w[f].to_numpy(), w[m].to_numpy())
        if ov:
            top = max(ov, key=lambda k: abs(ov[k]))
            r |= {"overlap": round(abs(ov[top]), 3), "overlap_with": top}
        w2 = two.pivot(on="k", index="nfl_id", values=f).drop_nulls() if out["n_two_attempts"] else None
        if w2 is not None and "1" in w2.columns and w2.height >= MIN_PAIRS:
            a, b = w2["0"].to_numpy().astype(float), w2["1"].to_numpy().astype(float)
            boot = [rho(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(N_BOOT))]
            r |= {"retest": round(rho(a, b), 3), "retest_ci": [round(float(np.nanpercentile(boot, q)), 3) for q in (2.5, 97.5)],
                  "retest_n": len(a)}
        if "retest" in r and "overlap" in r:
            r["class"] = (("reliable" if r["retest"] >= RELIABLE else "unreliable") + "_" +
                          ("new" if r["overlap"] < NEW else "redundant"))
            r["reliable_and_new"] = bool(r["class"] == "reliable_new" and r["retest_ci"][0] >= CI_LOW)
        out["features"][f] = r
    return out


def main() -> None:
    t0 = time.time()
    seed = io.config()["seed"]
    sealed = list(sealed_ids())
    c = io.combine_results().filter(~pl.col("nfl_id").is_in(sealed)).select("nfl_id", "combine_position", *MEASURES)
    full = io.combine_tracking().filter(~pl.col("nfl_id").is_in(sealed))
    T = full.select("nfl_id", "drill_name").unique().join(c.select("nfl_id", "combine_position"), on="nfl_id")
    cnt = T.group_by("combine_position", "drill_name").len().filter(pl.col("len") >= MIN_CELL)
    drills = sorted(cnt["drill_name"].unique().to_list())
    parts = full.filter(pl.col("drill_name").is_in(drills)).partition_by("event_id")
    del full
    chunks = [pl.concat(parts[i::14]) for i in range(14)]
    trs = Parallel(n_jobs=14)(delayed(per_trace)(ch) for ch in chunks)
    trs = pl.concat(trs).filter(~pl.col("nfl_id").is_in(sealed)).join(c.select("nfl_id", "combine_position"), on="nfl_id")
    rng = np.random.default_rng(seed)
    cells = {}
    for pos, drill in sorted(cnt.select("combine_position", "drill_name").iter_rows()):
        tr = trs.filter((pl.col("combine_position") == pos) & (pl.col("drill_name") == drill))
        cells[f"{pos}|{drill}"] = cell(tr, c.filter(pl.col("combine_position") == pos), rng)
    pairs = [(r["retest"], r["overlap"]) for v in cells.values() for r in v["features"].values()
             if "retest" in r and "overlap" in r]
    rn = [dict(cell=k, feature=f, **{x: r[x] for x in ("retest", "retest_ci", "overlap", "overlap_with")})
          for k, v in cells.items() for f, r in v["features"].items() if r.get("reliable_and_new")]
    classes = {}
    for v in cells.values():
        for r in v["features"].values():
            if "class" in r:
                classes[r["class"]] = classes.get(r["class"], 0) + 1
    res = dict(note="EXPLORATORY Study 3b (DECISIONS 2026-10-17). Descriptive; no outcomes used.",
               excluded_sealed_test=len(sealed), n_cells=len(cells),
               cells_with_retest=sum(any("retest" in r for r in v["features"].values()) for v in cells.values()),
               n_pairs_retest_and_overlap=len(pairs), class_counts=classes,
               spearman_retest_vs_overlap=round(rho(*map(np.array, zip(*pairs))), 3) if len(pairs) > 2 else None,
               reliable_and_new=rn,
               generalizes=len(rn) == 0, cells=cells, runtime_s=round(time.time() - t0, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reliability_overlap.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "cells"}, indent=1))


if __name__ == "__main__":
    main()
