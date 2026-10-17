"""Physics features from Combine drill traces (PREREG "Features"; Phase 3).

Per trace, then per player. Families:
  start       acceleration out of the start and time to cover 2 and 5 yd
  cod         cuts (>45 deg change in travel direction within 0.5 s): entry speed, speed kept, exit accel, braking
  efficiency  straight-line distance / path length, peak speed, duration

Run: uv run python -m src.features   (writes data/interim/features.parquet and results/features_*.json/csv)
"""
from dataclasses import dataclass, replace

import numpy as np
import polars as pl
from scipy.signal import find_peaks

from src import io

DT = 0.1  # s, 10 Hz
START_DRILLS = ["FORTY_YARD_DASH", "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION", "PASS_RUSH_DRILL"]
COD_DRILLS = ["FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION", "FOUR_BAG_AGILITY_DRILL", "RUN_THE_HOOP_DRILL",
              "BODY_CONTROL_DRILL", "RUN_AND_CLUB_DRILL"]
ALL_DRILLS = sorted(set(START_DRILLS + COD_DRILLS))
SHORT = {  # short names used in feature columns
    "FORTY_YARD_DASH": "forty", "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION": "wave",
    "FOUR_BAG_AGILITY_DRILL": "bag", "PASS_RUSH_DRILL": "rush", "RUN_AND_CLUB_DRILL": "club",
    "RUN_THE_HOOP_DRILL": "hoop", "BODY_CONTROL_DRILL": "body",
    # Study 2 (DB)
    "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION": "bp45", "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL": "bp90",
    "W_DRILL": "w", "BOX_DRILL": "box", "GAUNTLET_DRILL": "gauntlet", "TERYL_AUSTIN_DRILL_1": "ta1",
    "TERYL_AUSTIN_DRILL_2": "ta2",
}
FAMILY = {"start": ["start_accel", "t_2yd", "t_5yd"],
          "cod": ["peak_decel", "cut_entry_speed", "cut_speed_kept", "cut_exit_accel"],
          "efficiency": ["path_eff", "peak_speed", "duration"]}
MIN_FRAMES = 15  # traces shorter than 1.5 s get no features


@dataclass(frozen=True)
class Params:
    onset_speed: float = 0.3     # yd/s, movement onset
    cut_angle: float = 45.0      # deg, change in travel direction for a cut
    cut_window: float = 0.5      # s, before/after the speed minimum
    cut_min_disp: float = 0.25   # yd moved in each half-window, so near-standstill jitter is not a cut
    start_window: float = 1.0    # s after onset for start acceleration


def _angle(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1, 1))))


def turn_angles(x: np.ndarray, y: np.ndarray, w: int, min_disp: float) -> np.ndarray:
    """Per frame i: angle (deg) between displacement over [i-w, i] and over [i, i+w]; 0 where undefined or
    where either displacement is shorter than min_disp."""
    ang = np.zeros(len(x))
    for i in range(w, len(x) - w):
        before = np.array([x[i] - x[i - w], y[i] - y[i - w]])
        after = np.array([x[i + w] - x[i], y[i + w] - y[i]])
        if np.linalg.norm(before) >= min_disp and np.linalg.norm(after) >= min_disp:
            ang[i] = _angle(before, after)
    return ang


def find_cuts(x: np.ndarray, y: np.ndarray, s: np.ndarray, p: Params = Params()) -> list[int]:
    """Frame indices of cuts: local maxima of the change in travel direction between the p.cut_window before and
    the p.cut_window after, above p.cut_angle, at least one window apart. Works for both braking cuts and
    rounded turns at speed."""
    w = max(1, round(p.cut_window / DT))
    ang = turn_angles(np.asarray(x), np.asarray(y), w, p.cut_min_disp)
    peaks, _ = find_peaks(np.r_[0, ang, 0], height=p.cut_angle, distance=w)
    return [int(i - 1) for i in peaks]


def trace_features(x, y, s, p: Params = Params()) -> dict:
    """Features for one trace (arrays at 10 Hz). Returns NaN where a feature is undefined."""
    x, y, s = map(np.asarray, (x, y, s))
    n = len(s)
    out = {k: np.nan for fam in FAMILY.values() for k in fam} | {"n_cuts": np.nan}  # n_cuts: QA count only
    if n < MIN_FRAMES:
        return out
    ds = np.gradient(s, DT)  # signed tangential acceleration
    moving = np.flatnonzero(s > p.onset_speed)
    on = int(moving[0]) if len(moving) else 0
    disp = np.hypot(x - x[on], y - y[on])
    w = round(p.start_window / DT)
    out["start_accel"] = float(ds[on:on + w + 1].max())
    for d, k in [(2, "t_2yd"), (5, "t_5yd")]:
        hit = np.flatnonzero(disp[on:] >= d)
        out[k] = float(hit[0] * DT) if len(hit) else np.nan
    out["peak_decel"] = float(-ds.min())
    cuts = find_cuts(x, y, s, p)
    out["n_cuts"] = float(len(cuts))
    if cuts:
        cw = max(1, round(p.cut_window / DT))
        entry = np.array([s[max(0, i - cw):i + 1].max() for i in cuts])
        out["cut_entry_speed"] = float(entry.mean())
        low = np.array([s[max(0, i - cw):i + cw + 1].min() for i in cuts])
        out["cut_speed_kept"] = float(np.mean(low / np.maximum(entry, 1e-6)))
        out["cut_exit_accel"] = float(np.mean([ds[i:i + cw + 1].max() for i in cuts]))
    path = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
    out["path_eff"] = float(np.hypot(x[-1] - x[0], y[-1] - y[0]) / path) if path > 0 else np.nan
    out["peak_speed"] = float(s.max())
    out["duration"] = n * DT
    return out


def per_trace(T: pl.DataFrame, p: Params = Params()) -> pl.DataFrame:
    rows = []
    for (ev,), g in T.sort("event_id", "time").group_by("event_id", maintain_order=True):
        f = trace_features(g["x"].to_numpy(), g["y"].to_numpy(), g["s"].to_numpy(), p)
        rows.append(dict(event_id=ev, nfl_id=g["nfl_id"][0], drill_name=g["drill_name"][0],
                         attempt=g["attempt"][0], frames=g.height, **f))
    return pl.DataFrame(rows)


def per_player(tr: pl.DataFrame, start: list[str] = START_DRILLS, cod: list[str] = COD_DRILLS,
               drills: list[str] = ALL_DRILLS) -> pl.DataFrame:
    """Wide table, one row per player. Mean over attempts; the 40 uses the attempt with the highest peak speed.
    Only the family features PREREG assigns to each drill are kept."""
    forty = (tr.filter(pl.col("drill_name") == "FORTY_YARD_DASH").sort("peak_speed", descending=True, nulls_last=True)
               .group_by("nfl_id").first())
    rest = tr.filter(pl.col("drill_name") != "FORTY_YARD_DASH")
    feats = [k for fam in FAMILY.values() for k in fam]
    agg = pl.concat([forty.select("nfl_id", "drill_name", *feats),
                     rest.group_by("nfl_id", "drill_name").agg([pl.col(k).mean() for k in feats])])
    cols = []
    for d in drills:
        keep = list(FAMILY["efficiency"])
        if d in start:
            keep += FAMILY["start"]
        if d in cod:
            keep += FAMILY["cod"]
        cols.append(agg.filter(pl.col("drill_name") == d)
                       .select("nfl_id", *[pl.col(k).alias(f"{SHORT[d]}__{k}") for k in keep]))
    wide = cols[0]
    for c in cols[1:]:
        wide = wide.join(c, on="nfl_id", how="full", coalesce=True)
    return wide.sort("nfl_id")


def family_of(col: str) -> str:
    k = col.split("__", 1)[1]
    return next(f for f, ks in FAMILY.items() if k in ks)


def load_traces(group: str = "DL", drills: list[str] = ALL_DRILLS) -> pl.DataFrame:
    ids = io.combine_results().filter(pl.col("combine_position") == group).select("nfl_id")
    return io.combine_tracking().join(ids, on="nfl_id").filter(pl.col("drill_name").is_in(drills))


def main() -> None:
    import json
    T = load_traces()
    tr = per_trace(T)
    wide = per_player(tr)
    wide.write_parquet(io.ROOT / "data" / "interim" / "features.parquet")
    tr.write_parquet(io.ROOT / "data" / "interim" / "features_per_trace.parquet")

    feats = [c for c in wide.columns if c != "nfl_id"]
    prospects = io.combine_results().filter(pl.col("combine_position") == "DL").height
    coverage = pl.DataFrame(dict(feature=feats, family=[family_of(c) for c in feats],
                                 non_null=[int(wide[c].is_not_null().sum()) for c in feats]))
    counts = dict(
        dl_prospects=prospects, prospects_with_any_trace=wide.height, traces=tr.height,
        short_traces=int((tr["frames"] < MIN_FRAMES).sum()),
        traces_by_drill=dict(tr.group_by("drill_name").len().sort("drill_name").iter_rows()),
        traces_without_cuts_in_cod_drills=int(tr.filter(pl.col("drill_name").is_in(COD_DRILLS) & (pl.col("n_cuts") == 0)).height),
        t_5yd_undefined=int(tr.filter(pl.col("drill_name").is_in(START_DRILLS))["t_5yd"].is_null().sum()
                            + tr.filter(pl.col("drill_name").is_in(START_DRILLS))["t_5yd"].is_nan().sum()),
        n_features=len(feats), features_by_family=dict(coverage.group_by("family").len().iter_rows()),
    )
    coverage.write_csv(io.ROOT / "results" / "features_coverage.csv")

    # Sensitivity: each threshold at x0.5 and x1.5; Spearman of player-level features vs default.
    base = wide
    sens = []
    for name in ["onset_speed", "cut_angle", "cut_window", "cut_min_disp"]:
        for m in (0.5, 1.5):
            p = replace(Params(), **{name: getattr(Params(), name) * m})
            alt = per_player(per_trace(T, p))
            j = base.join(alt, on="nfl_id", suffix="_alt")
            for c in feats:
                a, b = j[c].to_numpy(), j[f"{c}_alt"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                rho = float(pl.DataFrame(dict(a=a[ok], b=b[ok])).select(pl.corr("a", "b", method="spearman")).item()) if ok.sum() > 10 else None
                sens.append(dict(param=name, mult=m, feature=c, family=family_of(c), n=int(ok.sum()), spearman=rho))
    sens = pl.DataFrame(sens)
    sens.write_csv(io.ROOT / "results" / "features_sensitivity.csv")
    counts["sensitivity_min_spearman_by_param"] = {
        f"{r['param']}x{r['mult']}": r["min_rho"] for r in
        sens.group_by("param", "mult").agg(pl.col("spearman").min().round(3).alias("min_rho")).sort("param", "mult").to_dicts()}
    counts["sensitivity_median_spearman_by_param"] = {
        f"{r['param']}x{r['mult']}": r["med"] for r in
        sens.group_by("param", "mult").agg(pl.col("spearman").median().round(3).alias("med")).sort("param", "mult").to_dicts()}
    (io.ROOT / "results" / "features_summary.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
