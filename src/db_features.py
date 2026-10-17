"""Study 2 (DB), Phase 3: tracking features with the Study 1 code and thresholds (PREREG_DB Section 6).

Writes data/interim/db/features.parquet, results/db/features_*.{json,csv}, and QA plots in figures/qa_db/
(gitignored: they show raw traces). One random trace per drill, so every drill's family assignment can be checked.

Run: uv run python -m src.db_features
"""
import json
from dataclasses import replace

import numpy as np
import polars as pl

from src import io
from src.db_outcomes import OUT_DIR
from src.features import MIN_FRAMES, Params, family_of, load_traces, per_player, per_trace
from src.qa_plots import plot_trace

GROUP = "DB"
START = ["FORTY_YARD_DASH", "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION", "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"]
# Backpedal drills left this family at QA (DECISIONS 2026-10-17): their turns are rounded hip turns with no cut.
COD = ["W_DRILL", "BOX_DRILL", "TERYL_AUSTIN_DRILL_1", "TERYL_AUSTIN_DRILL_2"]
COD_PREREG = ["BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION", "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"] + COD
DRILLS = sorted(set(START + COD + ["GAUNTLET_DRILL"]))
FEATURES = OUT_DIR / "features.parquet"
RES = io.ROOT / "results" / "db"
QA = io.ROOT / "figures" / "qa_db"


def build(T: pl.DataFrame, p: Params = Params()) -> tuple[pl.DataFrame, pl.DataFrame]:
    tr = per_trace(T, p)
    return tr, per_player(tr, START, COD, DRILLS)


def qa(T: pl.DataFrame) -> list[str]:
    QA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(io.config()["seed"])
    events = T.select("event_id", "drill_name").unique().sort("event_id")
    out = []
    for i, d in enumerate(DRILLS):
        evs = events.filter(pl.col("drill_name") == d)["event_id"].to_list()
        ev = evs[rng.integers(len(evs))]
        path = QA / f"qa_{i + 1}_{d.lower()}.png"
        plot_trace(T.filter(pl.col("event_id") == ev).sort("time"), path, START, COD)
        out.append(path.name)
    return out


def main() -> None:
    T = load_traces(GROUP, DRILLS)
    tr, wide = build(T)
    wide.write_parquet(FEATURES)
    tr.write_parquet(OUT_DIR / "features_per_trace.parquet")
    feats = [c for c in wide.columns if c != "nfl_id"]
    coverage = pl.DataFrame(dict(feature=feats, family=[family_of(c) for c in feats],
                                 non_null=[int(wide[c].is_not_null().sum()) for c in feats]))
    RES.mkdir(parents=True, exist_ok=True)
    coverage.write_csv(RES / "features_coverage.csv")
    eligible = pl.read_parquet(OUT_DIR / "prospects.parquet")["nfl_id"].to_list()
    counts = dict(
        db_prospects=io.combine_results().filter(pl.col("combine_position") == GROUP).height,
        prospects_with_any_trace=wide.height, eligible_with_any_trace=wide.filter(pl.col("nfl_id").is_in(eligible)).height,
        traces=tr.height, short_traces=int((tr["frames"] < MIN_FRAMES).sum()),
        traces_by_drill=dict(tr.group_by("drill_name").len().sort("drill_name").iter_rows()),
        cuts_by_drill={d: dict(median=float(g["n_cuts"].median()), share_zero=round(float((g["n_cuts"] == 0).mean()), 3))
                       for (d,), g in tr.filter(pl.col("drill_name").is_in(COD_PREREG)).group_by("drill_name")},
        t_5yd_undefined_by_drill={d: int(g["t_5yd"].is_null().sum() + g["t_5yd"].is_nan().sum())
                                  for (d,), g in tr.filter(pl.col("drill_name").is_in(START)).group_by("drill_name")},
        n_features=len(feats), features_by_family=dict(coverage.group_by("family").len().sort("family").iter_rows()),
        eligible_missing_by_drill={d: len(eligible) - wide.filter(pl.col("nfl_id").is_in(eligible))
                                   .select(pl.col(f"{c}").is_not_null().sum()).item()
                                   for d, c in [(d, next(c for c in feats if c.startswith(
                                       __import__("src.features", fromlist=["SHORT"]).SHORT[d] + "__"))) for d in DRILLS]},
    )
    sens = []
    for name in ["onset_speed", "cut_angle", "cut_window", "cut_min_disp"]:
        for m in (0.5, 1.5):
            _, alt = build(T, replace(Params(), **{name: getattr(Params(), name) * m}))
            j = wide.join(alt, on="nfl_id", suffix="_alt")
            for c in feats:
                a, b = j[c].to_numpy(), j[f"{c}_alt"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                rho = (float(pl.DataFrame(dict(a=a[ok], b=b[ok])).select(pl.corr("a", "b", method="spearman")).item())
                       if ok.sum() > 10 else None)
                sens.append(dict(param=name, mult=m, feature=c, family=family_of(c), n=int(ok.sum()), spearman=rho))
    sens = pl.DataFrame(sens)
    sens.write_csv(RES / "features_sensitivity.csv")
    g = sens.group_by("param", "mult")
    counts["sensitivity_min_spearman_by_param"] = {f"{r['param']}x{r['mult']}": r["v"] for r in
        g.agg(pl.col("spearman").min().round(3).alias("v")).sort("param", "mult").to_dicts()}
    counts["sensitivity_median_spearman_by_param"] = {f"{r['param']}x{r['mult']}": r["v"] for r in
        g.agg(pl.col("spearman").median().round(3).alias("v")).sort("param", "mult").to_dicts()}
    counts["qa_plots"] = qa(T)
    (RES / "features_summary.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
