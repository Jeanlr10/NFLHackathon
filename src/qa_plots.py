"""QA plots for Phase 3: random drill traces with computed features drawn on them. Writes figures/qa/.

Run: uv run python -m src.qa_plots
"""
import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import io  # noqa: E402
from src.features import ALL_DRILLS, COD_DRILLS, DT, START_DRILLS, Params, find_cuts, load_traces, trace_features  # noqa: E402

N = 5
OUT = io.ROOT / "figures" / "qa"


def plot_trace(g: pl.DataFrame, path, start_drills=START_DRILLS, cod_drills=COD_DRILLS) -> None:
    x, y, s = g["x"].to_numpy(), g["y"].to_numpy(), g["s"].to_numpy()
    p = Params()
    f = trace_features(x, y, s, p)
    cuts = find_cuts(x, y, s, p)
    t = np.arange(len(s)) * DT
    ds = np.gradient(s, DT)
    on = int(np.flatnonzero(s > p.onset_speed)[0]) if (s > p.onset_speed).any() else 0
    disp = np.hypot(x - x[on], y - y[on])
    drill = g["drill_name"][0]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1, 1.4]))
    sc = a1.scatter(x, y, c=s, s=12, cmap="viridis")
    fig.colorbar(sc, ax=a1, label="speed (yd/s)")
    a1.plot(x[on], y[on], "r*", ms=14, label="onset")
    for d, mk in [(2, "s"), (5, "D")]:
        hit = np.flatnonzero(disp[on:] >= d)
        if len(hit) and drill in start_drills:
            a1.plot(x[on + hit[0]], y[on + hit[0]], mk, mfc="none", mec="k", ms=10, label=f"{d} yd")
    a1.plot(x[cuts], y[cuts], "x", color="crimson", ms=12, mew=2.5, label="cut")
    a1.plot([x[0], x[-1]], [y[0], y[-1]], "k--", lw=0.8, label="straight line")
    a1.set_aspect("equal", adjustable="datalim")
    if np.ptp(y) < 4:  # straight-line drills: keep the strip readable
        a1.set_ylim(y.mean() - 4, y.mean() + 4)
    a1.set_xlabel("x (yd)"); a1.set_ylabel("y (yd)"); a1.legend(fontsize=7, loc="best")
    a1.set_title(f"{drill}\nattempt {g['attempt'][0]}", fontsize=9)

    a2.plot(t, s, label="speed s (yd/s)")
    a2.plot(t, ds, label="ds/dt (yd/s²)", alpha=0.8)
    a2.axhline(0, color="gray", lw=0.5)
    w = round(p.start_window / DT)
    if drill in start_drills:
        a2.axvspan(t[on], t[min(on + w, len(t) - 1)], color="orange", alpha=0.15, label="start window")
    for c in cuts:
        a2.axvline(t[c], color="crimson", ls=":", lw=1.2)
    a2.plot(t[np.argmin(ds)], ds.min(), "v", color="purple", ms=9, label="peak decel")
    a2.set_xlabel("time (s)"); a2.legend(fontsize=7, loc="upper left")
    shown = {k: v for k, v in f.items() if np.isfinite(v)}
    if drill not in start_drills:
        shown = {k: v for k, v in shown.items() if k not in ("start_accel", "t_2yd", "t_5yd")}
    if drill not in cod_drills:
        shown = {k: v for k, v in shown.items() if not k.startswith("cut_") and k not in ("n_cuts", "peak_decel")}
    a2.text(1.01, 1.0, "\n".join(f"{k} = {v:.2f}" for k, v in shown.items()), transform=a2.transAxes,
            va="top", fontsize=8, family="monospace")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    T = load_traces()
    rng = np.random.default_rng(io.config()["seed"])
    events = T.select("event_id", "drill_name").unique().sort("event_id")
    # one random trace from each of 5 different drills, so every feature family is shown
    drills = rng.choice(ALL_DRILLS, size=N, replace=False)
    for i, d in enumerate(drills):
        evs = events.filter(pl.col("drill_name") == d)["event_id"].to_list()
        ev = evs[rng.integers(len(evs))]
        plot_trace(T.filter(pl.col("event_id") == ev).sort("time"), OUT / f"qa_{i + 1}_{d.lower()}.png")
    print("wrote", sorted(p.name for p in OUT.glob("qa_*.png")))


if __name__ == "__main__":
    main()
