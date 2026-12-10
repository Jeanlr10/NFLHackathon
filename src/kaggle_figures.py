"""Generate football-native, broadcast-style visuals for the Kaggle BDB 2027 writeup.

Outputs (under figures/):
  - fig_k1_drill_physics.png : Dark-turf schematic of an anonymized 10 Hz DL agility trace
                               with Start, Cut (>45 deg), Braking, and Exit Accel annotated.
  - fig_k2_scorecard.png     : Scout-friendly summary of the 87 repeatable drill-feature pairs
                               (Noise vs. Stopwatch Copy vs. Setup Drift) + short_shuttle win.

Run: uv run python -m src.kaggle_figures
"""
import json

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import polars as pl

from src import io

CUT_DEG = 45.0
ONSET_SPEED = 0.5
STOP_SPEED = 1.5

FIG_DIR = io.ROOT / "figures"
TURF = "#163020"
TURF_LIGHT = "#1d3d29"
LINE = "#d8e4dc"
GOLD = "#f4b942"
CYAN = "#4cc9f0"
CORAL = "#ef476f"
MINT = "#06d6a0"
SLATE = "#94a3b8"


def make_k1_drill_physics() -> None:
    """Plot a representative anonymized DL Four-Bag Agility trace on dark turf."""
    T = io.combine_tracking()
    # Pick a median-length DL FOUR_BAG_AGILITY_DRILL trace (no player ID shown)
    sub = T.filter(pl.col("drill_name") == "FOUR_BAG_AGILITY_DRILL")
    lens = sub.group_by("event_id").len().sort("len")
    mid_ev = lens["event_id"][lens.height // 2]
    g = sub.filter(pl.col("event_id") == mid_ev).sort("time")

    x = g["x"].to_numpy().astype(float)
    y = g["y"].to_numpy().astype(float)
    s = g["s"].to_numpy().astype(float)
    a = g["a"].to_numpy().astype(float)
    t = np.arange(len(x)) * 0.1

    # Center coordinates around start so no raw field location is leaked
    x = x - x[0]
    y = y - y[0]

    # Compute heading changes for cuts (>45 deg while moving > 1.5 yd/s)
    vx, vy = np.gradient(x), np.gradient(y)
    spd = np.hypot(vx, vy)
    ang = np.degrees(np.arctan2(vy, vx))
    d_ang = np.abs((np.diff(ang) + 180) % 360 - 180)
    cuts = np.where((d_ang > CUT_DEG) & (s[:-1] > STOP_SPEED))[0]

    onset_idx = int(np.flatnonzero(s >= ONSET_SPEED)[0]) if np.any(s >= ONSET_SPEED) else 0
    peak_s_idx = int(np.argmax(s))
    peak_a_idx = int(np.argmax(a))

    fig = plt.figure(figsize=(11, 4.8), dpi=180, facecolor="#0f172a")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22)

    # Panel A: Turf path
    ax1 = fig.add_subplot(gs[0, 0], facecolor=TURF)
    ax1.set_title("10 Hz Position Trace: Four-Bag Agility (Anonymized)", color="white", fontsize=11.5, fontweight="bold", pad=10)
    # Subtle yard grid
    for gx in np.arange(-10, 20, 2):
        ax1.axvline(gx, color=TURF_LIGHT, lw=0.8, zorder=0)
    for gy in np.arange(-10, 20, 2):
        ax1.axhline(gy, color=TURF_LIGHT, lw=0.8, zorder=0)

    sc = ax1.scatter(x, y, c=s, cmap="YlOrRd", s=42, zorder=3, edgecolors="none")
    ax1.plot(x, y, color="white", alpha=0.45, lw=1.2, zorder=2)
    ax1.scatter([x[onset_idx]], [y[onset_idx]], color=MINT, s=110, zorder=5, edgecolors="black", label="Movement onset")
    ax1.scatter([x[peak_s_idx]], [y[peak_s_idx]], color=CYAN, s=110, zorder=5, edgecolors="black", label="Peak speed")
    if len(cuts):
        ax1.scatter(x[cuts], y[cuts], color=CORAL, marker="X", s=120, zorder=6, edgecolors="white", linewidths=0.6, label="Detected cut (>45°)")

    cbar = fig.colorbar(sc, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Speed (yd/s)", color="white", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="white", labelcolor="white", labelsize=8)

    ax1.set_xlabel("Relative X (yards)", color=LINE, fontsize=9.5)
    ax1.set_ylabel("Relative Y (yards)", color=LINE, fontsize=9.5)
    ax1.tick_params(colors=LINE, labelsize=8.5)
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor=SLATE, labelcolor="white", fontsize=8)
    for sp in ax1.spines.values():
        sp.set_color(SLATE)

    # Panel B: Speed & Acceleration profile
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#111827")
    ax2.set_title("Extracted Physics Families Over Time", color="white", fontsize=11.5, fontweight="bold", pad=10)
    ax2.plot(t, s, color=GOLD, lw=2.3, label="Speed s (yd/s)")
    ax2.plot(t, a, color=CYAN, lw=1.8, alpha=0.9, label="Acceleration a (yd/s²)")
    ax2.axvline(t[onset_idx], color=MINT, ls="--", lw=1.2, alpha=0.8)
    ax2.axvspan(t[onset_idx], min(t[-1], t[onset_idx] + 1.0), color=MINT, alpha=0.12, label="Start window (0–1.0 s)")
    for c_i in cuts:
        ax2.axvline(t[c_i], color=CORAL, ls=":", lw=1.3, alpha=0.85)
    if len(cuts):
        ax2.axvline(t[cuts[0]], color=CORAL, ls=":", lw=1.3, alpha=0.85, label="Cut events (>45°)")

    ax2.set_xlabel("Time (seconds)", color=LINE, fontsize=9.5)
    ax2.set_ylabel("Magnitude (yd/s or yd/s²)", color=LINE, fontsize=9.5)
    ax2.tick_params(colors=LINE, labelsize=8.5)
    ax2.grid(color="#1f2937", lw=0.7)
    ax2.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor=SLATE, labelcolor="white", fontsize=8)
    for sp in ax2.spines.values():
        sp.set_color(SLATE)

    fig.suptitle("What 10 Hz Combine Sensors Capture — And How We Turned Traces Into Features", color="white", fontsize=13, fontweight="bold", y=1.03)
    fig.savefig(FIG_DIR / "fig_k1_drill_physics.png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_k2_scorecard() -> None:
    """Scout-friendly breakdown of the 87 repeatable drill-feature pairs + short_shuttle win."""
    rr = json.loads((io.ROOT / "results" / "explore" / "reliability_overlap.json").read_text())
    ms = json.loads((io.ROOT / "results" / "explore" / "methods_sweep.json").read_text())

    counts = rr["class_counts"]
    labels = [
        "Unreliable & New\n(Noise — doesn't repeat)",
        "Reliable & Redundant\n(Copies the stopwatch)",
        "Unreliable & Redundant\n(Noisy stopwatch proxy)",
        "Apparent Reliable & New\n(Collapses within day: Study 3c)",
    ]
    vals = [
        counts["unreliable_new"],
        counts["reliable_redundant"],
        counts["unreliable_redundant"],
        counts["reliable_new"],
    ]
    colors = [CORAL, CYAN, SLATE, GOLD]

    fig = plt.figure(figsize=(11, 4.3), dpi=180, facecolor="#0f172a")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.28)

    # Panel A: 87 feature pairs breakdown
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#111827")
    y_pos = np.arange(len(labels))[::-1]
    bars = ax1.barh(y_pos, vals, color=colors, height=0.58, edgecolor="none")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, color="white", fontsize=9)
    ax1.set_xlabel("Number of Drill–Feature Pairs (of 87 with 2 attempts)", color=LINE, fontsize=9.5)
    ax1.set_title("Audit of Repeatable Features (Study 3b–3c)", color="white", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlim(0, 93)
    ax1.tick_params(colors=LINE, labelsize=8.5)
    ax1.grid(axis="x", color="#1f2937", lw=0.7)
    for bar, v in zip(bars, vals):
        ax1.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v} ({100*v/87:.0f}%)",
                 va="center", color="white", fontweight="bold", fontsize=9)
    for sp in ax1.spines.values():
        sp.set_color(SLATE)

    # Panel B: Where tracking actually helps (short_shuttle imputation) vs NFL outcomes
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#111827")
    ss = ms["larger_n_targets"]["short_shuttle"]
    cats = ["DL First-Step\n(Test)", "DB Break Accel\n(Test)", "Short Shuttle\n(Ridge CV)", "Short Shuttle\n(ExtraTrees CV)"]
    deltas = [-0.185, -0.002, ss["delta_ridge"], ss["delta_extratrees"]]
    d_colors = [CORAL, SLATE, MINT, MINT]
    x_pos = np.arange(len(cats))
    bars2 = ax2.bar(x_pos, deltas, color=d_colors, width=0.55)
    ax2.axhline(0, color="white", lw=1.0, alpha=0.7)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(cats, color="white", fontsize=8)
    ax2.set_ylabel("ΔR² Added by Position-Drill Tracking", color=LINE, fontsize=9.5)
    ax2.set_title("NFL Prediction vs. Missing-Drill Imputation", color="white", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(-0.22, 0.065)
    ax2.tick_params(colors=LINE, labelsize=8.5)
    ax2.grid(axis="y", color="#1f2937", lw=0.7)
    for bar, v in zip(bars2, deltas):
        offset = 0.008 if v >= 0 else -0.018
        ax2.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.3f}",
                 ha="center", color="white", fontweight="bold", fontsize=8.5)
    for sp in ax2.spines.values():
        sp.set_color(SLATE)

    fig.suptitle("Why Combine Tracking Fails on NFL Outcomes — And Where It Adds Modest Value", color="white", fontsize=13, fontweight="bold", y=1.04)
    fig.savefig(FIG_DIR / "fig_k2_scorecard.png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_k1_drill_replay_gif() -> None:
    """Create a real-time 10 Hz (10 fps) animated GIF of an anonymized Four-Bag Agility trace."""
    T = io.combine_tracking()
    sub = T.filter(pl.col("drill_name") == "FOUR_BAG_AGILITY_DRILL")
    lens = sub.group_by("event_id").len().sort("len")
    mid_ev = lens["event_id"][lens.height // 2]
    g = sub.filter(pl.col("event_id") == mid_ev).sort("time")

    x = g["x"].to_numpy().astype(float); x -= x[0]
    y = g["y"].to_numpy().astype(float); y -= y[0]
    s = g["s"].to_numpy().astype(float)
    a = g["a"].to_numpy().astype(float)
    t = np.arange(len(x)) * 0.1

    vx, vy = np.gradient(x), np.gradient(y)
    ang = np.degrees(np.arctan2(vy, vx))
    d_ang = np.abs((np.diff(ang) + 180) % 360 - 180)
    cuts = np.where((d_ang > CUT_DEG) & (s[:-1] > STOP_SPEED))[0]
    onset_idx = int(np.flatnonzero(s >= ONSET_SPEED)[0]) if np.any(s >= ONSET_SPEED) else 0

    fig = plt.figure(figsize=(10.2, 4.4), dpi=110, facecolor="#0f172a")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.0], wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0], facecolor=TURF)
    ax1.set_title("Real-Time 10 Hz Drill Replay (Anonymized)", color="white", fontsize=11, fontweight="bold", pad=8)
    for gx in np.arange(-6, 12, 2):
        ax1.axvline(gx, color=TURF_LIGHT, lw=0.7, zorder=0)
    for gy in np.arange(-6, 18, 2):
        ax1.axhline(gy, color=TURF_LIGHT, lw=0.7, zorder=0)
    ax1.set_xlim(x.min() - 1.5, x.max() + 1.5)
    ax1.set_ylim(y.min() - 1.5, y.max() + 1.5)
    ax1.set_xlabel("Relative X (yards)", color=LINE, fontsize=9)
    ax1.set_ylabel("Relative Y (yards)", color=LINE, fontsize=9)
    ax1.tick_params(colors=LINE, labelsize=8)
    ax1.set_aspect("equal")
    for sp in ax1.spines.values():
        sp.set_color(SLATE)

    trail_line, = ax1.plot([], [], color=GOLD, lw=2.2, alpha=0.85, zorder=3)
    head_dot = ax1.scatter([], [], color=MINT, s=95, edgecolors="white", linewidths=1.2, zorder=5)
    cut_pts = ax1.scatter([], [], color=CORAL, marker="X", s=110, edgecolors="white", linewidths=0.6, zorder=6, label="Cut (>45°)")
    time_txt = ax1.text(0.03, 0.94, "", transform=ax1.transAxes, color="white", fontsize=9.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", edgecolor=SLATE, alpha=0.85))
    ax1.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor=SLATE, labelcolor="white", fontsize=8)

    ax2 = fig.add_subplot(gs[0, 1], facecolor="#111827")
    ax2.set_title("Live Speed & Acceleration", color="white", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlim(0, t[-1] + 0.2)
    ax2.set_ylim(min(0, a.min()) - 0.3, max(s.max(), a.max()) + 0.5)
    ax2.set_xlabel("Time (seconds)", color=LINE, fontsize=9)
    ax2.set_ylabel("Magnitude (yd/s or yd/s²)", color=LINE, fontsize=9)
    ax2.tick_params(colors=LINE, labelsize=8)
    ax2.grid(color="#1f2937", lw=0.7)
    for sp in ax2.spines.values():
        sp.set_color(SLATE)

    ax2.axvspan(t[onset_idx], min(t[-1], t[onset_idx] + 1.0), color=MINT, alpha=0.12, label="Start (0–1 s)")
    s_line, = ax2.plot([], [], color=GOLD, lw=2.3, label="Speed (yd/s)")
    a_line, = ax2.plot([], [], color=CYAN, lw=1.8, alpha=0.9, label="Accel (yd/s²)")
    ax2.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor=SLATE, labelcolor="white", fontsize=8)

    # Hold final frame briefly by repeating last index
    frames = list(range(len(x))) + [len(x) - 1] * 10

    def update(i: int):
        trail_line.set_data(x[:i + 1], y[:i + 1])
        head_dot.set_offsets([[x[i], y[i]]])
        seen_cuts = cuts[cuts <= i]
        if len(seen_cuts):
            cut_pts.set_offsets(np.column_stack([x[seen_cuts], y[seen_cuts]]))
        else:
            cut_pts.set_offsets(np.empty((0, 2)))
        time_txt.set_text(f"t = {t[i]:.1f} s  |  s = {s[i]:.1f} yd/s")
        s_line.set_data(t[:i + 1], s[:i + 1])
        a_line.set_data(t[:i + 1], a[:i + 1])
        return trail_line, head_dot, cut_pts, time_txt, s_line, a_line

    anim = FuncAnimation(fig, update, frames=frames, interval=100, blit=False)
    anim.save(FIG_DIR / "fig_k1_drill_replay.gif", writer=PillowWriter(fps=10))
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_k1_drill_physics()
    make_k2_scorecard()
    make_k1_drill_replay_gif()
    print("Wrote fig_k1_drill_physics.png, fig_k2_scorecard.png, and fig_k1_drill_replay.gif")


if __name__ == "__main__":
    main()
