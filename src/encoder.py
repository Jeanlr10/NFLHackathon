"""Self-supervised trace encoder (PREREG "Self-supervised trace encoder", feature set B+E).

A small 1D-CNN autoencoder learns to reconstruct Combine drill traces. It never sees an outcome.
Training traces: every position's PLAYER traces, except those of the test-set DL prospects.
Per trace: translate to start at the origin, rotate so the initial heading is +x, resample to L frames.
Channels: x, y (yd), s (yd/s), a (yd/s^2), sin and cos of the travel direction, log duration (constant).
Player embedding: mean of the trace embeddings over that player's DL drill traces (src.features.ALL_DRILLS).
The PCA to 8 dimensions is fit later, inside each training fold (src.models, feature set B+E).

Run: uv run python -m src.encoder   (writes data/interim/embeddings.parquet and results/encoder_summary.json)
"""
import json
import time

import numpy as np
import polars as pl

from src import io
from src.features import MIN_FRAMES
from src.study import STUDIES, STUDY

L = 64                 # resampled length (frames)
EMB = 16               # embedding size per trace
HEADING_DISP = 0.5     # yd of displacement that defines the initial heading
EPOCHS, BATCH, LR = 80, 64, 1e-3
MONITOR_SHARE = 0.1    # traces held out to monitor reconstruction loss (no outcomes involved)
EMB_PATH = STUDY.embeddings


def normalize_trace(x: np.ndarray, y: np.ndarray, s: np.ndarray, a: np.ndarray, length: int = L) -> np.ndarray:
    """(7, length) array: translated, rotated to initial heading +x, resampled on normalized time."""
    x, y = x - x[0], y - y[0]
    d = np.hypot(x, y)
    k = np.flatnonzero(d >= HEADING_DISP)
    k = int(k[0]) if len(k) else len(x) - 1
    th = np.arctan2(y[k], x[k]) if d[k] > 0 else 0.0
    c, si = np.cos(-th), np.sin(-th)
    xr, yr = c * x - si * y, si * x + c * y
    vx, vy = np.gradient(xr), np.gradient(yr)
    h = np.arctan2(vy, vx)
    still = np.hypot(vx, vy) < 1e-3                     # direction undefined when not moving: carry forward
    for i in np.flatnonzero(still):
        h[i] = h[i - 1] if i > 0 else 0.0
    t_old = np.linspace(0, 1, len(x))
    t_new = np.linspace(0, 1, length)
    ch = [xr, yr, s, a, np.sin(h), np.cos(h)]
    out = [np.interp(t_new, t_old, v) for v in ch]
    out.append(np.full(length, np.log(len(x) * 0.1)))
    return np.stack(out).astype(np.float32)


def build_arrays(test_ids: set[int]) -> tuple[np.ndarray, pl.DataFrame]:
    T = io.combine_tracking()
    rows, arrs = [], []
    for (ev,), g in T.group_by("event_id", maintain_order=True):
        if g.height < MIN_FRAMES:
            continue
        nid = int(g["nfl_id"][0])
        arrs.append(normalize_trace(*(g[c].to_numpy().astype(float) for c in ("x", "y", "s", "a"))))
        rows.append(dict(event_id=ev, nfl_id=nid, drill_name=g["drill_name"][0], is_test=nid in test_ids))
    return np.stack(arrs), pl.DataFrame(rows)


def make_model():
    import torch.nn as nn

    class AE(nn.Module):
        def __init__(self, c=7, emb=EMB):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv1d(c, 32, 5, stride=2, padding=2), nn.GELU(),
                nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.GELU(),
                nn.Conv1d(64, 64, 5, stride=2, padding=2), nn.GELU(),
                nn.Flatten(), nn.Linear(64 * (L // 8), emb))
            self.dec_in = nn.Linear(emb, 64 * (L // 8))
            self.dec = nn.Sequential(
                nn.ConvTranspose1d(64, 64, 4, stride=2, padding=1), nn.GELU(),
                nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1), nn.GELU(),
                nn.ConvTranspose1d(32, c, 4, stride=2, padding=1))

        def forward(self, x):
            z = self.enc(x)
            return self.dec(self.dec_in(z).view(-1, 64, L // 8)), z

    return AE()


def train(X: np.ndarray, seed: int) -> tuple[object, dict]:
    import torch
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_mon = int(len(X) * MONITOR_SHARE)
    mon, fit = idx[:n_mon], idx[n_mon:]
    Xt = torch.from_numpy(X)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    hist = []
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(fit)
        tot = 0.0
        for b in range(0, len(perm), BATCH):
            xb = Xt[perm[b:b + BATCH]]
            rec, _ = model(xb)
            loss = torch.mean((rec - xb) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(xb)
        model.eval()
        with torch.no_grad():
            m = float(torch.mean((model(Xt[mon])[0] - Xt[mon]) ** 2))
        hist.append(dict(epoch=ep + 1, train_mse=round(tot / len(fit), 5), monitor_mse=round(m, 5)))
    return model, dict(fit_traces=len(fit), monitor_traces=n_mon, history=hist)


def main() -> None:
    import torch
    t0 = time.time()
    seed = io.config()["seed"]
    p = pl.read_parquet(STUDY.prospects)
    # Study 1 excluded its own test prospects. Study 2 excludes both studies' test prospects (PREREG_DB Section 7).
    held = [STUDY] if STUDY.name == "dl" else [STUDIES[k]() for k in STUDIES]
    test_ids = set()
    for st in held:
        test_ids |= set(pl.read_parquet(st.prospects).filter(pl.col("split") == "test")["nfl_id"].to_list())
    X, meta = build_arrays(test_ids)
    train_mask = ~meta["is_test"].to_numpy()
    mu = X[train_mask].mean(axis=(0, 2), keepdims=True)          # channel scaling from encoder-training traces
    sd = X[train_mask].std(axis=(0, 2), keepdims=True) + 1e-6
    Xs = ((X - mu) / sd).astype(np.float32)
    model, info = train(Xs[train_mask], seed)
    model.eval()
    with torch.no_grad():
        Z = model.enc(torch.from_numpy(Xs)).numpy()
    tr = meta.with_columns([pl.Series(f"e{j}", Z[:, j]) for j in range(EMB)])
    dl_ids = p["nfl_id"].to_list()
    emb = (tr.filter(pl.col("nfl_id").is_in(dl_ids) & pl.col("drill_name").is_in(list(STUDY.drills)))
             .group_by("nfl_id").agg([pl.col(f"e{j}").mean() for j in range(EMB)]).sort("nfl_id"))
    emb.write_parquet(EMB_PATH)
    summary = dict(
        traces_total=int(len(X)), traces_encoder_training=int(train_mask.sum()),
        traces_excluded_test=int((~train_mask).sum()), excluded_test_prospects=len(test_ids),
        positions=dict(io.combine_results().select("nfl_id", "combine_position")
                         .join(meta.filter(~pl.col("is_test")).select("nfl_id").unique(), on="nfl_id")
                         .group_by("combine_position").len().sort("combine_position").iter_rows()),
        length=L, embedding=EMB, epochs=EPOCHS, batch=BATCH, lr=LR, seed=seed,
        fit_traces=info["fit_traces"], monitor_traces=info["monitor_traces"],
        final=info["history"][-1], best_monitor=min(info["history"], key=lambda h: h["monitor_mse"]),
        history_every_10=[h for h in info["history"] if h["epoch"] % 10 == 0],
        prospects_with_embedding=emb.height,
        runtime_s=round(time.time() - t0, 1),
    )
    (STUDY.results / "encoder_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
