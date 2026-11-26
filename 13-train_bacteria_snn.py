"""Train a spiking neural network (SNN) to classify bacteria from OECT voltage traces.

Standalone version of the pipeline in PCB_LIF_source.zip:
    CSV trace -> cycle detection (v9) -> segmentation (v2)
              -> level-crossing event raster (v6) -> Conv1D -> LIF -> spike-count readout (v8)
              -> AdamW training loop (v5)

All paths are relative to the folder that contains this script (ROOT).

Expected layout (create it yourself, put your CSV files in it):

    <ROOT>/
    |-- train_bacteria_snn.py
    |-- dataset/
    |   |-- <class_A>/                      <- folder name = class label (any name you like)
    |   |   |-- 26-11_ch2_SA_inject_0_6V.csv  <- bias is read from the file name (0_6V = 0.6 V)
    |   |   |-- 26-11_ch2_SA_inject_0_4V.csv
    |   |   `-- 2026-11-05/...              <- optional sub-folders (date, replicate) are fine
    |   |-- <class_B>/
    |   `-- <class_C>/ ...
    `-- output/                             <- created automatically
        `-- <run_name>/
            |-- model.pt                    <- trained model + everything needed for inference
            |-- config.json, epoch_history.csv, segment_manifest.csv, file_audit.csv
            |-- validation_predictions.csv, validation_confusion.csv, learning_curves.png

Run:   python train_bacteria_snn.py
       python train_bacteria_snn.py --epochs 160 --split file --run-name test1
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks, medfilt
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from torch import nn

# --------------------------------------------------------------------------------------
# Paths (everything hangs off the script's folder; use Path.cwd() instead if you prefer
# the folder you launch from)
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
# DATASET_DIR = ROOT / "dataset"
# OUTPUT_DIR = ROOT / "output"

DATASET_DIR = ROOT / r"PCB_LIF_source\train-spiking"
OUTPUT_DIR = ROOT / r"PCB_LIF_source\output"


# --------------------------------------------------------------------------------------
# Input file conventions
# --------------------------------------------------------------------------------------
# CSV columns. The input current is fixed at 0.5 uA for the whole dataset, so it is neither
# read nor used anywhere (the CSV's "Channel 1 (mA)" and "Channel 3 (mV)" are ignored).
TIME_COLUMN = "Time (s)"
VOLTAGE_COLUMN = "Channel 2 (mV)"
VOLTAGE_SCALE = 1e-3            # file is in mV; everything below works in volts
# Bias is the LAST "<number>V" in the file name; "_" or "." is the decimal mark:
#   26-11_ch2_SA_inject_0_6V.csv -> 0.6 V      sample_0.45V.csv -> 0.45 V
BIAS_RE = re.compile(r"(\d+(?:[._]\d+)?)\s*V", re.I)

# --------------------------------------------------------------------------------------
# Preprocessing constants, identical to the frozen v9 / v2 / v6 settings
# --------------------------------------------------------------------------------------
MIN_PROM_V = 0.03          # a spike must rise >= 30 mV above its neighbouring valleys
MIN_CYCLES = 3             # >= 3 consecutive valid cycles before a trace counts as "firing"
EDGE_FRACTION = 0.10       # ignore the first/last 10 % of a trace (turn-on / turn-off transients)
STEPS = 64                 # time steps of the event raster
THRESHOLDS = np.arange(0.05, 0.85, 0.05)   # 16 voltage levels (V)
CHANNELS = len(THRESHOLDS) * 3             # rising + falling + initial-level one-hot = 48
CONTEXT_DIM = 14           # 13 one-hot bias bins (0.0 ... 1.2 V in 0.1 V) + 1 log-duration
NONFIRING_WINDOW_S = 10.0  # window length for traces that show no spiking (e.g. abiotic)
HELD_OUT_FRACTION = 0.2


# ======================================================================================
# 1. Reading a trace
# ======================================================================================
def read_trace(path: Path):
    """Return (time_s, voltage_V) of the longest continuous acquisition.

    A clock reset (time stops increasing) means a new acquisition was appended to the file;
    only the longest uninterrupted block is kept, never sorted or stitched.
    """
    columns = pd.read_csv(path, nrows=0).columns
    missing = [c for c in (TIME_COLUMN, VOLTAGE_COLUMN) if c not in columns]
    if missing:
        raise ValueError(f"missing column(s) {missing}; file has {list(columns)}")
    d = pd.read_csv(path, usecols=[TIME_COLUMN, VOLTAGE_COLUMN]).apply(pd.to_numeric, errors="coerce").dropna()
    t, v = d[TIME_COLUMN].to_numpy(float), d[VOLTAGE_COLUMN].to_numpy(float) * VOLTAGE_SCALE
    if len(t) < 50:
        raise ValueError(f"only {len(t)} valid samples")
    cuts = np.r_[0, np.flatnonzero(np.diff(t) <= 0) + 1, len(t)]
    lo, hi = max(zip(cuts[:-1], cuts[1:]), key=lambda p: p[1] - p[0])
    return t[lo:hi], v[lo:hi]


# ======================================================================================
# 2. Cycle detection (from classify_bacteria_voltage_v9.detect_cycles)
# ======================================================================================
def detect_cycles(t: np.ndarray, y: np.ndarray):
    """Find complete valley -> peak -> valley spike cycles.

    Returns a list of {"start_s", "end_s"} (seconds from t[0]). Only runs of at least
    MIN_CYCLES back-to-back cycles are kept, so isolated noise bumps do not count as firing.
    """
    dt = float(np.median(np.diff(t)))
    # 30 ms median filter removes single-sample glitches without moving spike timing
    smooth = medfilt(y, kernel_size=max(3, 2 * int(round(0.03 / dt)) + 1))
    min_gap = max(2, int(round(0.12 / dt)))             # refractory-like minimum spike spacing
    peaks, _ = find_peaks(smooth, prominence=MIN_PROM_V, distance=min_gap)
    valleys, _ = find_peaks(-smooth, prominence=MIN_PROM_V, distance=min_gap)
    span = t[-1] - t[0]

    cycles = []
    for left, right in zip(valleys[:-1], valleys[1:]):
        inside = peaks[(peaks > left) & (peaks < right)]
        if len(inside) == 0:
            continue
        peak = inside[np.argmax(smooth[inside])]
        if smooth[peak] - max(smooth[left], smooth[right]) < MIN_PROM_V:
            continue
        if t[left] < t[0] + EDGE_FRACTION * span or t[right] > t[0] + (1 - EDGE_FRACTION) * span:
            continue
        period = t[right] - t[left]
        amplitude = smooth[peak] - (smooth[left] + smooth[right]) / 2
        if amplitude >= MIN_PROM_V and 0.15 <= period <= 30:
            cycles.append({"start_s": float(t[left] - t[0]), "end_s": float(t[right] - t[0])})

    # keep only runs of >= MIN_CYCLES cycles that follow each other without a gap
    kept, run = [], []
    for cy in cycles:
        if run and abs(cy["start_s"] - run[-1]["end_s"]) > 2 * dt:
            if len(run) >= MIN_CYCLES:
                kept += run
            run = []
        run.append(cy)
    if len(run) >= MIN_CYCLES:
        kept += run
    return kept


# ======================================================================================
# 3. Segmentation (from train_bacteria_lif_new_batches.new_segments / validate_..._v2)
# ======================================================================================
def make_segments(t: np.ndarray, cycles: list):
    """Cut a trace into NON-overlapping segments. Returns (list of dicts, reason if none).

    * firing, >= 10 cycles : groups of 5 cycles
    * firing, 6-9 cycles   : groups of 3 cycles
    * firing, 3-5 cycles   : too few to split -> skipped (no overlapping windows invented)
    * not firing           : 10 s windows inside the central 10-90 % of the trace
    """
    segs = []
    if len(cycles) >= 6:
        size = 5 if len(cycles) >= 10 else 3
        for i in range(len(cycles) // size):
            group = cycles[i * size:(i + 1) * size]
            segs.append({"segment_index": i, "segment_cycles": size,
                         "start_s": min(c["start_s"] for c in group),
                         "end_s": max(c["end_s"] for c in group)})
        return segs, ""
    if cycles:
        return [], "firing_but_fewer_than_6_cycles"
    duration = t[-1] - t[0]
    starts = np.arange(t[0] + EDGE_FRACTION * duration,
                       t[0] + (1 - EDGE_FRACTION) * duration - NONFIRING_WINDOW_S + 1e-9,
                       NONFIRING_WINDOW_S)
    for i, s in enumerate(starts):
        if ((t >= s) & (t < s + NONFIRING_WINDOW_S)).sum() >= 10:
            segs.append({"segment_index": i, "segment_cycles": 0,
                         "start_s": float(s - t[0]), "end_s": float(s + NONFIRING_WINDOW_S - t[0])})
    return segs, "" if segs else "nonfiring_trace_too_short"


# ======================================================================================
# 4. Event encoding (from train_bacteria_level_crossing_snn_v6.event_rasters)
# ======================================================================================
def encode_segment(t: np.ndarray, v: np.ndarray, start: float, end: float, bias_V: float):
    """Turn one voltage segment into (raster[STEPS, CHANNELS], context[CONTEXT_DIM]).

    Level-crossing encoding: the waveform is resampled to STEPS points; whenever it crosses
    one of the 16 voltage levels upward -> event in a 'rising' channel, downward -> 'falling'
    channel (like a delta/level-crossing sensor, so only voltage *changes* produce events).
    Step 0 carries a one-hot of the starting level so the absolute voltage is not lost.
    `start`/`end` are absolute times in the same units as `t`.

    The context vector (bias one-hot + log duration) tells the network the operating
    condition, because the same bacterium spikes differently at different gate bias.
    """
    wave = np.interp(np.linspace(start, end, STEPS), t, v)
    before, after = wave[:-1, None], wave[1:, None]
    n = len(THRESHOLDS)
    raster = np.zeros((STEPS, CHANNELS), dtype=np.float32)
    raster[1:, :n] = (before < THRESHOLDS) & (after >= THRESHOLDS)
    raster[1:, n:2 * n] = (before > THRESHOLDS) & (after <= THRESHOLDS)
    initial_bin = min(n - 1, max(0, int(np.searchsorted(THRESHOLDS, wave[0]))))
    raster[0, 2 * n + initial_bin] = 1

    context = np.zeros(CONTEXT_DIM, dtype=np.float32)
    context[int(round(bias_V * 10))] = 1
    context[-1] = np.log1p(end - start) / np.log1p(30)
    return raster, context


# ======================================================================================
# 5. Build the dataset from dataset/<class>/**/*.csv
# ======================================================================================
def build_dataset(data_dir: Path):
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}\n"
                                f"Create it as dataset/<class_name>/<files>.csv (see script header).")
    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
    if len(class_dirs) < 2:
        raise ValueError(f"Need >= 2 class folders in {data_dir}, found {len(class_dirs)}")

    audit, rows, rasters, contexts = [], [], [], []
    for cdir in class_dirs:
        for path in sorted(cdir.rglob("*.csv")):
            rec = {"file": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                   "label": cdir.name}
            hits = BIAS_RE.findall(path.stem)
            if not hits:
                audit.append({**rec, "status": "skipped: no bias like '0_6V' in file name"}); continue
            bias = float(hits[-1].replace("_", "."))
            rec["bias_V"] = bias
            if not 0 <= bias <= 1.2:
                audit.append({**rec, "status": "skipped: bias outside 0-1.2 V encoder range"}); continue
            try:
                t, v = read_trace(path)
            except Exception as err:                       # noqa: BLE001 - report and carry on
                audit.append({**rec, "status": f"skipped: read error ({err})"}); continue

            cycles = detect_cycles(t, v)
            segs, reason = make_segments(t, cycles)
            for s in segs:
                raster, ctx = encode_segment(t, v, t[0] + s["start_s"], t[0] + s["end_s"], bias)
                rasters.append(raster); contexts.append(ctx)
                rows.append({"file": rec["file"], "label": cdir.name, "bias_V": bias, **s})
            audit.append({**rec, "n_cycles": len(cycles), "segments": len(segs),
                          "duration_s": float(t[-1] - t[0]),
                          "status": "included" if segs else f"skipped: {reason}"})

    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise RuntimeError("No usable segments. Check file_audit.csv for the reasons.")
    # label order = sorted folder names that actually produced data (stored in the model file)
    labels = sorted(manifest.label.unique())
    return (pd.DataFrame(audit), manifest, labels,
            np.stack(rasters), np.stack(contexts))


def split_roles(manifest: pd.DataFrame, mode: str, fraction: float, rng: np.random.Generator):
    """'segment': hold out ~fraction of the segments of every file (same as the original study;
                  measures within-record repeatability only).
       'file'   : hold out ~fraction of whole files per class (a stricter test: unseen recordings)."""
    role = pd.Series("train", index=manifest.index)
    if fraction <= 0:
        return role
    if mode == "segment":
        for _, g in manifest.groupby("file", sort=True):
            idx = g.index.to_numpy()
            if len(idx) < 2:
                continue
            n = min(max(1, int(round(len(idx) * fraction))), len(idx) - 1)
            role.loc[rng.choice(idx, size=n, replace=False)] = "validation"
    else:
        for _, g in manifest.groupby("label", sort=True):
            files = np.array(sorted(g.file.unique()))
            if len(files) < 2:
                continue
            n = min(max(1, int(round(len(files) * fraction))), len(files) - 1)
            held = rng.choice(files, size=n, replace=False)
            role.loc[g.index[g.file.isin(held)]] = "validation"
    return role


# ======================================================================================
# 6. Model (from train_bacteria_temporal_conv_snn_v8.TemporalConvLIF)
# ======================================================================================
class SpikeSurrogate(torch.autograd.Function):
    """Spike = step function in the forward pass; smooth 'fast-sigmoid' slope in the backward
    pass, because the step has zero gradient almost everywhere and could not be trained."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * 5.0 / (1 + 5.0 * x.abs()).square()


class TemporalConvLIF(nn.Module):
    """events[B, T, 48] --Conv1d x2--> synaptic current[B, T, hidden]
       context[B, 14]   --Linear----> constant bias drive[B, hidden]
       LIF layer: V <- beta*V + drive + current ; spike if V >= 1 ; soft reset V -= spike
       readout: Linear( spike_count / T ) -> class logits
    """

    def __init__(self, n_classes: int, context_dim: int = CONTEXT_DIM, hidden: int = 128,
                 beta: float = 0.90, channels: int = CHANNELS):
        super().__init__()
        self.beta, self.hidden, self.context_dim, self.channels = beta, hidden, context_dim, channels
        # kernel 5 lets each neuron see ~5 neighbouring time steps (local spike-timing patterns)
        self.temporal = nn.Sequential(nn.Conv1d(channels, 64, 5, padding=2, bias=False), nn.ReLU(),
                                      nn.Conv1d(64, hidden, 5, padding=2, bias=False))
        self.context = nn.Linear(context_dim, hidden)
        self.readout = nn.Linear(hidden, n_classes)
        nn.init.constant_(self.context.bias, 0.25)   # start near threshold so neurons actually fire

    def forward(self, context, events):
        current = self.temporal(events.transpose(1, 2)).transpose(1, 2)
        drive = self.context(context)
        membrane = torch.zeros_like(drive)
        counts = torch.zeros_like(drive)
        for step in range(events.shape[1]):
            membrane = self.beta * membrane + drive + current[:, step]   # leak + input
            spikes = SpikeSurrogate.apply(membrane - 1.0)                # threshold = 1.0
            membrane = membrane - spikes.detach()                        # soft reset
            counts = counts + spikes
        return self.readout(counts / events.shape[1])                    # firing rate -> logits


# ======================================================================================
# 7. Training loop (from train_bacteria_event_snn_v5.train)
# ======================================================================================
def train(model, ctx_tr, ev_tr, y_tr, ctx_va, ev_va, y_va, epochs, seed, lr=3e-3, batch=64):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x, e, y = torch.tensor(ctx_tr), torch.tensor(ev_tr), torch.tensor(y_tr, dtype=torch.long)
    has_val = len(y_va) > 0
    if has_val:
        xv, ev, yv = torch.tensor(ctx_va), torch.tensor(ev_va), torch.tensor(y_va, dtype=torch.long)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(x)).split(batch):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[idx], e[idx]), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)    # BPTT through 64 steps can spike
            opt.step()
        model.eval()
        with torch.no_grad():
            lt = model(x, e)
            row = {"epoch": epoch,
                   "training_loss": float(nn.functional.cross_entropy(lt, y)),
                   "training_accuracy": float((lt.argmax(1) == y).float().mean())}
            if has_val:
                lv = model(xv, ev)
                row["validation_loss"] = float(nn.functional.cross_entropy(lv, yv))
                row["validation_accuracy"] = float((lv.argmax(1) == yv).float().mean())
        history.append(row)
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            msg = f"epoch {epoch:4d}  train_loss {row['training_loss']:.4f}  train_acc {row['training_accuracy']:.3f}"
            if has_val:
                msg += f"  val_loss {row['validation_loss']:.4f}  val_acc {row['validation_accuracy']:.3f}"
            print(msg, flush=True)
    return model, pd.DataFrame(history)


# ======================================================================================
# 8. Save / load (the checkpoint holds everything the later real-time stage needs)
# ======================================================================================
def save_model(model, labels, path: Path, seed: int):
    torch.save({"format_version": 1,
                "state_dict": model.state_dict(),
                "labels": list(labels),
                "model": {"hidden": model.hidden, "beta": model.beta,
                          "context_dim": model.context_dim, "channels": model.channels},
                "encoder": {"steps": STEPS, "thresholds": [float(x) for x in THRESHOLDS],
                            "bias_bins": 13, "log_duration_ref_s": 30.0},
                "preprocessing": {"min_prominence_V": MIN_PROM_V, "min_cycles": MIN_CYCLES,
                                  "edge_fraction": EDGE_FRACTION, "nonfiring_window_s": NONFIRING_WINDOW_S},
                "seed": seed}, path)


def load_model(path: Path):
    """Return (model in eval mode, labels). Use this in the future real-time script."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    m = ckpt["model"]
    model = TemporalConvLIF(len(ckpt["labels"]), m["context_dim"], m["hidden"], m["beta"], m["channels"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["labels"]


# ======================================================================================
# 9. Main
# ======================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATASET_DIR, help="dataset folder (default: <ROOT>/dataset)")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR, help="output parent folder (default: <ROOT>/output)")
    ap.add_argument("--run-name", default=time.strftime("snn_%Y%m%d_%H%M%S"))
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--seed", type=int, default=20930)
    ap.add_argument("--split", choices=["segment", "file"], default="segment",
                    help="segment: hold out segments of every file (original protocol); "
                         "file: hold out whole files (stricter)")
    ap.add_argument("--val-fraction", type=float, default=HELD_OUT_FRACTION,
                    help="0 = train on everything, no validation")
    args = ap.parse_args()

    data_dir = args.data if args.data.is_absolute() else ROOT / args.data
    out_dir = (args.out if args.out.is_absolute() else ROOT / args.out) / args.run_name
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output folder already has files: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    print(f"Reading dataset: {data_dir}", flush=True)
    audit, manifest, labels, events, context = build_dataset(data_dir)
    audit.to_csv(out_dir / "file_audit.csv", index=False)
    y = manifest.label.map({name: i for i, name in enumerate(labels)}).to_numpy(int)
    manifest["role"] = split_roles(manifest, args.split, args.val_fraction,
                                   np.random.default_rng(args.seed)).to_numpy()
    manifest.to_csv(out_dir / "segment_manifest.csv", index=False)
    print(f"Classes ({len(labels)}): {labels}")
    print(manifest.groupby(["label", "role"]).size().unstack(fill_value=0).to_string(), flush=True)
    skipped = (~audit.status.eq("included")).sum()
    if skipped:
        print(f"{skipped} file(s) skipped - see file_audit.csv", flush=True)

    tr = manifest.role.eq("train").to_numpy()
    va = manifest.role.eq("validation").to_numpy()
    if len(set(y[tr])) < len(labels):
        print("WARNING: some class has no training segment", flush=True)

    torch.manual_seed(args.seed)
    model = TemporalConvLIF(len(labels))
    model, history = train(model, context[tr], events[tr], y[tr], context[va], events[va], y[va],
                           epochs=args.epochs, seed=args.seed)
    history.to_csv(out_dir / "epoch_history.csv", index=False)
    save_model(model, labels, out_dir / "model.pt", args.seed)   # final-epoch weights (no best-epoch picking)

    result = {"labels": labels, "n_train": int(tr.sum()), "n_validation": int(va.sum()),
              "epochs": args.epochs, "seed": args.seed, "split": args.split}
    if va.any():
        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(torch.tensor(context[va]), torch.tensor(events[va])), 1).numpy()
        pred, truth = prob.argmax(1), y[va]
        table = manifest.loc[va, ["file", "label", "bias_V", "segment_index"]].reset_index(drop=True)
        table["predicted_label"] = [labels[i] for i in pred]
        for i, name in enumerate(labels):
            table["P_" + name] = prob[:, i]
        table.to_csv(out_dir / "validation_predictions.csv", index=False)
        cm = confusion_matrix(truth, pred, labels=range(len(labels)))
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / "validation_confusion.csv")
        result.update(validation_accuracy=float((pred == truth).mean()),
                      validation_balanced_accuracy=float(balanced_accuracy_score(truth, pred)),
                      validation_macro_f1=float(f1_score(truth, pred, labels=range(len(labels)),
                                                         average="macro", zero_division=0)))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
        for ax, metric in zip(axes, ["loss", "accuracy"]):
            ax.plot(history.epoch, history["training_" + metric], label="Training")
            ax.plot(history.epoch, history["validation_" + metric], label="Held-out")
            ax.set(xlabel="Epoch", ylabel=metric.capitalize()); ax.legend(frameon=False)
        fig.savefig(out_dir / "learning_curves.png", dpi=200); plt.close(fig)

    # sanity check: the saved file must reproduce the in-memory model exactly
    reloaded, _ = load_model(out_dir / "model.pt")
    with torch.no_grad():
        probe = slice(0, min(16, len(y)))
        a = model(torch.tensor(context[probe]), torch.tensor(events[probe]))
        b = reloaded(torch.tensor(context[probe]), torch.tensor(events[probe]))
    result["saved_model_reload_check"] = bool(torch.allclose(a, b, atol=1e-6))

    (out_dir / "config.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Model saved to: {out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()