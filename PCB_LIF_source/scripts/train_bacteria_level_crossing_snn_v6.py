"""SNN on raw OECT voltage level-crossing events, without waveform summary features."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix
from torch import nn

import make_bacteria_manuscript_figures as base
from train_bacteria_periodic_snn_v4 import SpikeSurrogate
from train_bacteria_event_snn_v5 import train
from validate_bacteria_full_sweep_segments_v2 import numeric_trace

OUT = base.ROOT / "analysis" / "bacteria_level_crossing_snn_20260930_v6"
STEPS = 64
THRESHOLDS = np.arange(.05, .85, .05)
CHANNELS = len(THRESHOLDS) * 3
SEED = 20930
EPOCHS = 160


class CrossingSNN(nn.Module):
    def __init__(self, context_dim: int = 14, width: int = 192, beta: float = .90):
        super().__init__()
        self.width, self.beta = width, beta
        self.context = nn.Linear(context_dim, width)
        self.event = nn.Linear(CHANNELS, width, bias=False)
        self.readout = nn.Linear(width, len(base.LABELS))
        nn.init.constant_(self.context.bias, .25)

    def forward(self, context, events, return_spikes=False):
        drive = self.context(context)
        membrane = torch.zeros_like(drive)
        counts = torch.zeros_like(drive)
        outputs = []
        for step in range(events.shape[1]):
            membrane = .90 * membrane + drive + self.event(events[:, step])
            spikes = SpikeSurrogate.apply(membrane - 1.0)
            membrane = membrane - spikes.detach()
            counts = counts + spikes
            if return_spikes:
                outputs.append(spikes)
        return torch.stack(outputs, dim=1) if return_spikes else self.readout(counts / events.shape[1])


def event_rasters(rows: pd.DataFrame):
    source_cache = {}
    rasters = np.zeros((len(rows), STEPS, CHANNELS), dtype=np.float32)
    contexts = np.zeros((len(rows), 14), dtype=np.float32)
    records = []
    for i, row in rows.reset_index(drop=True).iterrows():
        if row.file not in source_cache:
            source_cache[row.file] = numeric_trace(str(row.file), "periodic")
        t, voltage = source_cache[row.file]
        start = t[0] + row.segment_start_s
        end = t[0] + row.segment_end_s
        wave = np.interp(np.linspace(start, end, STEPS), t, voltage)
        before, after = wave[:-1, None], wave[1:, None]
        rising = (before < THRESHOLDS) & (after >= THRESHOLDS)
        falling = (before > THRESHOLDS) & (after <= THRESHOLDS)
        rasters[i, 1:, :len(THRESHOLDS)] = rising
        rasters[i, 1:, len(THRESHOLDS):2*len(THRESHOLDS)] = falling
        initial_bin = min(len(THRESHOLDS)-1, max(0, int(np.searchsorted(THRESHOLDS, wave[0]))))
        rasters[i, 0, 2*len(THRESHOLDS)+initial_bin] = 1
        bias_bin = int(round(row.bias_V * 10))
        if not 0 <= bias_bin <= 12:
            raise ValueError(f"Unexpected bias: {row.bias_V}")
        contexts[i, bias_bin] = 1
        contexts[i, -1] = np.log1p(end-start) / np.log1p(30)
        records.append({"file": row.file, "segment_index": int(row.segment_index),
                        "label": row.label, "bias_V": row.bias_V,
                        "duration_s": float(end-start), "upward_events": int(rising.sum()),
                        "downward_events": int(falling.sum()),
                        "source_min_V": float(wave.min()), "source_max_V": float(wave.max())})
    return rasters, contexts, pd.DataFrame(records)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Output already exists: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(base.SEGMENTS / "all_nonoverlapping_segments.csv")
    source = source.loc[source.modality == "periodic"].copy()
    manifest = pd.read_csv(base.SEGMENTS / "first_split_segment_manifest.csv")
    manifest = manifest.loc[manifest.modality == "periodic", ["file", "segment_index", "role"]]
    rows = source.merge(manifest, on=["file", "segment_index"], validate="one_to_one")
    events, context, qc = event_rasters(rows)
    qc.to_csv(OUT / "voltage_level_crossing_encoding_qc.csv", index=False)
    train_mask = rows.role.eq("train").to_numpy()
    val_mask = rows.role.eq("validation").to_numpy()
    labels = {name: i for i, name in enumerate(base.LABELS)}
    y = rows.label.map(labels).to_numpy(int)
    torch.manual_seed(SEED)
    model = CrossingSNN()
    model, history = train(model, context[train_mask], events[train_mask], y[train_mask],
                           context[val_mask], events[val_mask], y[val_mask],
                           epochs=EPOCHS, seed=SEED)
    history.to_csv(OUT / "epoch_history.csv", index=False)
    model.eval()
    with torch.no_grad():
        xv = torch.tensor(context[val_mask])
        ev = torch.tensor(events[val_mask])
        prob = torch.softmax(model(xv, ev), dim=1).numpy()
        no_events = torch.softmax(model(xv, torch.zeros_like(ev)), dim=1).numpy()
        no_context = torch.softmax(model(torch.zeros_like(xv), ev), dim=1).numpy()
    predictions = prob.argmax(axis=1)
    validation = rows.loc[val_mask, ["file", "label", "bias_V", "segment_index"]].copy()
    validation["predicted_label"] = [base.LABELS[i] for i in predictions]
    for i, label in enumerate(base.LABELS):
        validation["P_" + label] = prob[:, i]
    validation.to_csv(OUT / "heldout_predictions.csv", index=False)
    cm = confusion_matrix(y[val_mask], predictions, labels=range(5))
    pd.DataFrame(cm, index=base.LABELS, columns=base.LABELS).to_csv(OUT / "heldout_confusion.csv")
    ablation = pd.DataFrame([
        {"input": "crossing events + bias/duration", "correct": int((predictions == y[val_mask]).sum()),
         "accuracy": accuracy_score(y[val_mask], predictions)},
        {"input": "bias/duration only", "correct": int((no_events.argmax(1) == y[val_mask]).sum()),
         "accuracy": accuracy_score(y[val_mask], no_events.argmax(1))},
        {"input": "events only", "correct": int((no_context.argmax(1) == y[val_mask]).sum()),
         "accuracy": accuracy_score(y[val_mask], no_context.argmax(1))},
    ])
    ablation.to_csv(OUT / "heldout_input_ablation.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "thresholds": THRESHOLDS,
                "steps": STEPS, "seed": SEED, "beta": model.beta}, OUT / "trained_snn.pt")
    result = {"input": "raw voltage rising/falling level-crossing events + bias and duration",
              "heldout_correct": int(cm.trace()), "heldout_n": int(cm.sum()),
              "heldout_accuracy": accuracy_score(y[val_mask], predictions),
              "within_record_only": True}
    (OUT / "run_config.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(ablation.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
