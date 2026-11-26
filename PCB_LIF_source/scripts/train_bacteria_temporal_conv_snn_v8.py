"""Temporal-convolution LIF SNN on raw OECT level-crossing events."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix
from torch import nn

import make_bacteria_manuscript_figures as base
from train_bacteria_level_crossing_snn_v6 import CHANNELS, event_rasters
from train_bacteria_periodic_snn_v4 import SpikeSurrogate
from train_bacteria_event_snn_v5 import train

OUT = base.ROOT / "analysis" / "bacteria_temporal_conv_snn_20260930_v8"
SEED = 20930
EPOCHS = 160


class TemporalConvLIF(nn.Module):
    def __init__(self, context_dim=14, hidden=128, beta=.90):
        super().__init__()
        self.beta = beta
        self.temporal = nn.Sequential(nn.Conv1d(CHANNELS, 64, 5, padding=2, bias=False),
                                      nn.ReLU(),
                                      nn.Conv1d(64, hidden, 5, padding=2, bias=False))
        self.context = nn.Linear(context_dim, hidden)
        self.readout = nn.Linear(hidden, len(base.LABELS))
        nn.init.constant_(self.context.bias, .25)

    def forward(self, context, events):
        current = self.temporal(events.transpose(1, 2)).transpose(1, 2)
        drive = self.context(context)
        membrane = torch.zeros_like(drive)
        counts = torch.zeros_like(drive)
        for step in range(events.shape[1]):
            membrane = self.beta * membrane + drive + current[:, step]
            spikes = SpikeSurrogate.apply(membrane - 1.0)
            membrane = membrane - spikes.detach()
            counts = counts + spikes
        return self.readout(counts / events.shape[1])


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
    label_map = {name: i for i, name in enumerate(base.LABELS)}
    y = rows.label.map(label_map).to_numpy(int)
    torch.manual_seed(SEED)
    model = TemporalConvLIF()
    model, history = train(model, context[train_mask], events[train_mask], y[train_mask],
                           context[val_mask], events[val_mask], y[val_mask],
                           epochs=EPOCHS, seed=SEED)
    history.to_csv(OUT / "epoch_history.csv", index=False)
    model.eval()
    with torch.no_grad():
        x = torch.tensor(context[val_mask])
        e = torch.tensor(events[val_mask])
        prob = torch.softmax(model(x, e), dim=1).numpy()
        no_events = torch.softmax(model(x, torch.zeros_like(e)), dim=1).numpy()
    prediction = prob.argmax(1)
    table = rows.loc[val_mask, ["file", "label", "bias_V", "segment_index"]].copy()
    table["predicted_label"] = [base.LABELS[i] for i in prediction]
    for i, name in enumerate(base.LABELS):
        table["P_" + name] = prob[:, i]
    table.to_csv(OUT / "heldout_predictions.csv", index=False)
    cm = confusion_matrix(y[val_mask], prediction, labels=range(5))
    pd.DataFrame(cm, index=base.LABELS, columns=base.LABELS).to_csv(OUT / "heldout_confusion.csv")
    ablation = pd.DataFrame([
        {"input": "crossing events + bias/duration", "correct": int((prediction == y[val_mask]).sum()),
         "accuracy": accuracy_score(y[val_mask], prediction)},
        {"input": "bias/duration only, event raster zeroed",
         "correct": int((no_events.argmax(1) == y[val_mask]).sum()),
         "accuracy": accuracy_score(y[val_mask], no_events.argmax(1))},
    ])
    ablation.to_csv(OUT / "heldout_input_ablation.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "beta": model.beta,
                "event_channels": CHANNELS, "seed": SEED}, OUT / "trained_snn.pt")
    result = {"model": "temporal conv -> LIF -> spike-count readout",
              "heldout_correct": int(cm.trace()), "heldout_n": int(cm.sum()),
              "heldout_accuracy": accuracy_score(y[val_mask], prediction),
              "within_record_only": True,
              "method_development_note": "exploratory, after earlier models were inspected on this split"}
    (OUT / "run_config.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(ablation.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
