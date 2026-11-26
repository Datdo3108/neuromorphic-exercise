"""Train an LIF SNN on measured OECT voltage-spike event rasters.

Segments still come from the same raw files on both sides of the fixed split.
This is within-record discrimination, not independent-culture validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn

import make_bacteria_manuscript_figures as base
from train_bacteria_periodic_snn_v4 import SpikeSurrogate, preprocess

OUT = base.ROOT / "analysis" / "bacteria_event_snn_20260930_v5"
EVENT_STEPS = 64
EVENT_CHANNELS = 9
EPOCHS = 160
SEED = 20930


class EventLIFSNN(nn.Module):
    def __init__(self, context_dim: int, width: int = 128, beta: float = .86):
        super().__init__()
        self.width = width
        self.beta = beta
        self.context_projection = nn.Linear(context_dim, width)
        self.event_projection = nn.Linear(EVENT_CHANNELS, width, bias=False)
        self.classifier = nn.Linear(width, len(base.LABELS))
        nn.init.constant_(self.context_projection.bias, .25)

    def forward(self, context, events, event_scale: float = 1.0, return_spikes=False):
        drive = self.context_projection(context)
        voltage = torch.zeros_like(drive)
        counts = torch.zeros_like(drive)
        spike_steps = []
        for step in range(events.shape[1]):
            voltage = self.beta * voltage + drive + event_scale * self.event_projection(events[:, step])
            spikes = SpikeSurrogate.apply(voltage - 1.0)
            voltage = voltage - spikes.detach()
            counts = counts + spikes
            if return_spikes:
                spike_steps.append(spikes)
        if return_spikes:
            return torch.stack(spike_steps, dim=1)
        return self.classifier(counts / events.shape[1])


def make_events(rows: pd.DataFrame, cycles: pd.DataFrame):
    grouped = {name: part for name, part in cycles.groupby("file", sort=False)}
    rasters = np.zeros((len(rows), EVENT_STEPS, EVENT_CHANNELS), dtype=np.float32)
    qc = []
    for index, row in rows.reset_index(drop=True).iterrows():
        group = grouped.get(row.file)
        if group is None:
            group = cycles.iloc[0:0]
        selected = group.loc[(group.peak_time_s >= row.segment_start_s - 1e-6) &
                             (group.peak_time_s <= row.segment_end_s + 1e-6)]
        duration = float(row.segment_end_s - row.segment_start_s)
        for _, event in selected.iterrows():
            time_bin = min(EVENT_STEPS - 1, max(0, int(EVENT_STEPS *
                           (event.peak_time_s - row.segment_start_s) / duration)))
            voltage_bin = min(EVENT_CHANNELS - 1, max(0, int(event.Vpeak_spike_V / .1)))
            rasters[index, time_bin, voltage_bin] = 1.0
        expected = int(row.segment_cycles)
        qc.append({"file": row.file, "segment_index": int(row.segment_index),
                   "label": row.label, "bias_V": row.bias_V, "expected_cycles": expected,
                   "events_encoded": len(selected), "duration_s": duration,
                   "event_count_matches": len(selected) == expected})
    qc = pd.DataFrame(qc)
    if not qc.event_count_matches.all():
        raise ValueError(f"Event raster misses cycles in {(~qc.event_count_matches).sum()} segments")
    return rasters, qc


def train(net, context, events, labels, test_context, test_events, test_labels,
          epochs=EPOCHS, seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
    x, ev = torch.tensor(context), torch.tensor(events)
    y = torch.tensor(labels, dtype=torch.long)
    xv, evv = torch.tensor(test_context), torch.tensor(test_events)
    yv = torch.tensor(test_labels, dtype=torch.long)
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        for batch in torch.randperm(len(x)).split(64):
            optimizer.zero_grad(set_to_none=True)
            logits = net(x[batch], ev[batch])
            loss = nn.functional.cross_entropy(logits, y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            logits = net(x, ev)
            val_logits = net(xv, evv)
            history.append({"epoch": epoch,
                            "training_loss": float(nn.functional.cross_entropy(logits, y)),
                            "validation_loss": float(nn.functional.cross_entropy(val_logits, yv)),
                            "training_accuracy": float((logits.argmax(1) == y).float().mean()),
                            "validation_accuracy": float((val_logits.argmax(1) == yv).float().mean())})
        if epoch % 40 == 0:
            print("epoch", epoch, "val", history[-1]["validation_accuracy"], flush=True)
    return net, pd.DataFrame(history)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Frozen output exists: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(base.SEGMENTS / "all_nonoverlapping_segments.csv")
    source = source.loc[source.modality == "periodic"].copy()
    manifest = pd.read_csv(base.SEGMENTS / "first_split_segment_manifest.csv")
    manifest = manifest.loc[manifest.modality == "periodic", ["file", "segment_index", "role"]]
    rows = source.merge(manifest, on=["file", "segment_index"], validate="one_to_one")
    cycles = pd.read_csv(base.ROOT / "analysis" / "bacteria_voltage_classifier_20260929_v9" /
                         "firing_accepted_cycles.csv")
    events, qc = make_events(rows, cycles)
    qc.to_csv(OUT / "event_encoding_qc.csv", index=False)
    train_mask = rows.role.eq("train").to_numpy()
    val_mask = rows.role.eq("validation").to_numpy()
    train_rows = rows.loc[train_mask].reset_index(drop=True)
    val_rows = rows.loc[val_mask].reset_index(drop=True)
    train_events, val_events = events[train_mask], events[val_mask]
    labels = {name: i for i, name in enumerate(base.LABELS)}
    train_labels = train_rows.label.map(labels).to_numpy(int)
    val_labels = val_rows.label.map(labels).to_numpy(int)
    inner_train, inner_val = train_test_split(np.arange(len(train_rows)), test_size=.2,
                                             stratify=train_labels, random_state=SEED)
    c_train, c_inner, _, _ = preprocess(train_rows.iloc[inner_train], train_rows.iloc[inner_val])
    candidates = [(128, .86), (192, .90)]
    choice = []
    for width, beta in candidates:
        torch.manual_seed(SEED)
        model = EventLIFSNN(c_train.shape[1], width=width, beta=beta)
        _, history = train(model, c_train, train_events[inner_train], train_labels[inner_train],
                           c_inner, train_events[inner_val], train_labels[inner_val])
        history.to_csv(OUT / f"inner_width{width}_beta{beta:.2f}_epochs.csv", index=False)
        choice.append({"width": width, "beta": beta,
                       "inner_last20_accuracy_mean": float(history.validation_accuracy.tail(20).mean()),
                       "inner_last_accuracy": float(history.validation_accuracy.iloc[-1])})
        print("candidate", choice[-1], flush=True)
    choice = pd.DataFrame(choice).sort_values("inner_last20_accuracy_mean", ascending=False)
    choice.to_csv(OUT / "training_only_architecture_selection.csv", index=False)
    best = choice.iloc[0]
    c_full, c_val, imputer, scaler = preprocess(train_rows, val_rows)
    torch.manual_seed(SEED)
    model = EventLIFSNN(c_full.shape[1], width=int(best.width), beta=float(best.beta))
    model, history = train(model, c_full, train_events, train_labels,
                           c_val, val_events, val_labels)
    history.to_csv(OUT / "final_epoch_history.csv", index=False)
    model.eval()
    with torch.no_grad():
        x = torch.tensor(c_val)
        ev = torch.tensor(val_events)
        prob = torch.softmax(model(x, ev), dim=1).numpy()
        no_events_prob = torch.softmax(model(x, torch.zeros_like(ev)), dim=1).numpy()
        no_context_prob = torch.softmax(model(torch.zeros_like(x), ev), dim=1).numpy()
    pred = prob.argmax(axis=1)
    predicted = [base.LABELS[i] for i in pred]
    table = val_rows[["file", "label", "bias_V", "segment_index",
                      "segment_start_s", "segment_end_s", "segment_cycles"]].copy()
    table["predicted_label"] = predicted
    for i, name in enumerate(base.LABELS):
        table["P_" + name] = prob[:, i]
    table.to_csv(OUT / "heldout_segment_predictions.csv", index=False)
    cm = confusion_matrix(val_labels, pred, labels=range(5))
    pd.DataFrame(cm, index=base.LABELS, columns=base.LABELS).to_csv(OUT / "heldout_confusion.csv")
    ablation = pd.DataFrame([{"input": "events + context", "correct": int((pred == val_labels).sum()),
                              "n": len(val_labels), "accuracy": accuracy_score(val_labels, pred)},
                             {"input": "context only; event raster zeroed",
                              "correct": int((no_events_prob.argmax(1) == val_labels).sum()),
                              "n": len(val_labels),
                              "accuracy": accuracy_score(val_labels, no_events_prob.argmax(1))},
                             {"input": "events only; context zeroed",
                              "correct": int((no_context_prob.argmax(1) == val_labels).sum()),
                              "n": len(val_labels),
                              "accuracy": accuracy_score(val_labels, no_context_prob.argmax(1))}])
    ablation.to_csv(OUT / "heldout_input_ablation.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "width": model.width, "beta": model.beta,
                "steps": EVENT_STEPS, "event_channels": EVENT_CHANNELS,
                "features": base.FEATURES, "imputer": imputer, "scaler": scaler},
               OUT / "trained_event_snn.pt")
    result = {"selected_width": model.width, "selected_beta": model.beta,
              "heldout_correct": int(cm.trace()), "heldout_n": int(cm.sum()),
              "heldout_accuracy": float(accuracy_score(val_labels, pred)),
              "event_count": int(qc.events_encoded.sum()), "encoded_segments": len(qc),
              "training_segments": len(train_rows), "validation_segments": len(val_rows),
              "validation_scope": "within-record technical segments, not independent cultures"}
    (OUT / "run_config.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(ablation.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
