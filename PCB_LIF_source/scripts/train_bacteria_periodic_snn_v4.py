"""Train actual MLP and surrogate-gradient LIF SNN on periodic voltage features."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from torch import nn

import make_bacteria_manuscript_figures as base

OUT = base.ROOT / "analysis" / "bacteria_periodic_snn_20260929_v4"
EPOCHS = 180
SEED = 20929


class SpikeSurrogate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voltage):
        ctx.save_for_backward(voltage)
        return (voltage >= 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (voltage,) = ctx.saved_tensors
        slope = 5.0
        return grad_output * slope / (1 + slope * voltage.abs()).square()


class LIFSNN(nn.Module):
    def __init__(self, input_dim: int, width: int = 128, steps: int = 12):
        super().__init__()
        self.steps = steps
        self.beta = .82
        self.threshold = 1.0
        self.input_layer = nn.Linear(input_dim, width)
        self.readout = nn.Linear(width, len(base.LABELS))
        nn.init.constant_(self.input_layer.bias, .25)

    def forward(self, x, return_rates: bool = False):
        current = self.input_layer(x)
        voltage = torch.zeros_like(current)
        counts = torch.zeros_like(current)
        for _ in range(self.steps):
            voltage = self.beta * voltage + current
            spikes = SpikeSurrogate.apply(voltage - self.threshold)
            voltage = voltage - spikes.detach() * self.threshold
            counts = counts + spikes
        rates = counts / self.steps
        return rates if return_rates else self.readout(rates)


class MLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                                    nn.Linear(128, 64), nn.ReLU(),
                                    nn.Linear(64, len(base.LABELS)))

    def forward(self, x):
        return self.layers(x)


def preprocess(fit_frame: pd.DataFrame, other_frame: pd.DataFrame):
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    scaler = RobustScaler()
    a = scaler.fit_transform(imputer.fit_transform(fit_frame[base.FEATURES]))
    b = scaler.transform(imputer.transform(other_frame[base.FEATURES]))
    # A separate categorical channel retains the measured-bias condition.
    def bias_one_hot(frame):
        index = np.rint(frame.bias_V.to_numpy(float) * 10).astype(int)
        if np.any(index < 0) or np.any(index > 12):
            raise ValueError("Unexpected periodic bias")
        return np.eye(13, dtype=np.float32)[index]
    a = np.hstack([np.clip(a, -8, 8), bias_one_hot(fit_frame)]).astype(np.float32)
    b = np.hstack([np.clip(b, -8, 8), bias_one_hot(other_frame)]).astype(np.float32)
    return a, b, imputer, scaler


def train(kind: str, x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray,
          seed: int, epochs: int = EPOCHS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    net = LIFSNN(x.shape[1]) if kind == "snn" else MLP(x.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.long)
    vt, vy = torch.tensor(xv), torch.tensor(yv, dtype=torch.long)
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        for batch in torch.randperm(len(xt)).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(xt[batch]), yt[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            train_logits = net(xt)
            val_logits = net(vt)
            history.append({"epoch": epoch,
                            "train_loss": float(nn.functional.cross_entropy(train_logits, yt)),
                            "validation_loss": float(nn.functional.cross_entropy(val_logits, vy)),
                            "train_accuracy": float((train_logits.argmax(1) == yt).float().mean()),
                            "validation_accuracy": float((val_logits.argmax(1) == vy).float().mean())})
    return net, pd.DataFrame(history)


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Frozen output exists: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(base.SEGMENTS / "all_nonoverlapping_segments.csv")
    source = source.loc[source.modality == "periodic"].copy()
    manifest = pd.read_csv(base.SEGMENTS / "first_split_segment_manifest.csv")
    manifest = manifest.loc[manifest.modality == "periodic", ["file", "segment_index", "role"]]
    data = source.merge(manifest, on=["file", "segment_index"], validate="one_to_one")
    train_data = data.loc[data.role == "train"].reset_index(drop=True)
    held_data = data.loc[data.role == "validation"].reset_index(drop=True)
    labels = {name: i for i, name in enumerate(base.LABELS)}
    fit_idx, inner_idx = train_test_split(np.arange(len(train_data)), test_size=.2,
                                          stratify=train_data.label, random_state=SEED)
    inner_fit, inner_val = train_data.iloc[fit_idx], train_data.iloc[inner_idx]
    x, xv, _, _ = preprocess(inner_fit, inner_val)
    y = inner_fit.label.map(labels).to_numpy(int)
    yv = inner_val.label.map(labels).to_numpy(int)
    choices = []
    for kind in ("mlp", "snn"):
        _, curve = train(kind, x, y, xv, yv, SEED)
        curve.to_csv(OUT / f"inner_{kind}_epochs.csv", index=False)
        # Select from the final 20 epochs to avoid a single lucky epoch.
        final = curve.tail(20)
        choices.append({"model": kind,
                        "inner_final20_accuracy_mean": float(final.validation_accuracy.mean()),
                        "inner_final20_accuracy_sd": float(final.validation_accuracy.std(ddof=1)),
                        "inner_last_accuracy": float(curve.validation_accuracy.iloc[-1])})
        print(kind, choices[-1], flush=True)
    choice_table = pd.DataFrame(choices)
    choice_table.to_csv(OUT / "training_only_model_comparison.csv", index=False)
    selected = choice_table.sort_values("inner_final20_accuracy_mean", ascending=False).iloc[0].model
    x_full, x_held, imputer, scaler = preprocess(train_data, held_data)
    y_full = train_data.label.map(labels).to_numpy(int)
    y_held = held_data.label.map(labels).to_numpy(int)
    net, curve = train(selected, x_full, y_full, x_held, y_held, SEED)
    curve.to_csv(OUT / "selected_model_epochs.csv", index=False)
    net.eval()
    with torch.no_grad():
        logits = net(torch.tensor(x_held))
        prob = torch.softmax(logits, dim=1).numpy()
        if selected == "snn":
            rates = net(torch.tensor(x_held), return_rates=True).numpy()
            pd.DataFrame(rates).to_csv(OUT / "hidden_LIF_rates.csv", index=False)
    prediction = prob.argmax(axis=1)
    table = held_data[["file", "label", "bias_V", "segment_index"]].copy()
    table["predicted_label"] = [base.LABELS[i] for i in prediction]
    for i, name in enumerate(base.LABELS):
        table["P_" + name] = prob[:, i]
    table.to_csv(OUT / "heldout_predictions.csv", index=False)
    cm = confusion_matrix(y_held, prediction, labels=range(5))
    pd.DataFrame(cm, index=base.LABELS, columns=base.LABELS).to_csv(OUT / "heldout_confusion.csv")
    torch.save({"model": selected, "state_dict": net.state_dict(),
                "imputer": imputer, "scaler": scaler, "features": base.FEATURES,
                "seed": SEED, "epochs": EPOCHS}, OUT / "trained_model.pt")
    result = {"selected": selected, "training_segments": len(train_data),
              "heldout_segments": len(held_data), "correct": int(cm.trace()),
              "heldout_accuracy": accuracy_score(y_held, prediction),
              "within_record_only": True}
    (OUT / "run_config.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("SELECTED", selected, "HELDOUT", cm.trace(), "/", cm.sum(), flush=True)


if __name__ == "__main__":
    main()
