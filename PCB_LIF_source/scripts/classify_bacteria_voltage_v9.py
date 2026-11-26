"""Voltage-conditioned bacteria classification from spike cycles.

Usage: .venv-oect/Scripts/python.exe scripts/classify_bacteria_voltage_v9.py
Never writes to raw data or earlier frozen runs.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks, medfilt
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
FIRING = Path(r"C:\Users\Jerald_Zhou\Desktop\Bacteria Neuron\data\2026-09-10\spiking firing")
LATENCY = Path(r"C:\Users\Jerald_Zhou\Desktop\Bacteria Neuron\data\bacteria-spiking-latency\bacteria-spiking-latency\latency")
DEFAULT_OUT = ROOT / "analysis" / "bacteria_voltage_classifier_20260929_v9"
CLASS_ORDER = ["E. coli", "Gram-positive", "MP-deficient mutant", "MR-1", "P. aeruginosa"]
FOLD_SEED = 29
MIN_PROM_V = 0.03  # Predeclared absolute amplitude floor, subject to raw-trace QA.
MIN_CYCLES = 3
PHASE_POINTS = 128
FEATURES = ["bias_V", "input_current_uA", "firing_present", "baseline_V", "drift_V_per_s",
            "Vpeak_spike_V", "Vvalley_spike_V", "amplitude_V", "period_s", "frequency_Hz",
            "charge_10_90_s", "reset_90_10_s", "reset_charge_ratio", "halfwidth_fraction",
            "pulse_area_normalized", "period_cv", "amplitude_iqr_V", "cycle_count"]
FEATURES_FREQUENCY = ["bias_V", "input_current_uA", "firing_present", "frequency_Hz"]
FEATURES_EXPLICIT = FEATURES[:-1] + ["peak_minus_bias_V", "valley_minus_bias_V"]
FEATURES_LATENCY = FEATURES_EXPLICIT + ["onset_s", "input_current_at_onset_uA"]


@dataclass
class Trace:
    path: Path
    label: str
    bias: float
    input_ua: float
    t: np.ndarray
    y: np.ndarray
    current: np.ndarray | None
    modality: str


def load_traces(modality: str, root: Path) -> list[Trace]:
    aliases = {"e coli": "E. coli", "gram+": "Gram-positive", "sa": "Gram-positive",
               "mutant": "MP-deficient mutant", "mr-1": "MR-1", "mr1": "MR-1",
               "pa": "P. aeruginosa"}
    result = []
    for path in sorted(root.rglob("*.csv")):
        key = path.parent.name.lower()
        if key not in aliases:
            continue
        if modality == "firing":
            parsed = re.search(r"constant\s+([0-9.]+)uA\s+([0-9.]+)V", path.stem, re.I)
            if not parsed:
                continue
            ua, bias = map(float, parsed.groups())
            if abs(ua - 0.5) > 1e-6:
                continue
            cols = ("CH2 Time", "CH2 Voltage", "CH2 Current")
        else:
            parsed = re.search(r"([0-9.]+)V", path.stem, re.I)
            if not parsed:
                continue
            bias, ua = float(parsed.group(1)), np.nan
            cols = ("Time", "DrainV", "DrainI")
        d = pd.read_csv(path, low_memory=False)
        for col in cols:
            d[col] = pd.to_numeric(d[col], errors="coerce")
        d = d.dropna(subset=list(cols)).reset_index(drop=True)
        t, y = d[cols[0]].to_numpy(float), d[cols[1]].to_numpy(float)
        current = d[cols[2]].to_numpy(float)
        # Keep the longest continuous acquisition; do not sort or join clock resets.
        cuts = np.r_[0, np.flatnonzero(np.diff(t) <= 0) + 1, len(t)]
        lo, hi = max(zip(cuts[:-1], cuts[1:]), key=lambda pair: pair[1] - pair[0])
        t, y, current = t[lo:hi], y[lo:hi], current[lo:hi]
        if len(t) < 50 or np.median(np.diff(t)) <= 0:
            continue
        result.append(Trace(path, aliases[key], bias, ua, t, y, current, modality))
    return result


def interp_crossing(t: np.ndarray, y: np.ndarray, value: float, upward: bool) -> float:
    cond = y >= value if upward else y <= value
    hits = np.flatnonzero(cond)
    if len(hits) == 0:
        return np.nan
    j = int(hits[0])
    if j == 0:
        return float(t[0])
    delta = y[j] - y[j-1]
    return float(t[j-1] + (value-y[j-1])*(t[j]-t[j-1])/delta) if abs(delta) > 1e-12 else float(t[j])


def cycle_features(t: np.ndarray, y: np.ndarray, left: int, peak: int, right: int) -> tuple[dict, np.ndarray]:
    valley = float((y[left] + y[right]) / 2)
    top = float(y[peak])
    amp = top - valley
    duration = float(t[right]-t[left])
    rising_t, rising_y = t[left:peak+1], y[left:peak+1]
    falling_t, falling_y = t[peak:right+1], y[peak:right+1]
    r10 = interp_crossing(rising_t, rising_y, valley+0.1*amp, True)
    r90 = interp_crossing(rising_t, rising_y, valley+0.9*amp, True)
    f90 = interp_crossing(falling_t, falling_y, valley+0.9*amp, False)
    f10 = interp_crossing(falling_t, falling_y, valley+0.1*amp, False)
    charge, reset = r90-r10, f10-f90
    area = float(np.trapezoid(np.clip(y[left:right+1]-valley, 0, None), t[left:right+1])/(amp*duration))
    halfwidth = float(np.mean(y[left:right+1] >= valley+0.5*amp))
    phase = np.interp(np.linspace(0, 1, PHASE_POINTS),
                      (t[left:right+1]-t[left])/duration, (y[left:right+1]-valley)/amp)
    return {"start_s": float(t[left]-t[0]), "end_s": float(t[right]-t[0]),
            "peak_time_s": float(t[peak]-t[0]), "Vpeak_spike_V": top,
            "Vvalley_spike_V": valley, "amplitude_V": amp, "period_s": duration,
            "frequency_Hz": 1/duration, "charge_10_90_s": charge,
            "reset_90_10_s": reset, "reset_charge_ratio": reset/charge if charge > 0 else np.nan,
            "halfwidth_fraction": halfwidth, "pulse_area_normalized": area,
            "width_resolved": bool(np.isfinite(charge) and np.isfinite(reset) and
                                   charge >= 3*np.median(np.diff(t)) and reset >= 3*np.median(np.diff(t)))}, phase


def detect_cycles(trace: Trace) -> tuple[list[dict], list[np.ndarray], dict]:
    t, y = trace.t, trace.y
    dt = float(np.median(np.diff(t)))
    # A median filter removes isolated samples without altering actual cycle timing.
    width = max(3, 2*int(round(0.03/dt)) + 1)
    smooth = medfilt(y, kernel_size=width)
    end = len(y)
    if trace.modality == "latency":
        # The current ramp ends before the post-ramp reset to zero.
        positive = np.flatnonzero(trace.current > 0.97*np.nanmax(trace.current))
        if len(positive):
            end = min(end, int(positive[0])+1)
    allowed = slice(0, end)
    peaks, _ = find_peaks(smooth[allowed], prominence=MIN_PROM_V,
                          distance=max(2, int(round(0.12/dt))))
    valleys, _ = find_peaks(-smooth[allowed], prominence=MIN_PROM_V,
                            distance=max(2, int(round(0.12/dt))))
    features, phases = [], []
    for l, r in zip(valleys[:-1], valleys[1:]):
        candidate = peaks[(peaks > l) & (peaks < r)]
        if len(candidate) == 0:
            continue
        p = candidate[np.argmax(smooth[candidate])]
        if smooth[p] - max(smooth[l], smooth[r]) < MIN_PROM_V:
            continue
        if trace.modality == "firing" and (t[l] < t[0]+0.1*(t[-1]-t[0]) or
                                             t[r] > t[0]+0.9*(t[-1]-t[0])):
            continue
        if t[r]-t[l] > 30:
            continue
        row, phase = cycle_features(t, smooth, int(l), int(p), int(r))
        if row["amplitude_V"] >= MIN_PROM_V and 0.15 <= row["period_s"] <= 30:
            features.append(row)
            phases.append(phase)
    # Only a run of at least three consecutive qualified cycles counts as firing.
    runs, run = [], []
    for i, cy in enumerate(features):
        if run and abs(cy["start_s"] - features[run[-1]]["end_s"]) > 2*dt:
            if len(run) >= MIN_CYCLES:
                runs.append(run)
            run = []
        run.append(i)
    if len(run) >= MIN_CYCLES:
        runs.append(run)
    indices = [i for one in runs for i in one]
    cycles = [features[i] for i in indices]
    phase_list = [phases[i] for i in indices]
    onset_s = cycles[0]["start_s"] if cycles else np.nan
    onset_ua = float(np.interp(t[0]+onset_s, t, trace.current)*1e6) if cycles and trace.modality == "latency" else np.nan
    status = {"firing_present": int(bool(cycles)), "onset_s": onset_s,
              "input_current_at_onset_uA": onset_ua,
              "noise_residual_mV": float(1000*1.4826*np.median(np.abs((y-smooth)-np.median(y-smooth)))),
              "unfiltered_candidate_cycles": len(features), "accepted_cycle_count": len(cycles)}
    return cycles, phase_list, status


def aggregate(trace: Trace, cycles: list[dict], phases: list[np.ndarray], status: dict) -> tuple[dict, np.ndarray]:
    t, y = trace.t, trace.y
    middle = (t >= t[0]+0.25*(t[-1]-t[0])) & (t <= t[0]+0.75*(t[-1]-t[0]))
    if not middle.any():
        middle = np.ones(len(t), dtype=bool)
    row = {"bias_V": trace.bias, "input_current_uA": trace.input_ua if trace.modality == "firing" else np.nan,
           "firing_present": status["firing_present"], "baseline_V": float(np.median(y[middle])),
           "drift_V_per_s": float((np.median(y[-min(100,len(y)):])-np.median(y[:min(100,len(y))]))/(t[-1]-t[0])),
           "cycle_count": len(cycles)}
    for name in ["Vpeak_spike_V", "Vvalley_spike_V", "amplitude_V", "period_s", "frequency_Hz",
                 "charge_10_90_s", "reset_90_10_s", "reset_charge_ratio",
                 "halfwidth_fraction", "pulse_area_normalized"]:
        values = [cy[name] for cy in cycles if name not in {"charge_10_90_s", "reset_90_10_s", "reset_charge_ratio"} or cy["width_resolved"]]
        row[name] = float(np.nanmedian(values)) if values else np.nan
    row["period_cv"] = float(np.std([c["period_s"] for c in cycles]) / row["period_s"]) if len(cycles) >= 3 else np.nan
    amp = np.asarray([c["amplitude_V"] for c in cycles])
    row["amplitude_iqr_V"] = float(np.percentile(amp, 75)-np.percentile(amp, 25)) if len(amp) else np.nan
    row["peak_minus_bias_V"] = row["Vpeak_spike_V"]-trace.bias if np.isfinite(row["Vpeak_spike_V"]) else np.nan
    row["valley_minus_bias_V"] = row["Vvalley_spike_V"]-trace.bias if np.isfinite(row["Vvalley_spike_V"]) else np.nan
    shape = np.median(np.stack(phases), axis=0).astype(np.float32) if phases else np.zeros(PHASE_POINTS, np.float32)
    return row, shape


class DualBranch(nn.Module):
    def __init__(self, n_features: int, n_classes: int):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(1, 8, 9, padding=4), nn.ReLU(),
                                 nn.Conv1d(8, 16, 9, padding=4), nn.ReLU(),
                                 nn.AdaptiveAvgPool1d(16), nn.Flatten(), nn.Linear(256, 24), nn.ReLU())
        self.numeric = nn.Sequential(nn.Linear(n_features, 32), nn.ReLU(), nn.Dropout(0.1),
                                     nn.Linear(32, 24), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, n_classes))

    def forward(self, shape, numbers):
        return self.head(torch.cat([self.cnn(shape[:, None, :]), self.numeric(numbers)], dim=1))


def fit_predict(table: pd.DataFrame, shapes: np.ndarray, feature_names: list[str],
                method: str, folds: list[tuple[np.ndarray, np.ndarray]], out: Path,
                modality: str) -> tuple[dict, pd.DataFrame]:
    labels = CLASS_ORDER
    y = np.array([labels.index(v) for v in table.label])
    predictions = np.full((len(table), len(labels)), np.nan)
    losses = []
    for fold_num, (train, test) in enumerate(folds, 1):
        # All transformations are fitted only on the training recordings.
        imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        scale = RobustScaler()
        raw = table[feature_names].to_numpy(float)
        tr = scale.fit_transform(imp.fit_transform(raw[train]))
        te = scale.transform(imp.transform(raw[test]))
        tr = np.clip(tr, -8, 8).astype(np.float32)
        te = np.clip(te, -8, 8).astype(np.float32)
        if method != "dual_cnn":
            from sklearn.ensemble import ExtraTreesClassifier
            clf = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=1,
                                       max_features="sqrt", random_state=FOLD_SEED,
                                       class_weight="balanced")
            clf.fit(tr, y[train])
            predictions[np.ix_(test, clf.classes_)] = clf.predict_proba(te)
            continue
        torch.manual_seed(FOLD_SEED+fold_num)
        np.random.seed(FOLD_SEED+fold_num)
        model = DualBranch(tr.shape[1], len(labels))
        optim = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
        tensor_shape = torch.tensor(shapes[train], dtype=torch.float32)
        tensor_num = torch.tensor(tr)
        target = torch.tensor(y[train], dtype=torch.long)
        weights = torch.tensor([len(train)/max(1, sum(y[train] == k)) for k in range(len(labels))], dtype=torch.float32)
        for epoch in range(100):
            model.train()
            for batch in torch.randperm(len(train)).split(12):
                optim.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(tensor_shape[batch], tensor_num[batch]), target[batch], weight=weights)
                loss.backward()
                optim.step()
            losses.append({"modality": modality, "model": method, "fold": fold_num,
                           "epoch": epoch+1, "training_loss": float(loss.detach())})
        model.eval()
        with torch.no_grad():
            predictions[test] = torch.softmax(model(torch.tensor(shapes[test], dtype=torch.float32),
                                                      torch.tensor(te)), dim=1).numpy()
        torch.save({"state_dict": model.state_dict(), "labels": labels, "features": feature_names,
                    "imputer": imp, "scaler": scale, "min_prominence_V": MIN_PROM_V,
                    "phase_points": PHASE_POINTS}, out/f"{modality}_{method}_fold{fold_num}.pt")
    pred = np.nanargmax(predictions, axis=1)
    cm = confusion_matrix(y, pred, labels=range(len(labels)))
    metrics = {"modality": modality, "model": method, "n_files": len(table), "accuracy": accuracy_score(y,pred),
               "balanced_accuracy": balanced_accuracy_score(y,pred),
               "macro_f1": f1_score(y,pred,average="macro",zero_division=0), "confusion_matrix": cm.tolist()}
    output = table[["file", "label", "bias_V", "firing_present"]].copy()
    output.insert(1, "model", method)
    output["predicted"] = [labels[k] for k in pred]
    output["correct"] = y == pred
    for k, name in enumerate(labels):
        output["P_"+name] = predictions[:,k]
    if losses:
        pd.DataFrame(losses).to_csv(out/f"{modality}_{method}_training_loss.csv", index=False)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out/f"{modality}_{method}_confusion_matrix.csv")
    return metrics, output


def annotated_trace(trace: Trace, cycles: list[dict], status: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    ax.plot(trace.t-trace.t[0], trace.y, color="#354b62", lw=0.65)
    if cycles:
        ax.scatter([c["peak_time_s"] for c in cycles], [c["Vpeak_spike_V"] for c in cycles],
                   s=6, color="#dc5266", label="Accepted spike peak")
        if trace.modality == "latency":
            ax.axvline(status["onset_s"], ls="--", color="#2a8f77", label="First sustained cycle")
    ax.set(xlabel="Time (s)", ylabel="Voltage (V)", title=f"{trace.label} | {trace.bias:g} V | {trace.path.stem}")
    ax.legend(loc="best", frameon=False, fontsize=8) if cycles else None
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fuse_common_bias(predictions: list[pd.DataFrame], output: Path) -> pd.DataFrame:
    """Condition-level evidence fusion at the only shared measured bias, 0.5 V."""
    firing = next(p for p in predictions if p.model.iloc[0] == "numeric" and
                  p.file.iloc[0].lower().find("spiking firing") >= 0)
    latency = next(p for p in predictions if p.model.iloc[0] == "numeric" and
                   p.file.iloc[0].lower().find("spiking firing") < 0)
    rows = []
    prob_cols = ["P_"+name for name in CLASS_ORDER]
    for name in CLASS_ORDER:
        f = firing.loc[(firing.label == name) & np.isclose(firing.bias_V, 0.5)]
        l = latency.loc[(latency.label == name) & np.isclose(latency.bias_V, 0.5)]
        if f.empty or l.empty:
            continue
        # Mutant has two firing records. Average their evidence; retain identities.
        pf = f[prob_cols].to_numpy(float).mean(axis=0)
        pl = l[prob_cols].to_numpy(float).mean(axis=0)
        fused = np.sqrt(np.maximum(pf,1e-8)*np.maximum(pl,1e-8))
        fused /= fused.sum()
        row = {"label":name, "bias_V":0.5,
               "firing_sources":" | ".join(f.file), "latency_sources":" | ".join(l.file),
               "firing_prediction":CLASS_ORDER[int(np.argmax(pf))],
               "latency_prediction":CLASS_ORDER[int(np.argmax(pl))],
               "fused_prediction":CLASS_ORDER[int(np.argmax(fused))],
               "condition_level_correct":bool(np.argmax(fused)==CLASS_ORDER.index(name))}
        row.update({"fused_P_"+label:float(fused[k]) for k,label in enumerate(CLASS_ORDER)})
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(output/"fusion_at_0.5V_descriptive.csv",index=False)
    return result


def plot_overview(output: Path, fused: pd.DataFrame) -> None:
    fire = pd.read_csv(output/"firing_file_features_all_biases.csv")
    lat = pd.read_csv(output/"latency_file_features_all_biases.csv")
    palette = dict(zip(CLASS_ORDER,["#2878B5","#E07A27","#9B59A3","#3A9D72","#D34E4E"]))
    fig, axs = plt.subplots(2,3,figsize=(15,8.5),layout="constrained")
    for ax,field,title in zip(axs[0], ["Vpeak_spike_V","Vvalley_spike_V","frequency_Hz"],
                              ["(a) Spike peak","(b) Spike valley","(c) Firing frequency"]):
        for name,g in fire.groupby("label"):
            g = g.groupby("bias_V",as_index=False)[field].median().sort_values("bias_V")
            ax.plot(g.bias_V,g[field],"o-",ms=3,lw=1.1,label=name,color=palette[name])
        ax.set(title=title,xlabel="Applied bias (V)",ylabel="V" if field!="frequency_Hz" else "Hz")
        ax.grid(alpha=.2)
    for name,g in lat.groupby("label"):
        g = g.sort_values("bias_V")
        axs[1,0].plot(g.bias_V,g.input_current_at_onset_uA,"o-",ms=3,lw=1.1,
                      label=name,color=palette[name])
    axs[1,0].set(title="(d) Current at sustained firing onset",xlabel="Applied bias (V)",ylabel="Input current (uA)")
    for ax,modality,panel in [(axs[1,1],"firing","(e) Periodic-spiking classification"),
                              (axs[1,2],"latency","(f) Latency classification")]:
        cm=pd.read_csv(output/f"{modality}_numeric_confusion_matrix.csv",index_col=0).to_numpy()
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=max(1,cm.max()))
        for i in range(5):
            for j in range(5):
                ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=8)
        short=["Ecoli","Gram+","Mutant","MR-1","PA"]
        ax.set(xticks=np.arange(5),yticks=np.arange(5),xticklabels=short,yticklabels=short,
               title=panel,xlabel="Predicted",ylabel="True")
    axs[0,0].legend(fontsize=7,frameon=False,loc="best")
    fig.suptitle("Bacterial neuron voltage and temporal features (exploratory)",fontsize=14)
    for ext in ["png","pdf","svg"]:
        fig.savefig(output/f"bacteria_classification_v9.{ext}",dpi=250)
    plt.close(fig)
    if not fused.empty:
        cm=confusion_matrix([CLASS_ORDER.index(s) for s in fused.label],
                            [CLASS_ORDER.index(s) for s in fused.fused_prediction],labels=range(5))
        pd.DataFrame(cm,index=CLASS_ORDER,columns=CLASS_ORDER).to_csv(output/"fusion_at_0.5V_descriptive_confusion_matrix.csv")


def summarize_transfer_peaks(latency_root: Path, output: Path) -> None:
    """Keep TF Vpeak descriptive; one TF per class cannot enter file-level CV."""
    mapping = {"ecoli":"E. coli","sa":"Gram-positive","mutant":"MP-deficient mutant",
               "mr1":"MR-1","PA":"P. aeruginosa"}
    rows=[]
    for path in sorted((latency_root.parent/"TF").glob("TF-*.csv")):
        key=path.stem.removeprefix("TF-")
        label=mapping.get(key)
        if label is None:
            continue
        d=pd.read_csv(path).apply(pd.to_numeric,errors="coerce").dropna(subset=["GateV","DrainI"])
        if d.empty:
            continue
        # GateV is the instrument's reported gate terminal bias. Do not relabel it as Vgs.
        i=int(np.nanargmax(np.abs(d.DrainI.to_numpy(float))))
        rows.append({"label":label,"Vpeak_transfer_reported_gateV_V":float(d.GateV.iloc[i]),
                     "max_abs_DrainI_A":float(abs(d.DrainI.iloc[i])),"source_file":str(path),
                     "note":"descriptive only; not used as classifier input"})
    pd.DataFrame(rows).to_csv(output/"transfer_Vpeak_descriptive.csv",index=False)


def plot_fusion(output: Path, fused: pd.DataFrame) -> None:
    if fused.empty:
        return
    ordered=fused.set_index("label").loc[CLASS_ORDER].reset_index()
    probs=ordered[["fused_P_"+name for name in CLASS_ORDER]].to_numpy(float)
    truth=np.arange(len(CLASS_ORDER))
    guess=np.array([CLASS_ORDER.index(x) for x in ordered.fused_prediction])
    cm=confusion_matrix(truth,guess,labels=range(5))
    fig,axs=plt.subplots(1,2,figsize=(10.6,4.5),layout="constrained")
    for ax,matrix,title,fmt in [(axs[0],probs,"(a) Fused class probabilities","{:.2f}"),
                                (axs[1],cm,"(b) Fused decisions","{:d}")]:
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=1)
        for i in range(5):
            for j in range(5):
                val=matrix[i,j]
                ax.text(j,i,fmt.format(val),ha="center",va="center",fontsize=9,
                        color="white" if val>0.5 else "#1d2832")
        short=["Ecoli","Gram+","Mutant","MR-1","PA"]
        ax.set(xticks=np.arange(5),yticks=np.arange(5),xticklabels=short,yticklabels=short,
               xlabel="Predicted class",ylabel="True class",title=title)
    fig.suptitle("Periodic firing + latency at 0.5 V | descriptive condition-level fusion",fontsize=12)
    for ext in ["png","pdf","svg"]:
        fig.savefig(output/f"bacteria_fusion_0p5V_v9.{ext}",dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--firing", type=Path, default=FIRING)
    parser.add_argument("--latency", type=Path, default=LATENCY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    qc_dir = args.output/"annotated_traces"
    qc_dir.mkdir()
    torch.set_num_threads(4)
    metrics_all, all_predictions = [], []
    for modality, root in [("firing",args.firing),("latency",args.latency)]:
        traces = load_traces(modality,root)
        rows, cycle_rows, shapes = [], [], []
        for trace in traces:
            cycles, phase_list, status = detect_cycles(trace)
            row, shape = aggregate(trace,cycles,phase_list,status)
            row.update({"label":trace.label,"file":str(trace.path),"duration_s":float(trace.t[-1]-trace.t[0]),
                        "onset_s":status["onset_s"],"input_current_at_onset_uA":status["input_current_at_onset_uA"],
                        "noise_residual_mV":status["noise_residual_mV"]})
            rows.append(row)
            shapes.append(shape)
            for cy in cycles:
                cycle_rows.append({"file":str(trace.path),"label":trace.label,"bias_V":trace.bias,**cy})
            annotated_trace(trace,cycles,status,qc_dir/f"{modality}_{trace.path.parent.name}_{trace.path.stem}.png")
        table = pd.DataFrame(rows)
        table.to_csv(args.output/f"{modality}_file_features_all_biases.csv",index=False)
        pd.DataFrame(cycle_rows).to_csv(args.output/f"{modality}_accepted_cycles.csv",index=False)
        # Common-bias comparison prevents using a class-specific measurement range as an answer key.
        allowed = np.arange(0.1,0.71,0.1) if modality=="firing" else [0.45,0.5,0.55]
        selected = table.bias_V.round(2).isin(np.round(allowed,2))
        table = table.loc[selected].reset_index(drop=True)
        shapes = np.stack(shapes)[selected.to_numpy()]
        if modality == "firing":
            # Two mutant 0.5 V recordings represent one requested condition sample.
            duplicate = (table.label == "MP-deficient mutant") & np.isclose(table.bias_V,0.5)
            ids = np.flatnonzero(duplicate.to_numpy())
            if len(ids) == 2:
                merged = table.iloc[ids].select_dtypes(include="number").mean().to_dict()
                merged["firing_present"] = int(table.iloc[ids].firing_present.max())
                merged["label"] = "MP-deficient mutant"
                merged["file"] = " | ".join(table.iloc[ids].file)
                keep = ~duplicate
                joined_shape = np.median(shapes[ids],axis=0)
                table = pd.concat([table.loc[keep],pd.DataFrame([merged])],ignore_index=True)
                shapes = np.vstack([shapes[keep.to_numpy()],joined_shape[None,:]])
        table.to_csv(args.output/f"{modality}_classifier_features.csv",index=False)
        counts = table.label.value_counts()
        splits = min(5 if modality=="firing" else 3,int(counts.min()))
        # The two mutant 0.5 V files remain together even if they are technical repeats.
        condition_groups = table.label.astype(str) + "|" + table.bias_V.round(3).astype(str)
        folds = list(StratifiedGroupKFold(n_splits=splits,shuffle=True,random_state=FOLD_SEED).split(
            table, table.label, groups=condition_groups))
        explicit = FEATURES_LATENCY if modality == "latency" else FEATURES_EXPLICIT
        for method,feature_names in [("frequency_only",FEATURES_FREQUENCY),
                                     ("numeric",explicit),
                                     ("dual_cnn",explicit)]:
            model_name = method
            stats,pred = fit_predict(table,shapes,feature_names,method,folds,args.output,modality)
            stats["model"] = model_name
            pred["model"] = model_name
            metrics_all.append(stats)
            all_predictions.append(pred)
            print(modality,model_name,stats["accuracy"],stats["macro_f1"],flush=True)
        print(modality,"files",len(traces),"selected",len(table),"firing",int(table.firing_present.sum()),flush=True)
    pd.concat(all_predictions,ignore_index=True).to_csv(args.output/"all_predictions.csv",index=False)
    fused = fuse_common_bias(all_predictions,args.output)
    plot_overview(args.output,fused)
    summarize_transfer_peaks(args.latency,args.output)
    plot_fusion(args.output,fused)
    (args.output/"metrics.json").write_text(json.dumps(metrics_all,indent=2),encoding="utf-8")
    pd.DataFrame([{k:v for k,v in x.items() if k!="confusion_matrix"} for x in metrics_all]).to_csv(args.output/"metrics_summary.csv",index=False)
    (args.output/"run_config.json").write_text(json.dumps({"seed":FOLD_SEED,"min_prominence_V":MIN_PROM_V,
        "min_consecutive_cycles":MIN_CYCLES,"phase_points":PHASE_POINTS,"comparison_biases_firing_V":np.round(np.arange(0.1,0.71,0.1),2).tolist(),
        "comparison_biases_latency_V":[0.45,0.5,0.55],"evaluation_unit":"whole CSV file",
        "note":"All scores exploratory; two mutant 0.5 V firing records form one condition sample by mean numeric features and median waveform. Folds are not independent culture/device validation."},indent=2),encoding="utf-8")
    (args.output/"fusion_readme.md").write_text(
        "The 0.5 V fusion combines held-out, whole-file prediction probabilities for periodic firing and "
        "latency using an equal-weight geometric mean. The source recordings share a species and condition, "
        "but are not confirmed paired measurements from one specimen. Only five condition-level cases exist; "
        "the fused correct count is descriptive, not a cross-validated sample-level accuracy. The two mutant "
        "0.5 V firing records are merged into one condition sample before fitting. Other biases are not imputed or fused.\n",
        encoding="utf-8")
    print("OUTPUT",args.output,flush=True)

if __name__ == "__main__":
    main()
