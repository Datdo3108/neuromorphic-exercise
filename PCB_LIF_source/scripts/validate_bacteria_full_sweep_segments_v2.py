"""Technical within-record validation of full-voltage bacterial fingerprints.

The train and validation segments come from the same raw recordings. Scores
therefore measure within-record repeatability, not classification of new
cultures, devices or acquisition sessions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

import classify_bacteria_full_sweep as fingerprint

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "analysis" / "bacteria_full_sweep_segment_validation_20260929_v2"
V9 = ROOT / "analysis" / "bacteria_voltage_classifier_20260929_v9"
N_REPEATS = 30
HELD_OUT_FRACTION = 0.2
SEED = 20929


def numeric_trace(path: str, modality: str) -> tuple[np.ndarray, np.ndarray]:
    tcol, vcol = ("CH2 Time", "CH2 Voltage") if modality == "periodic" else ("Time", "DrainV")
    frame = pd.read_csv(path, low_memory=False)
    t = pd.to_numeric(frame[tcol], errors="coerce")
    v = pd.to_numeric(frame[vcol], errors="coerce")
    valid = t.notna() & v.notna()
    t, v = t[valid].to_numpy(float), v[valid].to_numpy(float)
    cuts = np.r_[0, np.flatnonzero(np.diff(t) <= 0)+1, len(t)]
    lo, hi = max(zip(cuts[:-1],cuts[1:]), key=lambda p:p[1]-p[0])
    return t[lo:hi], v[lo:hi]


def make_segments(source: Path) -> pd.DataFrame:
    pieces = []
    for modality, prefix in (("periodic","firing"),("latency","latency")):
        files = pd.read_csv(source/f"{prefix}_file_features_all_biases.csv")
        cycles = pd.read_csv(source/f"{prefix}_accepted_cycles.csv")
        for _, rec in files.iterrows():
            file_cycles = cycles.loc[cycles.file == rec.file].sort_values("start_s")
            common = {"file":rec.file,"label":rec.label,"modality":modality,
                      "bias_V":round(float(rec.bias_V),2),
                      "full_trace_onset_s":rec.onset_s,
                      "full_trace_onset_current_uA":rec.input_current_at_onset_uA}
            if len(file_cycles) >= 6:
                group_size = 5 if len(file_cycles) >= 10 else 3
                count = len(file_cycles)//group_size
                for i in range(count):
                    group = file_cycles.iloc[i*group_size:(i+1)*group_size]
                    row={**common,"segment_index":i,"segment_cycles":len(group),
                         "segment_start_s":float(group.start_s.min()),
                         "segment_end_s":float(group.end_s.max()),
                         "firing_present":1,
                         "baseline_V":float(group.Vvalley_spike_V.median()),
                         "Vpeak_spike_V":float(group.Vpeak_spike_V.median()),
                         "Vvalley_spike_V":float(group.Vvalley_spike_V.median()),
                         "amplitude_V":float(group.amplitude_V.median()),
                         "period_s":float(group.period_s.median()),
                         "frequency_Hz":float(group.frequency_Hz.median()),
                         "charge_10_90_s":float(group.charge_10_90_s.median()),
                         "reset_90_10_s":float(group.reset_90_10_s.median()),
                         "reset_charge_ratio":float(group.reset_charge_ratio.median()),
                         "halfwidth_fraction":float(group.halfwidth_fraction.median()),
                         "pulse_area_normalized":float(group.pulse_area_normalized.median()),
                         "period_cv":float(group.period_s.std()/group.period_s.mean()) if len(group)>2 else np.nan,
                         "onset_s":rec.onset_s,
                         "input_current_at_onset_uA":rec.input_current_at_onset_uA}
                    pieces.append(row)
                continue
            if int(rec.firing_present):
                # Not enough complete cycles to partition this recording; do
                # not fabricate validation segments from overlapping windows.
                continue
            t, v = numeric_trace(str(rec.file), modality)
            lo, hi = t[0]+0.1*(t[-1]-t[0]), t[0]+0.9*(t[-1]-t[0])
            starts = np.arange(lo, hi-10+1e-9, 10.0)
            for i, start in enumerate(starts):
                mask=(t>=start)&(t<start+10)
                if mask.sum()<10:
                    continue
                row={**common,"segment_index":i,"segment_cycles":0,
                     "segment_start_s":float(start-t[0]),
                     "segment_end_s":float(start+10-t[0]),
                     "firing_present":0,"baseline_V":float(np.median(v[mask])),
                     "onset_s":np.nan,"input_current_at_onset_uA":np.nan}
                for name in fingerprint.FEATURES[modality]:
                    row.setdefault(name,np.nan)
                pieces.append(row)
    result=pd.DataFrame(pieces)
    if result.empty:
        raise RuntimeError("No independent nonoverlapping segments were extracted")
    return result


def split_segments(segments: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    manifest=segments[["file","label","modality","bias_V","segment_index",
                       "segment_start_s","segment_end_s","segment_cycles"]].copy()
    manifest["role"]="train"
    for _, group in segments.groupby("file",sort=True):
        idx=group.index.to_numpy()
        if len(idx)<2:
            continue
        n=max(1, int(round(len(idx)*HELD_OUT_FRACTION)))
        n=min(n,len(idx)-1)
        manifest.loc[rng.choice(idx,size=n,replace=False),"role"]="validation"
    return manifest


def aggregate_profiles(segments: pd.DataFrame, manifest: pd.DataFrame,
                       role: str, include_onset: bool) -> pd.DataFrame:
    subset=segments.loc[manifest.role==role].copy()
    if subset.empty:
        return pd.DataFrame()
    rows=[]
    for (label,modality,bias), group in subset.groupby(["label","modality","bias_V"]):
        values={feature:pd.to_numeric(group[feature],errors="coerce").median()
                for feature in fingerprint.FEATURES[modality]}
        values["firing_present"]=int(group.firing_present.max())
        if modality=="latency" and not include_onset:
            values["onset_s"]=np.nan
            values["input_current_at_onset_uA"]=np.nan
        rows.append({"label":label,"modality":modality,"bias_V":float(bias),**values})
    return pd.DataFrame(rows)


def evaluate(segments: pd.DataFrame, out: Path) -> tuple[pd.DataFrame,pd.DataFrame]:
    predictions=[]
    first_manifest=None
    for repeat in range(N_REPEATS):
        rng=np.random.default_rng(SEED+repeat)
        manifest=split_segments(segments,rng)
        if repeat==0:
            first_manifest=manifest
            first_manifest.to_csv(out/"first_split_segment_manifest.csv",index=False)
        for variant in ("periodic_only","latency_only","combined_waveform","combined_onset"):
            include_onset=(variant=="combined_onset")
            train=aggregate_profiles(segments,manifest,"train",include_onset)
            val=aggregate_profiles(segments,manifest,"validation",include_onset)
            if variant == "periodic_only":
                train=train.loc[train.modality=="periodic"]
                val=val.loc[val.modality=="periodic"]
            elif variant == "latency_only":
                train=train.loc[train.modality=="latency"]
                val=val.loc[val.modality=="latency"]
            scales=fingerprint.feature_scales(train)
            for label in fingerprint.LABELS:
                query=val.loc[val.label==label]
                if query.empty:
                    continue
                score=fingerprint.classify(query,train,scales)
                best=score.iloc[0]
                predictions.append({"repeat":repeat,"variant":variant,"true_label":label,
                    "predicted_label":best.reference_class,"correct":int(best.reference_class==label),
                    "combined_distance":best.combined_distance,
                    "periodic_shared_biases":int(best.periodic_shared_biases),
                    "latency_shared_biases":int(best.latency_shared_biases),
                    "validation_periodic_biases":int((query.modality=="periodic").sum()),
                    "validation_latency_biases":int((query.modality=="latency").sum())})
    pred=pd.DataFrame(predictions)
    pred.to_csv(out/"segment_level_full_sweep_predictions.csv",index=False)
    summary=[]
    for variant,part in pred.groupby("variant"):
        per_repeat=part.groupby("repeat").correct.mean()
        cm=confusion_matrix(part.true_label,part.predicted_label,labels=fingerprint.LABELS)
        pd.DataFrame(cm,index=fingerprint.LABELS,columns=fingerprint.LABELS).to_csv(
            out/f"confusion_{variant}.csv")
        summary.append({"variant":variant,"repeats":len(per_repeat),
                        "evaluated_full_profiles":len(part),
                        "mean_accuracy":float(per_repeat.mean()),
                        "accuracy_sd_across_splits":float(per_repeat.std(ddof=1)),
                        "min_accuracy":float(per_repeat.min()),
                        "max_accuracy":float(per_repeat.max()),
                        "minimum_shared_periodic_biases":int(part.periodic_shared_biases.min()),
                        "minimum_shared_latency_biases":int(part.latency_shared_biases.min())})
    result=pd.DataFrame(summary)
    result.to_csv(out/"technical_validation_summary.csv",index=False)
    return pred,result


def plot_results(pred: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    fig, axes=plt.subplots(2,2,figsize=(11.5,9),layout="constrained")
    for ax, variant in zip(axes.flat,["periodic_only","latency_only","combined_waveform","combined_onset"]):
        part=pred.loc[pred.variant==variant]
        cm=confusion_matrix(part.true_label,part.predicted_label,labels=fingerprint.LABELS)
        norm=cm/np.maximum(cm.sum(axis=1,keepdims=True),1)
        ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=8,
                        color="white" if norm[i,j]>.5 else "#26333d")
        short=["Ecoli","Gram+","Mutant","MR-1","PA"]
        acc=float(summary.loc[summary.variant==variant,"mean_accuracy"].iloc[0])
        ax.set(xticks=np.arange(5),yticks=np.arange(5),xticklabels=short,yticklabels=short,
               xlabel="Predicted",ylabel="True",
               title=f"{variant.replace('_',' ')} | mean {acc:.1%}")
    fig.suptitle("All measured biases | within-record segment splits",fontsize=12)
    for ext in ("png","pdf","svg"):
        fig.savefig(out/f"full_sweep_segment_validation.{ext}",dpi=250)
    plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=V9)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--segments",type=Path,
                        help="Reuse an existing extracted-segment CSV from the same source data")
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory already has files: {args.output}")
    args.output.mkdir(parents=True,exist_ok=True)
    segments=pd.read_csv(args.segments) if args.segments else make_segments(args.source)
    segments.to_csv(args.output/"all_nonoverlapping_segments.csv",index=False)
    predictions,summary=evaluate(segments,args.output)
    plot_results(predictions,summary,args.output)
    (args.output/"run_config.json").write_text(json.dumps({"seed":SEED,"repeats":N_REPEATS,
        "held_out_fraction_per_source_file":HELD_OUT_FRACTION,"cycle_group_size":5,
        "short_record_cycle_group_size":3,"nonfiring_window_s":10,
        "evaluation_unit":"one combined full-voltage profile per species per random split",
        "meaning":"within-record technical segment repeatability; same original recordings in reference and query",
        "variants":["periodic_only","latency_only","combined_waveform","combined_onset"],
        "latency_shared_onset":"combined_onset reuses the one onset measurement per raw trace; other variants omit onset and its current",
        "reused_segment_csv":str(args.segments) if args.segments else None},
        indent=2),encoding="utf-8")
    print("Segments:",len(segments))
    print(summary.to_string(index=False))
    print("OUTPUT",args.output)


if __name__=="__main__":
    main()
