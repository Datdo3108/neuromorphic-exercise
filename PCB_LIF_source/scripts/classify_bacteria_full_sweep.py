"""Assemble and classify complete bacterial voltage fingerprints.

Uses the frozen v9 per-file extraction. Each species contributes one complete
periodic-firing sweep and one latency sweep. An optional independent query can
be classified against the five references without claiming a test accuracy.

Run with the project interpreter:
  .venv-oect/Scripts/python.exe scripts/classify_bacteria_full_sweep.py
  .venv-oect/Scripts/python.exe scripts/classify_bacteria_full_sweep.py --query-long path/to/query.csv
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

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "analysis" / "bacteria_voltage_classifier_20260929_v9"
DEFAULT_OUTPUT = ROOT / "analysis" / "bacteria_full_sweep_20260929_v1"
LABELS = ["E. coli", "Gram-positive", "MP-deficient mutant", "MR-1", "P. aeruginosa"]
MODALITIES = ("periodic", "latency")
BIAS_GRID = {"periodic": [round(x, 2) for x in np.arange(0, 1.201, 0.1)],
             "latency": [0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6]}
FEATURES = {
    "periodic": ["firing_present", "baseline_V", "Vpeak_spike_V", "Vvalley_spike_V",
                 "amplitude_V", "period_s", "frequency_Hz", "charge_10_90_s",
                 "reset_90_10_s", "reset_charge_ratio", "halfwidth_fraction",
                 "pulse_area_normalized", "period_cv"],
    "latency": ["firing_present", "onset_s", "input_current_at_onset_uA",
                "baseline_V", "Vpeak_spike_V", "Vvalley_spike_V", "amplitude_V",
                "period_s", "frequency_Hz", "charge_10_90_s", "reset_90_10_s"]
}
STATE_FEATURE = "firing_present"


def read_extracted(source: Path) -> pd.DataFrame:
    frames = []
    for modality, name in (("periodic", "firing_file_features_all_biases.csv"),
                           ("latency", "latency_file_features_all_biases.csv")):
        df = pd.read_csv(source / name)
        df["modality"] = modality
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def assemble_long(frame: pd.DataFrame) -> pd.DataFrame:
    """One observed condition per species/bias; duplicate scans are combined."""
    rows = []
    for modality in MODALITIES:
        part = frame.loc[frame.modality == modality]
        for (label, bias), group in part.groupby(["label", "bias_V"], sort=True):
            if label not in LABELS:
                continue
            bias = round(float(bias), 2)
            if bias not in BIAS_GRID[modality]:
                raise ValueError(f"Unexpected {modality} bias {bias} for {label}")
            values = {f: pd.to_numeric(group[f], errors="coerce").median()
                      for f in FEATURES[modality]}
            # A condition counts as firing when the source scans agree. A
            # disagreement is retained in the QC flag instead of hidden.
            state = pd.to_numeric(group[STATE_FEATURE], errors="coerce")
            values[STATE_FEATURE] = int(state.max())
            rows.append({"label": label, "modality": modality, "bias_V": bias,
                         "measured": 1, "source_count": len(group),
                         "source_files": " | ".join(group.file.astype(str)),
                         "state_disagreement": bool(state.nunique() > 1), **values})
    result = pd.DataFrame(rows).sort_values(["label", "modality", "bias_V"])
    if result.duplicated(["label", "modality", "bias_V"]).any():
        raise ValueError("Duplicate conditions survived aggregation")
    return result


def make_wide(long: pd.DataFrame) -> pd.DataFrame:
    """Full bias matrix, with explicit measured and firing flags at each bias."""
    rows = []
    for label in LABELS:
        one = long.loc[long.label == label]
        row = {"label": label}
        for modality in MODALITIES:
            for bias in BIAS_GRID[modality]:
                prefix = f"{modality}_bias{bias:.2f}V_"
                found = one.loc[(one.modality == modality) & np.isclose(one.bias_V, bias)]
                if len(found) > 1:
                    raise ValueError(f"More than one row for {label} {modality} {bias}")
                row[prefix + "measured"] = int(len(found) == 1)
                if len(found) == 0:
                    row[prefix + STATE_FEATURE] = np.nan
                    for feature in FEATURES[modality]:
                        if feature != STATE_FEATURE:
                            row[prefix + feature] = np.nan
                    continue
                rec = found.iloc[0]
                row[prefix + STATE_FEATURE] = int(rec[STATE_FEATURE])
                for feature in FEATURES[modality]:
                    if feature != STATE_FEATURE:
                        row[prefix + feature] = rec[feature]
        rows.append(row)
    return pd.DataFrame(rows)


def feature_scales(references: pd.DataFrame) -> dict[str, float]:
    scales = {}
    for modality in MODALITIES:
        part = references.loc[references.modality == modality]
        for feature in FEATURES[modality]:
            if feature == STATE_FEATURE:
                continue
            vals = pd.to_numeric(part[feature], errors="coerce").to_numpy(float)
            vals = vals[np.isfinite(vals)]
            if len(vals) < 2:
                scales[f"{modality}:{feature}"] = 1.0
                continue
            scale = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            if scale <= 1e-9:
                scale = float(np.std(vals))
            scales[f"{modality}:{feature}"] = scale if scale > 1e-9 else 1.0
    return scales


def modality_distance(query: pd.DataFrame, reference: pd.DataFrame, modality: str,
                      scales: dict[str, float]) -> tuple[float, int, int]:
    q = query.loc[query.modality == modality].set_index("bias_V")
    r = reference.loc[reference.modality == modality].set_index("bias_V")
    shared = sorted(set(q.index).intersection(r.index))
    if not shared:
        return np.nan, 0, 0
    bias_errors = []
    firing_match_count = 0
    for bias in shared:
        qrow, rrow = q.loc[bias], r.loc[bias]
        if isinstance(qrow, pd.DataFrame) or isinstance(rrow, pd.DataFrame):
            raise ValueError("Query/reference must have one row per bias")
        a, b = int(qrow[STATE_FEATURE]), int(rrow[STATE_FEATURE])
        firing_match_count += int(a == b)
        if a != b:
            # State mismatch has a clear meaning even when spike features are absent.
            bias_errors.append(2.0)
            continue
        if a == 0:
            # Both are nonfiring: use the baseline, not fabricated spike extrema.
            active_features = ["baseline_V"]
        else:
            active_features = [f for f in FEATURES[modality]
                               if f not in {STATE_FEATURE, "period_cv"}]
        differences = []
        for feature in active_features:
            x, y = qrow[feature], rrow[feature]
            if pd.notna(x) and pd.notna(y):
                z = (float(x) - float(y)) / scales[f"{modality}:{feature}"]
                differences.append(min(z*z, 25.0))
        if differences:
            bias_errors.append(float(np.mean(differences)))
    return float(np.mean(bias_errors)) if bias_errors else np.nan, len(shared), firing_match_count


def classify(query: pd.DataFrame, references: pd.DataFrame,
             scales: dict[str, float]) -> pd.DataFrame:
    rows = []
    for label in LABELS:
        ref = references.loc[references.label == label]
        periodic, npbias, nstate_p = modality_distance(query, ref, "periodic", scales)
        latency, nlbias, nstate_l = modality_distance(query, ref, "latency", scales)
        available = [value for value in (periodic, latency) if np.isfinite(value)]
        # Equal modality weight; each modality averages over all shared biases.
        distance = float(np.mean(available)) if available else np.inf
        rows.append({"reference_class": label, "periodic_distance": periodic,
                     "latency_distance": latency, "combined_distance": distance,
                     "periodic_shared_biases": npbias, "latency_shared_biases": nlbias,
                     "periodic_matching_states": nstate_p,
                     "latency_matching_states": nstate_l})
    return pd.DataFrame(rows).sort_values("combined_distance").reset_index(drop=True)


def plot_profiles(wide: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), layout="constrained")
    blues = ["#1879ae", "#db7c24", "#9751a6", "#278269", "#c64758"]
    for ax, modality, feature, title in [
        (axes[0, 0], "periodic", "firing_present", "(a) Firing state"),
        (axes[0, 1], "periodic", "Vpeak_spike_V", "(b) Spike peak"),
        (axes[0, 2], "periodic", "Vvalley_spike_V", "(c) Spike valley"),
        (axes[1, 0], "periodic", "period_s", "(d) Spike period"),
        (axes[1, 1], "periodic", "reset_charge_ratio", "(e) Reset / charge time"),
        (axes[1, 2], "latency", "input_current_at_onset_uA", "(f) Current at onset")]:
        biases = BIAS_GRID[modality]
        for i, (_, row) in enumerate(wide.iterrows()):
            values = [row[f"{modality}_bias{bias:.2f}V_{feature}"] for bias in biases]
            ax.plot(biases, values, marker="o", lw=1.2, ms=3.4,
                    color=blues[i], label=row.label)
        ax.set(xlabel="Applied bias (V)",
               ylabel="uA" if title.endswith("Current at onset") else
                      "V" if "peak" in title.lower() or "valley" in title.lower() else
                      "s" if "period" in title.lower() else "", title=title)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Complete measured voltage fingerprints", fontsize=14)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output / f"full_bias_fingerprints.{ext}", dpi=250)
    plt.close(fig)


def plot_distances(long: pd.DataFrame, scales: dict[str, float], output: Path) -> pd.DataFrame:
    all_rows = []
    for label in LABELS:
        q = long.loc[long.label == label]
        scores = classify(q, long, scales)
        scores.insert(0, "query_class", label)
        all_rows.append(scores)
    frame = pd.concat(all_rows, ignore_index=True)
    frame.to_csv(output / "reference_fingerprint_distances.csv", index=False)
    matrix = frame.pivot(index="query_class", columns="reference_class", values="combined_distance").loc[LABELS, LABELS]
    fig, ax = plt.subplots(figsize=(7.5, 6.2), layout="constrained")
    im = ax.imshow(matrix, cmap="Blues", vmin=0)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{matrix.iloc[i,j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set(xticks=np.arange(5), yticks=np.arange(5), xticklabels=LABELS,
           yticklabels=LABELS, xlabel="Reference fingerprint", ylabel="Measured fingerprint",
           title="Fingerprint distances (diagonal is self-comparison)")
    ax.tick_params(axis="x", rotation=35)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04, label="Mean normalized distance")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output / f"fingerprint_distance_matrix.{ext}", dpi=250)
    plt.close(fig)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE,
                        help="Directory containing the v9 all-bias extracted feature tables")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--query-long", type=Path,
                        help="Independent query CSV with modality,bias_V and feature columns")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output exists; use a new versioned directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    refs = assemble_long(read_extracted(args.source))
    wide = make_wide(refs)
    refs.to_csv(args.output / "all_measured_biases_long.csv", index=False)
    wide.to_csv(args.output / "five_complete_fingerprints_wide.csv", index=False)
    scales = feature_scales(refs)
    (args.output / "feature_scales.json").write_text(json.dumps(scales, indent=2), encoding="utf-8")
    plot_profiles(wide, args.output)
    distances = plot_distances(refs, scales, args.output)
    if args.query_long:
        query = pd.read_csv(args.query_long)
        required = {"modality", "bias_V", STATE_FEATURE}
        if not required.issubset(query.columns):
            raise ValueError(f"Query requires columns: {sorted(required)}")
        if query.duplicated(["modality", "bias_V"]).any():
            raise ValueError("Query contains repeated modality/bias rows; aggregate first")
        scores = classify(query, refs, scales)
        scores.to_csv(args.output / "independent_query_ranking.csv", index=False)
        print("Query rank:", scores[["reference_class", "combined_distance"]].to_string(index=False))
    else:
        print("Five full-sweep fingerprints assembled. No independent query or valid accuracy estimate.")
    print("Periodic files represented:", int(refs.loc[refs.modality=="periodic", "source_count"].sum()))
    print("Latency files represented:", int(refs.loc[refs.modality=="latency", "source_count"].sum()))
    print("Nearest other-class reference per species:")
    for label in LABELS:
        near = distances.loc[(distances.query_class == label) &
                             (distances.reference_class != label)].nsmallest(1,"combined_distance").iloc[0]
        print(label, "->", near.reference_class, f"distance={near.combined_distance:.3f}")
    print("OUTPUT", args.output)


if __name__ == "__main__":
    main()
