"""
Quantitative comparison of Vp, Ip, FWHM, Vth response to cation
concentration.

Methods implemented
--------------------
1. Sensitivity analysis: linear regression of each variable against
   log10(concentration), per cation. The slope ("X per decade") is the
   same metric used to characterize ion-selective electrodes / OECT ion
   sensors, and is directly comparable to the Nernst limit:
        ~59.2 mV/decade  for a monovalent ion (25 C)
        ~29.6 mV/decade  for a divalent ion   (25 C)
   Sub-/super-Nernstian slopes point to non-ideal Donnan exclusion or
   specific (Hofmeister-type) ion binding rather than simple dilution.

2. R^2 of each linear log(C) fit: tells you where the "linear in
   log(concentration)" assumption is actually a good model (Vp/Vth/FWHM
   are usually well-behaved) versus where it breaks down (Ip is often
   closer to a power law / saturating response than a straight line in
   log(C)).

3. Pearson correlation matrix between Vp, Ip, FWHM, and Vth (pooled
   across all cations/concentrations): tests whether the observables
   move together as expected from the underlying electrochemistry
   (e.g. Vp and Vth both track the dedoping potential and should be
   positively correlated; Ip should anti-correlate with both).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import openpyxl

FILE = r"Vp Ip FWHM Vth all cations.xlsx"
VARIABLES = ["Vp", "Ip", "FWHM", "Vth"]

# Unit conversion so slopes are reported in human-scale units per decade
SCALE = {"Vp": 1000, "Ip": 1e6, "FWHM": 1000, "Vth": 1000}
UNITS = {"Vp": "mV/dec", "Ip": "uA/dec", "FWHM": "mV/dec", "Vth": "mV/dec"}

NERNST_MONOVALENT_MV = 59.2
NERNST_DIVALENT_MV = 29.6
VALENCE = {"Na": 1, "NH": 1, "Cho": 1, "Mg": 2}  # choline & NH4+ are monovalent


def load_tidy(path):
    """Flatten all sheets into one tidy DataFrame with a log-concentration column."""
    wb = openpyxl.load_workbook(path, data_only=True)
    records = []
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        header = rows[0]
        for r in rows[2:]:  # skip header row + units row
            if r[0] is None:
                continue
            rec = dict(zip(header, r))
            rec["Cation"] = ws.title
            records.append(rec)
    df = pd.DataFrame(records)
    df["logC"] = np.log10(df["Concentration"])
    return df


def compute_sensitivity(df):
    """Per-cation, per-variable slope and R^2 of variable ~ log10(concentration)."""
    cations = df["Cation"].unique()
    slope_mat = pd.DataFrame(index=cations, columns=VARIABLES, dtype=float)
    r2_mat = pd.DataFrame(index=cations, columns=VARIABLES, dtype=float)

    for cation in cations:
        sub = df[df.Cation == cation]
        for var in VARIABLES:
            slope, intercept, r, p, se = stats.linregress(sub["logC"], sub[var])
            slope_mat.loc[cation, var] = slope * SCALE[var]
            r2_mat.loc[cation, var] = r ** 2
    return slope_mat, r2_mat


def plot_heatmap(ax, matrix, title, cmap, annot_fmt, vmin=None, vmax=None,
                  cbar_label="", annot_matrix=None):
    """annot_matrix: optional separate DataFrame to draw as cell text
    (e.g. show real physical values while coloring by a normalized matrix)."""
    im = ax.imshow(matrix.values.astype(float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns)
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    ax.set_title(title)
    text_source = annot_matrix if annot_matrix is not None else matrix
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = text_source.values[i, j]
            ax.text(j, i, annot_fmt(val), ha="center", va="center",
                     color="black", fontsize=9)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)
    return im


def main():
    df = load_tidy(FILE)
    slope_mat, r2_mat = compute_sensitivity(df)
    corr = df[VARIABLES].corr(method="pearson")

    # Color slopes by z-score within each variable's column so the four
    # different units/scales are visually comparable; the cell text still
    # shows the real physical value.
    slope_z = (slope_mat - slope_mat.mean()) / slope_mat.std()

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

    plot_heatmap(
        axes[0], slope_z, "Sensitivity (slope vs. log\u2081\u2080[C])",
        cmap="RdBu_r",
        annot_fmt=lambda v: f"{v:.1f}",
        vmin=-2, vmax=2, cbar_label="z-score within variable",
        annot_matrix=slope_mat,  # show real slope values, colored by z-score
    )

    plot_heatmap(
        axes[1], r2_mat, "Goodness of fit (R\u00b2)",
        cmap="viridis", annot_fmt=lambda v: f"{v:.2f}",
        vmin=0, vmax=1, cbar_label="R\u00b2",
    )

    plot_heatmap(
        axes[2], corr, "Correlation between variables\n(pooled, all cations)",
        cmap="coolwarm", annot_fmt=lambda v: f"{v:.2f}",
        vmin=-1, vmax=1, cbar_label="Pearson r",
    )

    fig.tight_layout()
    fig.savefig("cation_analysis_heatmaps.png", dpi=200, bbox_inches="tight")
    print("Saved cation_analysis_heatmaps.png\n")

    # Console report: slopes vs Nernst limit
    print("Sensitivity vs. Nernst limit (Vth, Vp):")
    for cation in slope_mat.index:
        limit = NERNST_DIVALENT_MV if VALENCE.get(cation, 1) == 2 else NERNST_MONOVALENT_MV
        print(f"  {cation:>4s} (z={VALENCE.get(cation,1)}): "
              f"Vth slope = {slope_mat.loc[cation,'Vth']:.1f} mV/dec, "
              f"Vp slope = {slope_mat.loc[cation,'Vp']:.1f} mV/dec, "
              f"Nernst limit = {limit:.1f} mV/dec")

    print("\nSlope matrix (real units):")
    print(slope_mat.round(2).to_string())
    print("\nR^2 matrix:")
    print(r2_mat.round(3).to_string())
    print("\nCorrelation matrix:")
    print(corr.round(3).to_string())


if __name__ == "__main__":
    main()