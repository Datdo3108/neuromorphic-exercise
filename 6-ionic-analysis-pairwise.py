"""
Pairwise comparison between cations: signed differences + an overall
distance matrix (with hierarchical clustering).

Common concentration points across ALL FOUR cations are 0.001, 0.01,
0.1 M (Cho has no data below 1e-3; NH has no data at 1 M) -- only these
are used, so every comparison is apples-to-apples at matched conditions.

Methods
-------
1. Signed pairwise difference (subtraction): for each variable, mean of
   (value_A - value_B) across the 3 shared concentrations, for every
   cation pair. Answers "how much higher/lower is ion A than ion B for
   this variable" in real, physical units.

2. Overall distance matrix: each cation is represented as a 12-dim
   vector (4 variables x 3 concentrations). Each column is z-scored
   across cations first (so Vp in volts and Ip in amps don't dominate
   just because of scale), then pairwise Euclidean distance is computed
   between cation vectors. Small distance = similar overall response
   profile; large distance = divergent behavior.

3. Hierarchical clustering (average linkage) on that distance matrix,
   shown as a dendrogram -- a quick visual test of which ions behave
   like a group vs. which one is the outlier.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram
import openpyxl

FILE = "Vp Ip FWHM Vth all cations.xlsx"
VARIABLES = ["Vp", "Ip", "FWHM", "Vth"]
COMMON_C = [0.001, 0.01, 0.1]  # concentrations present for every cation


def load_tidy(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    records = []
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        header = rows[0]
        for r in rows[2:]:
            if r[0] is None:
                continue
            rec = dict(zip(header, r))
            rec["Cation"] = ws.title
            records.append(rec)
    return pd.DataFrame(records)


def build_common_matrix(df):
    """Rows = cations, columns = (variable, concentration), values restricted
    to the concentrations shared by all cations."""
    sub = df[df["Concentration"].isin(COMMON_C)].copy()
    sub = sub.sort_values(["Cation", "Concentration"])
    pivot = sub.pivot_table(index="Cation", columns="Concentration", values=VARIABLES)
    return pivot  # MultiIndex columns: (variable, concentration)


def pairwise_diff_matrices(pivot):
    """One symmetric cation x cation matrix per variable: mean(A - B) over
    the shared concentrations."""
    cations = pivot.index.tolist()
    diffs = {}
    for var in VARIABLES:
        block = pivot[var]  # cations x concentrations
        n = len(cations)
        mat = pd.DataFrame(np.zeros((n, n)), index=cations, columns=cations)
        for a in cations:
            for b in cations:
                mat.loc[a, b] = (block.loc[a] - block.loc[b]).mean()
        diffs[var] = mat
    return diffs


def overall_distance_matrix(pivot):
    """Z-score each (variable, concentration) column across cations, then
    Euclidean distance between cation vectors."""
    z = (pivot - pivot.mean()) / pivot.std()
    dist = squareform(pdist(z.values, metric="euclidean"))
    return pd.DataFrame(dist, index=pivot.index, columns=pivot.index), z


def plot_diff_heatmaps(diffs):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, var in zip(axes, VARIABLES):
        mat = diffs[var]
        vmax = np.abs(mat.values).max()
        im = ax.imshow(mat.values, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns)
        ax.set_yticks(range(len(mat.index))); ax.set_yticklabels(mat.index)
        ax.set_title(f"{var}: row \u2212 column")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat.values[i,j]:.2g}", ha="center", va="center", fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Signed pairwise difference per variable (mean over shared concentrations)", y=1.05)
    fig.tight_layout()
    fig.savefig("cation_pairwise_diff.png", dpi=200, bbox_inches="tight")
    print("Saved cation_pairwise_diff.png")


def plot_distance_and_dendrogram(dist_df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    im = axes[0].imshow(dist_df.values, cmap="viridis")
    axes[0].set_xticks(range(len(dist_df.columns))); axes[0].set_xticklabels(dist_df.columns)
    axes[0].set_yticks(range(len(dist_df.index))); axes[0].set_yticklabels(dist_df.index)
    axes[0].set_title("Overall response distance\n(Euclidean, z-scored)")
    for i in range(dist_df.shape[0]):
        for j in range(dist_df.shape[1]):
            axes[0].text(j, i, f"{dist_df.values[i,j]:.2f}", ha="center", va="center",
                          color="white", fontsize=9)
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="distance")

    condensed = squareform(dist_df.values, checks=False)
    Z = linkage(condensed, method="average")
    dendrogram(Z, labels=dist_df.index.tolist(), ax=axes[1])
    axes[1].set_title("Hierarchical clustering\n(average linkage)")
    axes[1].set_ylabel("distance")

    fig.tight_layout()
    fig.savefig("cation_distance_dendrogram.png", dpi=200, bbox_inches="tight")
    print("Saved cation_distance_dendrogram.png")


def main():
    df = load_tidy(FILE)
    pivot = build_common_matrix(df)

    diffs = pairwise_diff_matrices(pivot)
    plot_diff_heatmaps(diffs)

    dist_df, z = overall_distance_matrix(pivot)
    plot_distance_and_dendrogram(dist_df)

    print("\nOverall distance matrix:")
    print(dist_df.round(2).to_string())
    print("\nExample: Vth pairwise difference (row - column), volts:")
    print(diffs["Vth"].round(3).to_string())


if __name__ == "__main__":
    main()