"""
Electrolyte parameter separability analysis
=============================================

Question: if you only measured ONE parameter (Vp, Ip, FWHM, or Vth),
how well could you tell the 7 electrolytes apart?

Since there is only a single value per electrolyte (no replicate
measurements), we can't run a classic ANOVA F-test. Instead we use
three complementary, replicate-free ways of quantifying "separating
power" for a parameter:

1. Coefficient of variation (CV = std/mean) after z-scoring is not
   meaningful on its own (z-scoring forces std=1), so instead we look
   at the *raw* CV - how spread out the parameter is relative to its
   own scale.
2. Minimum pairwise gap (in standardized units): the closest two
   electrolytes for that parameter. This is the "worst case" - if the
   smallest gap is tiny, some pair of electrolytes is nearly
   indistinguishable using that parameter alone.
3. PCA loadings: how much each parameter contributes to the
   directions of largest overall variance across all electrolytes
   (a multivariate view of "importance").

All three are visualized together.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ---------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------
data = {
    "Electrolyte": ["LiCl", "KCl", "MgCl2", "NaCl", "CaCl2", "NH4Cl", "Choline"],
    "Vp":   [0.70000, 0.71000, 0.65000, 0.71057, 0.66084, 0.57135, 0.70500],
    "Ip":   [8.98972e-5, 1.27953e-4, 1.54247e-4, 8.58855e-5, 1.30865e-4, 1.51266e-5, 3.50223e-5],
    "FWHM": [0.40832, 0.41301, 0.38957, 0.43788, 0.43278, 0.32982, 0.38961],
    "Vth":  [0.32146, 0.30690, 0.28415, 0.30071, 0.30065, 0.27000, 0.33282],
}
df = pd.DataFrame(data).set_index("Electrolyte")
params = df.columns.tolist()

# ---------------------------------------------------------------
# 2. Standardize (z-score) each parameter across electrolytes
#    -> puts Vp, Ip, FWHM, Vth on a common scale so they're comparable
# ---------------------------------------------------------------
z = (df - df.mean()) / df.std(ddof=0)

# ---------------------------------------------------------------
# 3. Per-parameter separability metrics
# ---------------------------------------------------------------
raw_cv = (df.std(ddof=0) / df.mean()).abs()          # relative spread, own units
z_range = z.max() - z.min()                            # total spread once standardized


def min_pairwise_gap(col):
    vals = np.sort(col.values)
    return np.min(np.diff(vals))


min_gap = z.apply(min_pairwise_gap)                    # worst-case resolving power

separability = pd.DataFrame({
    "raw_CV": raw_cv,
    "z_range": z_range,
    "min_pairwise_gap (z)": min_gap,
})
separability_norm = separability / separability.max()  # 0-1 for easy comparison

# ---------------------------------------------------------------
# 4. PCA on standardized data -> multivariate contribution view
# ---------------------------------------------------------------
pca = PCA()
scores = pca.fit_transform(z.values)
loadings = pd.DataFrame(pca.components_.T, index=params,
                         columns=[f"PC{i+1}" for i in range(len(params))])
explained = pca.explained_variance_ratio_

# "overall contribution" = loading on PC1 & PC2 weighted by variance explained
overall_contribution = (loadings["PC1"].abs() * explained[0] +
                         loadings["PC2"].abs() * explained[1])
overall_contribution = overall_contribution / overall_contribution.sum()

print("Separability metrics (higher = better single-parameter discrimination):")
print(separability.round(4))
print("\nNormalized (0-1):")
print(separability_norm.round(3))
print("\nPCA explained variance ratio:", np.round(explained, 3))
print("\nPCA loadings:")
print(loadings.round(3))
print("\nOverall PCA-weighted contribution (sums to 1):")
print(overall_contribution.round(3))

# ---------------------------------------------------------------
# 5. Visualization
# ---------------------------------------------------------------
colors = plt.cm.tab10(np.linspace(0, 1, len(df.index)))
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# (a) Standardized parameter values per electrolyte - shows spread visually
ax = axes[0, 0]
x = np.arange(len(params))
width = 0.11
for i, (name, row) in enumerate(z.iterrows()):
    ax.bar(x + i * width, row.values, width, label=name, color=colors[i])
ax.set_xticks(x + width * (len(df.index) - 1) / 2)
ax.set_xticklabels(params)
ax.set_ylabel("z-score (standardized value)")
ax.set_title("(a) Standardized parameter values per electrolyte")
ax.axhline(0, color="gray", lw=0.8)
ax.legend(fontsize=8, ncol=2)

# (b) Separability score per parameter
ax = axes[0, 1]
sep_plot = separability_norm[["z_range", "min_pairwise_gap (z)"]]
sep_plot.plot(kind="bar", ax=ax, color=["#4C72B0", "#DD8452"])
ax.set_ylabel("Normalized score (0-1)")
ax.set_title("(b) Single-parameter separating power\n(z_range = total spread, min_gap = worst-case resolution)")
ax.set_xticklabels(sep_plot.index, rotation=0)
ax.legend(fontsize=8)

# (c) PCA loadings heatmap
ax = axes[1, 0]
im = ax.imshow(loadings.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(loadings.columns)))
ax.set_xticklabels(loadings.columns)
ax.set_yticks(range(len(params)))
ax.set_yticklabels(params)
for i in range(len(params)):
    for j in range(len(loadings.columns)):
        ax.text(j, i, f"{loadings.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
ax.set_title(f"(c) PCA loadings\n(PC1={explained[0]*100:.0f}% , PC2={explained[1]*100:.0f}% of variance)")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# (d) PCA biplot: electrolytes in PC1-PC2 space + parameter vectors
ax = axes[1, 1]
for i, name in enumerate(df.index):
    ax.scatter(scores[i, 0], scores[i, 1], color=colors[i], s=80, zorder=3)
    ax.annotate(name, (scores[i, 0], scores[i, 1]), textcoords="offset points",
                xytext=(6, 4), fontsize=9)
scale = np.abs(scores[:, :2]).max() * 1.2
for p in params:
    vx, vy = loadings.loc[p, "PC1"], loadings.loc[p, "PC2"]
    ax.arrow(0, 0, vx * scale, vy * scale, color="black", width=0.01,
              head_width=0.15, length_includes_head=True, zorder=2)
    ax.annotate(p, (vx * scale * 1.1, vy * scale * 1.1), fontsize=10,
                fontweight="bold", color="darkred")
ax.axhline(0, color="gray", lw=0.6)
ax.axvline(0, color="gray", lw=0.6)
ax.set_xlabel(f"PC1 ({explained[0]*100:.0f}%)")
ax.set_ylabel(f"PC2 ({explained[1]*100:.0f}%)")
ax.set_title("(d) PCA biplot: electrolytes + parameter directions")

plt.tight_layout()

import os
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "electrolyte_separability.png")
plt.savefig(out_path, dpi=200)
print(f"\nSaved figure to {out_path}")