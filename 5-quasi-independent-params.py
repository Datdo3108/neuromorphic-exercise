import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. DATA
# ============================================================

data = {
    "Electrolyte": [
        "LiCl", "KCl", "MgCl2", "NaCl",
        "CaCl2", "NH4Cl", "Choline"
    ],

    "Vp": [
        0.7, 0.71, 0.65, 0.71057,
        0.66084, 0.57135, 0.705
    ],

    "Ip": [
        8.98972E-5, 1.27953E-4, 1.54247E-4,
        8.58855E-5, 1.30865E-4, 1.51266E-5,
        3.50223E-5
    ],

    "FWHM": [
        0.40832, 0.41301, 0.38957, 0.43788,
        0.43278, 0.32982, 0.38961
    ],

    "Vth": [
        0.32146, 0.3069, 0.28415, 0.30071,
        0.30065, 0.27, 0.33282
    ]
}

df = pd.DataFrame(data)

parameters = ["Vp", "Ip", "FWHM", "Vth"]


# ============================================================
# 2. NORMALIZE EACH PARAMETER
#    Min-Max normalization: 0 → 1
# ============================================================

df_norm = df.copy()

for p in parameters:
    xmin = df[p].min()
    xmax = df[p].max()

    df_norm[p] = (df[p] - xmin) / (xmax - xmin)


# ============================================================
# 3. PLOT NORMALIZED VALUES
# ============================================================

plt.figure(figsize=(10, 6))

for p in parameters:
    plt.plot(
        df_norm["Electrolyte"],
        df_norm[p],
        marker="o",
        label=p
    )

plt.ylabel("Normalized value")
plt.xlabel("Electrolyte")
plt.title("Normalized Electrolyte Characteristics")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# 4. CALCULATE PAIRWISE SEPARABILITY
# ============================================================

scores = {}

for p in parameters:

    values = df_norm[p].values

    distances = []

    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            distances.append(abs(values[i] - values[j]))

    scores[p] = np.mean(distances)

print("\nAverage pairwise separability:")
for p, score in scores.items():
    print(f"{p:6s}: {score:.4f}")


# ============================================================
# 5. BAR PLOT OF SEPARABILITY
# ============================================================

plt.figure(figsize=(7, 5))

plt.bar(
    scores.keys(),
    scores.values()
)

plt.ylabel("Mean normalized pairwise distance")
plt.xlabel("Parameter")
plt.title("Single-Parameter Electrolyte Separability")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


# ============================================================
# 6. PAIRWISE DISTANCE MATRIX FOR EACH PARAMETER
# ============================================================

for p in parameters:

    values = df_norm[p].values

    distance_matrix = np.zeros(
        (len(values), len(values))
    )

    for i in range(len(values)):
        for j in range(len(values)):
            distance_matrix[i, j] = abs(
                values[i] - values[j]
            )

    distance_df = pd.DataFrame(
        distance_matrix,
        index=df["Electrolyte"],
        columns=df["Electrolyte"]
    )

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        distance_df,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    plt.title(f"{p} — Pairwise Separability")
    plt.tight_layout()
    plt.show()