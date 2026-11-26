import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# Physical constants
# --------------------------------------------------

q = 1.602e-19          # C
k = 1.381e-23          # J/K
T = 300                # K

# --------------------------------------------------
# Device parameters
# --------------------------------------------------

W = 1000e-6            # channel width (m)
L = 50e-6              # channel length (m)

Ci = 10e-9 / 1e-4      # 10 nF/cm² -> F/m²

Vd = 1.0               # drain voltage (V)
Vt = -5.0              # threshold voltage (V)

# --------------------------------------------------
# BBL parameters
# --------------------------------------------------

mu0 = 1e-6             # m²/Vs
sigma = 0.09           # eV

sigma_J = sigma * q

beta = 2.0
n0 = 1e21              # m^-3

# --------------------------------------------------
# Gate voltage sweep
# --------------------------------------------------

Vg = np.linspace(-20, 20, 200)

Id = np.zeros_like(Vg)

# --------------------------------------------------
# EGDM-like mobility
# --------------------------------------------------

for i, vg in enumerate(Vg):

    if vg <= Vt:
        continue

    n = Ci * (vg - Vt) / q

    disorder_factor = np.exp(
        -((2 * sigma_J) / (3 * k * T))**2
    )

    density_factor = np.exp(
        beta * np.sqrt(
            np.log(n / n0 + 1)
        )
    )

    mu = mu0 * disorder_factor * density_factor

    Id[i] = (
        (W / L)
        * mu
        * Ci
        * (vg - Vt)
        * Vd
    )

# --------------------------------------------------
# Plot
# --------------------------------------------------

plt.figure(figsize=(7,5))
plt.semilogy(Vg, np.abs(Id) + 1e-15)
plt.xlabel("Gate Voltage (V)")
plt.ylabel("Drain Current (A)")
plt.title("BBL Transfer Curve (EGDM-inspired)")
plt.grid(True)
plt.show()