import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 1. Physical Constants
# -----------------------------
q = 1.602e-19
eps0 = 8.854e-14
eps_r = 3.0
epsilon = eps0 * eps_r

k_B = 1.381e-23
T = 300
V_T = k_B * T / q

mu_hole = 0.5
mu_ion = 1e-3

D_hole = mu_hole * V_T
D_ion = mu_ion * V_T

N_A = 2e20
C_electrolyte = 6e19

# -----------------------------
# 2. Grid
# -----------------------------
L = 5e-4
Nx = 100
dx = L / (Nx - 1)
x = np.linspace(0, L, Nx)

dt = 5e-10
N_steps = 3000

# -----------------------------
# 3. Bias
# -----------------------------
V_drain = -0.5
V_source = 0.0
V_gate = -0.3

# -----------------------------
# 4. Initialization
# -----------------------------
c_hole = np.ones(Nx) * N_A
c_ion = np.zeros(Nx)
phi = np.linspace(V_source, V_drain, Nx)

# -----------------------------
# 5. Fast Poisson (Thomas algo)
# -----------------------------
def solve_poisson(c_hole, c_ion):
    a = np.ones(Nx-1) / dx**2
    b = -2*np.ones(Nx) / dx**2
    c = np.ones(Nx-1) / dx**2
    d = np.zeros(Nx)

    rho = q * (c_hole + c_ion - N_A)
    d[1:-1] = -rho[1:-1] / epsilon

    # boundary
    b[0] = 1
    b[-1] = 1
    d[0] = V_source
    d[-1] = V_drain

    # forward elimination
    for i in range(1, Nx):
        w = a[i-1] / b[i-1]
        b[i] -= w * c[i-1]
        d[i] -= w * d[i-1]

    phi = np.zeros(Nx)
    phi[-1] = d[-1] / b[-1]

    for i in range(Nx-2, -1, -1):
        phi[i] = (d[i] - c[i] * phi[i+1]) / b[i]

    return phi

# -----------------------------
# 6. Simulation
# -----------------------------
print("Running OECT simulation...")

for step in range(N_steps):

    phi = solve_poisson(c_hole, c_ion)

    # Electric field
    E = -np.gradient(phi, dx)

    # Mid values
    c_h_mid = 0.5*(c_hole[1:] + c_hole[:-1])
    c_i_mid = 0.5*(c_ion[1:] + c_ion[:-1])
    E_mid = 0.5*(E[1:] + E[:-1])

    # gradients
    dc_h = np.diff(c_hole) / dx
    dc_i = np.diff(c_ion) / dx

    # flux
    J_h = c_h_mid * mu_hole * E_mid - D_hole * dc_h
    J_i = c_i_mid * mu_ion * E_mid - D_ion * dc_i

    # continuity
    c_hole[1:-1] -= dt * np.diff(J_h) / dx
    c_ion[1:-1]  -= dt * np.diff(J_i) / dx

    # boundaries
    c_hole[0] = N_A
    c_hole[-1] = N_A

    # ion injection (stable form)
    c_ion[0] = C_electrolyte * (1 / (1 + np.exp(-V_gate / V_T)))
    c_ion[-1] = c_ion[-2]

# -----------------------------
# 7. Current (physically correct)
# -----------------------------
E = -np.gradient(phi, dx)
dc_h = np.gradient(c_hole, dx)

J = q * (c_hole * mu_hole * E - D_hole * dc_h)

I_drain = J[-1]

print(f"Drain current density: {I_drain:.4e} A/cm^2")

# -----------------------------
# 8. Plot
# -----------------------------
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(x*1e4, phi)
plt.title("Potential")
plt.xlabel("x (µm)")
plt.ylabel("V")

plt.subplot(1,2,2)
plt.plot(x*1e4, c_hole, label="holes")
plt.plot(x*1e4, c_ion, label="ions")
plt.yscale("log")
plt.legend()
plt.title("Carrier density")

plt.tight_layout()
plt.show()