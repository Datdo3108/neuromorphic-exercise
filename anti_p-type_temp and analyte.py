"""
TIER-3: A genuine 1-D drift-diffusion + Nernst-Planck + Poisson model of an
antiambipolar OECT channel (vertical / through-film axis), with:
  * DC transfer curve from a self-consistent Poisson-Boltzmann doping solve
    (the exact steady-state limit of the coupled Nernst-Planck system),
  * self-consistent phi / cation / electron profiles,
  * nonlinear volumetric capacitance C*(V_G) = dQ/dV_G,
  * TRANSIENT Nernst-Planck ion drift-diffusion (where transport genuinely acts),
  * the V_P / I_P / FWHM decoupling analysis with physically-mapped perturbations.

GOVERNING EQUATIONS (dimensionless: potentials in units of V_T = kT/q, z in [0,1],
time in units of tau = L^2 / D_ion). Node 0 = electrolyte interface, node N-1 = contact.

  Poisson:              lambda^2 d2(phi)/dz2 = -( z_c c + z_e n )
  Cation (z_c=+1):      dc/dt = -dJ_c/dz,   J_c = -D_c ( dc/dz + c dphi/dz )   [Nernst-Planck]
  Electron (z_e=-1):    dn/dt = -dJ_e/dz,   J_e = -D_e ( dn/dz - n dphi/dz )   [drift-diffusion]

DC steady state with a blocking contact for each carrier => zero flux => each carrier
Boltzmann-distributed (the rigorous DC limit): c = c0 exp(-(phi-Vg)), n = n0 exp(phi).
Poisson then closes the system. Electronic transport (lateral read-out) uses a
doping-dependent mobility mu_e(n) = mu0 / (1 + (n/n_bip)^p): mobility falls at high
carrier density (polaron -> insulating bipolaron), so integrated sheet conductance
G(V_G) = INT mu_e(n) n dz rises then falls -> the ANTIAMBIPOLAR (Gaussian) transfer curve.
This is the intrinsic-antiambipolarity mechanism of single-material n-type ladder
polymers (BBL, ref 7), i.e. WP1 route 1.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# ---------------- output directory ----------------
OUTDIR = Path(".")
OUTDIR.mkdir(parents=True, exist_ok=True)

def outpath(filename):
    return OUTDIR / filename


# ---------------- tridiagonal (Thomas) solver ----------------
def thomas(a, b, c, d):
    n = len(d)
    cp = np.zeros(n)
    dp = np.zeros(n)

    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]

    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m

    x = np.zeros(n)
    x[-1] = dp[-1]

    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]

    return x


CL = lambda x: np.clip(x, -40, 40)


# ---------------- electron density helper ----------------
# MODIFICATION 5:
# Original electron density:
#     n = n0 * exp(phi)
#
# Modified optional finite-site/saturation density:
#     raw_n = n0 * exp(phi)
#     n = nmax * raw_n / (nmax + raw_n)
#
# If nmax=None, the original model is recovered exactly.
#
# Important:
# nmax should not be too small. If nmax is too close to n_bip, the model cannot
# reach the highly doped transport-suppressed regime, and high-Vg turn-off becomes weak.
def electron_density(phi, n0=1e-2, nmax=None):
    raw_n = n0 * np.exp(CL(phi))

    if nmax is None:
        return raw_n

    return nmax * raw_n / (nmax + raw_n + 1e-30)


def electron_density_derivative(phi, n0=1e-2, nmax=None):
    """
    Derivative dn/dphi used in Newton's method.

    For n = raw_n = n0 exp(phi):
        dn/dphi = n

    For saturated n:
        n = nmax * raw_n / (nmax + raw_n)
        dn/dphi = nmax^2 * raw_n / (nmax + raw_n)^2
    """
    raw_n = n0 * np.exp(CL(phi))

    if nmax is None:
        return raw_n

    return (nmax**2) * raw_n / (nmax + raw_n + 1e-30)**2


# ---------------- DC Poisson-Boltzmann doping solve ----------------
# MODIFICATION 2:
# Original boundary condition:
#     phi(0) = Vg
#
# Modified boundary condition:
#     phi(0) = Vsurf = eta_gate * Vg + Voffset
#
# eta_gate = 1.0 recovers the original code.
# eta_gate < 1.0 means only part of the applied gate voltage effectively reaches
# the electrolyte/channel interface.
def solve_PB(Vg, N=141, lam=0.12, c0=1.0, n0=1e-2,
             eta_gate=0.95, Voffset=0.0, nmax=None,
             phi0=None, tol=1e-9, itmax=200):

    z = np.linspace(0, 1, N)
    h = z[1] - z[0]

    Vsurf = eta_gate * Vg + Voffset

    phi = np.linspace(Vsurf, 0, N) if phi0 is None else phi0.copy()
    L2 = lam**2 / h**2

    for _ in range(itmax):
        c = c0 * np.exp(CL(-(phi - Vsurf)))
        n = electron_density(phi, n0=n0, nmax=nmax)
        dndphi = electron_density_derivative(phi, n0=n0, nmax=nmax)

        a = np.full(N, L2)
        b = np.full(N, -2 * L2)
        cc = np.full(N, L2)

        # Newton residual:
        # F = L2*(phi_{i-1}-2phi_i+phi_{i+1}) + (c-n)
        F = np.zeros(N)
        F[1:-1] = L2 * (phi[:-2] - 2 * phi[1:-1] + phi[2:]) + (c[1:-1] - n[1:-1])

        # Dirichlet BCs
        F[0] = phi[0] - Vsurf
        F[-1] = phi[-1]

        a[0] = 0
        b[0] = 1
        cc[0] = 0

        a[-1] = 0
        b[-1] = 1
        cc[-1] = 0

        # dF/dphi_i = -2L2 - c - dn/dphi
        bb = b.copy()
        bb[1:-1] = -2 * L2 - c[1:-1] - dndphi[1:-1]

        dphi = thomas(a, bb, cc, -F)
        phi = phi + np.clip(dphi, -1.0, 1.0)

        if np.max(np.abs(F[1:-1])) < tol:
            break

    c = c0 * np.exp(CL(-(phi - Vsurf)))
    n = electron_density(phi, n0=n0, nmax=nmax)

    return z, phi, c, n


def conductance(n, z, n_bip=3.0, p=2.0, mu0=1.0):
    # sig = mu0 * n / (1 + (n / n_bip)**p)
    sig = mu0 * n
    return trapz(sig, z), sig


def transfer(Vg_grid, N=141, lam=0.12, c0=1.0, n0=1e-2,
             n_bip=3.0, p=2.0, off=0.0, mu0=1.0,
             eta_gate=0.95, Voffset=0.0, nmax=None):

    G = np.zeros_like(Vg_grid)
    Q = np.zeros_like(Vg_grid)
    phi0 = None

    for i, vg in enumerate(Vg_grid):
        z, phi, c, n = solve_PB(
            vg + off,
            N=N,
            lam=lam,
            c0=c0,
            n0=n0,
            eta_gate=eta_gate,
            Voffset=Voffset,
            nmax=nmax,
            phi0=phi0
        )

        phi0 = phi  # warm start

        G[i], _ = conductance(
            n,
            z,
            n_bip=n_bip,
            p=p,
            mu0=mu0
        )

        Q[i] = trapz(n, z)

    return G, Q


def observables(Vg, G):
    k = int(np.argmax(G))
    Ip = G[k]
    Vp = Vg[k]
    half = Ip / 2

    li = np.where(G[:k] <= half)[0]
    if len(li):
        a = li[-1]
        lx = Vg[a] + (Vg[a + 1] - Vg[a]) * (half - G[a]) / (G[a + 1] - G[a])
    else:
        lx = Vg[0]

    ri = np.where(G[k:] <= half)[0]
    if len(ri):
        bb = k + ri[0]
        rx = Vg[bb - 1] + (Vg[bb] - Vg[bb - 1]) * (half - G[bb - 1]) / (G[bb] - G[bb - 1])
    else:
        rx = Vg[-1]

    return np.array([Vp, Ip, rx - lx])


# ---------------- TRANSIENT Nernst-Planck (ion drift-diffusion) ----------------
def transient(Vg, D_ion=1.0, c0=1.0, n0=1e-2, N=141, lam=0.12,
              T=1.2, nsteps=2500,
              eta_gate=0.95, Voffset=0.0, nmax=None):
    """Step gate 0 -> Vg at t=0; evolve cation Nernst-Planck with fast-electron
       Boltzmann + Poisson each step. Returns time and doping charge Q_e(t)."""

    z = np.linspace(0, 1, N)
    h = z[1] - z[0]
    L2 = lam**2 / h**2

    # start from equilibrium at Vg=0
    _, phi, c, n = solve_PB(
        0.0,
        N=N,
        lam=lam,
        c0=c0,
        n0=n0,
        eta_gate=eta_gate,
        Voffset=Voffset,
        nmax=nmax
    )

    dt = 0.25 * h * h / D_ion
    ts = []
    Qs = []

    Vsurf = eta_gate * Vg + Voffset

    def poisson(c):
        ph = phi.copy()

        for _ in range(30):
            nn = electron_density(ph, n0=n0, nmax=nmax)
            dnndphi = electron_density_derivative(ph, n0=n0, nmax=nmax)

            F = np.zeros(N)
            F[1:-1] = L2 * (ph[:-2] - 2 * ph[1:-1] + ph[2:]) + (c[1:-1] - nn[1:-1])
            F[0] = ph[0] - Vsurf
            F[-1] = ph[-1]

            a = np.full(N, L2)
            bb = np.full(N, -2 * L2)
            cc = np.full(N, L2)

            a[0] = 0
            bb[0] = 1
            cc[0] = 0

            a[-1] = 0
            bb[-1] = 1
            cc[-1] = 0

            bb[1:-1] = -2 * L2 - dnndphi[1:-1]

            dph = thomas(a, bb, cc, -F)
            ph = ph + np.clip(dph, -1, 1)

            if np.max(np.abs(F[1:-1])) < 1e-8:
                break

        return ph

    phi = poisson(c)

    for s in range(nsteps):
        # Scharfetter-Gummel-style flux for cation (z=+1) at faces i+1/2
        dphi = np.diff(phi)

        def B(x):
            return np.where(np.abs(x) < 1e-10, 1 - x / 2, x / np.expm1(x))

        Jf = -(D_ion / h) * (B(-dphi) * c[1:] - B(dphi) * c[:-1])
        Jf_full = np.zeros(N + 1)
        Jf_full[1:-1] = Jf

        # reservoir at electrolyte face: keep c[0] pinned, update interior
        dc = -(Jf_full[1:] - Jf_full[:-1]) / h

        c = c + dt * dc
        c[0] = c0
        c = np.clip(c, 0, None)

        phi = poisson(c)

        ts.append(s * dt)
        Qs.append(trapz(electron_density(phi, n0=n0, nmax=nmax), z))

    return np.array(ts), np.array(Qs)

# ---------------- temperature-dependent compact model ----------------
# This block adds a temperature-aware compact model.
# It is not a full thermo-electrochemical simulation, but it introduces
# physically motivated temperature dependences for:
#   1) thermal voltage V_T = k_B T / q
#   2) ion diffusion D_ion(T) using Arrhenius law
#   3) electronic mobility / hopping transport mu0(T) using Arrhenius law
#   4) polymer swelling using an empirical linear factor
#   5) apparent threshold / surface-potential drift using an empirical coefficient
#
# Parameters such as activation energies and swelling coefficients should be
# treated as tunable/fitting parameters unless experimentally calibrated.

K_B_eV = 8.617333262e-5   # Boltzmann constant in eV/K
T0_K = 298.15             # reference temperature, 25 degC

def thermal_voltage_mV(T_K):
    """
    Thermal voltage:
        V_T = k_B T / q

    In eV units, k_B*T has units of eV, which is numerically equal to volts
    for a single elementary charge. Therefore:
        V_T(V) = K_B_eV * T_K
    """
    return 1000.0 * K_B_eV * T_K


def arrhenius_ratio(T_K, Ea_eV, T_ref=T0_K):
    """
    Arrhenius-type temperature dependence normalized to T_ref:

        X(T) / X(T_ref) = exp[-Ea/kB * (1/T - 1/T_ref)]

    For positive Ea, X increases when T increases.
    """
    return np.exp(-Ea_eV / K_B_eV * (1.0 / T_K - 1.0 / T_ref))


def temperature_dependent_params(
    T_K,
    eta_gate_ref=1.0,
    Voffset_ref=0.0,
    nmax_ref=100.0,
    lam_ref=0.12,
    mu0_ref=1.0,
    p_ref=2.0,
    D_ion_ref=1.0,
    Ea_ion_eV=0.20,
    Ea_hop_eV=0.08,
    alpha_swelling_per_K=0.002,
    beta_eta_per_K=-0.0003,
    dVth_mV_per_K=-0.05,
    gamma_broadening_per_K=0.025
):
    """
    Return temperature-dependent compact parameters.

    Notes:
    - Ea_ion_eV controls ion diffusion activation.
    - Ea_hop_eV controls electronic hopping / mobility activation.
    - alpha_swelling_per_K is an empirical swelling coefficient.
    - beta_eta_per_K is an empirical gate-coupling change due to interface/electrolyte changes.
    - dVth_mV_per_K gives an apparent threshold/surface-potential drift.
    - gamma_broadening_per_K phenomenologically broadens the antiambipolar curve at higher T.
    """

    dT = T_K - T0_K

    # 1) Thermal voltage
    VT_mV_T = thermal_voltage_mV(T_K)

    # 2) Ion diffusion: Arrhenius-type increase with temperature
    D_ion_T = D_ion_ref * arrhenius_ratio(T_K, Ea_ion_eV)

    # 3) Electronic mobility / hopping transport: Arrhenius-type
    mu0_T = mu0_ref * arrhenius_ratio(T_K, Ea_hop_eV)

    # 4) Polymer swelling: empirical linear factor
    # Higher temperature may increase ion accessibility / swelling.
    swelling = 1.0 + alpha_swelling_per_K * dT
    swelling = max(swelling, 0.5)  # avoid nonphysical negative/too-small factor

    # Use swelling to modify finite doping capacity.
    # This is phenomenological: more swelling -> more accessible doping sites.
    nmax_T = nmax_ref * swelling

    # If the channel effectively swells thicker, the normalized screening length can change.
    # Here we use a mild inverse scaling as an empirical compact correction.
    lam_T = lam_ref / swelling

    # 5) Effective gate coupling changes with T, phenomenological
    eta_gate_T = eta_gate_ref * (1.0 + beta_eta_per_K * dT)
    eta_gate_T = np.clip(eta_gate_T, 0.2, 1.2)

    # 6) Apparent threshold / surface-potential drift
    # Convert mV shift into dimensionless V_T units at temperature T.
    Voffset_T = Voffset_ref + (dVth_mV_per_K * dT) / VT_mV_T

    # 7) Temperature-induced broadening of mobility-degradation transition
    # Higher T may broaden DOS / hopping distribution; p becomes smaller.
    p_T = p_ref / (1.0 + gamma_broadening_per_K * dT)
    p_T = max(p_T, 0.5)

    return dict(
        T_K=T_K,
        VT_mV=VT_mV_T,
        D_ion=D_ion_T,
        mu0=mu0_T,
        nmax=nmax_T,
        lam=lam_T,
        eta_gate=eta_gate_T,
        Voffset=Voffset_T,
        p=p_T,
        swelling=swelling
    )
# ================== RUN ==================
Vg = np.linspace(0, 22, 100)
VT_mV = thermal_voltage_mV(T0_K)

# MODIFICATION 2 parameter:
# eta_gate = 1.0 recovers original ideal gate coupling.
# eta_gate < 1.0 weakens effective gating and can shift Vp to higher applied Vg.
eta_gate = 0.95
Voffset = 0.0

# MODIFICATION 5 parameter:
# nmax=None recovers original unlimited Boltzmann density.
# nmax too small weakens high-Vg turn-off.
# Recommended starting range: 50-200.
nmax = 100.0

G0, Q0 = transfer(
    Vg,
    eta_gate=eta_gate,
    Voffset=Voffset,
    nmax=nmax
)

O0 = observables(Vg, G0)

print(
    f"Baseline: V_P={O0[0] * VT_mV:.0f} mV, "
    f"I_P(G)={O0[1]:.3f}, "
    f"FWHM={O0[2] * VT_mV:.0f} mV"
)

print(f"eta_gate = {eta_gate}, Voffset = {Voffset}, nmax = {nmax}")
T_demo = temperature_dependent_params(
    T0_K + 15.0,
    eta_gate_ref=eta_gate,
    Voffset_ref=Voffset,
    nmax_ref=nmax
)

print(
    "Temperature demo at T = {:.1f} K: VT = {:.2f} mV, D_ion = {:.2f}, "
    "mu0 = {:.2f}, nmax = {:.1f}, eta_gate = {:.2f}, p = {:.2f}".format(
        T_demo["T_K"],
        T_demo["VT_mV"],
        T_demo["D_ion"],
        T_demo["mu0"],
        T_demo["nmax"],
        T_demo["eta_gate"],
        T_demo["p"]
    )
)

# perturbations -> physical parameters
def mV_to_dimless(mV):
    return mV / VT_mV
def transfer_pert(name, a):
    kw = dict(
        c0=1.0,
        n0=1e-2,
        n_bip=3.0,
        p=2.0,
        off=0.0,
        mu0=1.0,
        eta_gate=eta_gate,
        Voffset=Voffset,
        nmax=nmax
    )

    if name == "specific analyte":
        # analyte-induced apparent gate-voltage drift
        # 0.1 V = 100 mV = 100/VT_mV dimensionless V_T units
        kw["off"] = -(100.0 / VT_mV) * a

        # keep the original small mobility/current-related change
        kw["mu0"] = 1.0 + 0.10 * a

    elif name == "biofouling":
        kw["mu0"] = 1.0 - 0.50 * a

    elif name == "temperature":
        # Temperature perturbation now affects multiple physical/phenomenological factors.
        # a = 0 -> T0
        # a = 1 -> T0 + TEMP_DELTA_K
        TEMP_DELTA_K = 20.0
        T_K = T0_K + TEMP_DELTA_K * a

        Tpar = temperature_dependent_params(
            T_K,
            eta_gate_ref=eta_gate,
            Voffset_ref=Voffset,
            nmax_ref=nmax,
            lam_ref=0.12,
            mu0_ref=1.0,
            p_ref=2.0,
            D_ion_ref=1.0
        )

        # Important:
        # The transfer function expects dimensionless gate voltage in units of V_T.
        # For a fair comparison, keep the same physical Vg axis in mV,
        # then convert it to dimensionless Vg using the temperature-dependent V_T.
        Vg_mV_axis = Vg * VT_mV
        Vg_T = Vg_mV_axis / Tpar["VT_mV"]

        kw["lam"] = Tpar["lam"]
        kw["mu0"] = Tpar["mu0"]
        kw["p"] = Tpar["p"]
        kw["eta_gate"] = Tpar["eta_gate"]
        kw["Voffset"] = Tpar["Voffset"]
        kw["nmax"] = Tpar["nmax"]

        return transfer(Vg_T, **kw)[0]

    elif name == "non-specific gating":
        kw["off"] = -1.6 * a

    return transfer(Vg, **kw)[0]


perts = [
    "specific analyte",
    "biofouling",
    "temperature",
    "non-specific gating"
]

obs_names = ["V_P", "I_P", "FWHM"]

colors = dict(
    zip(
        perts,
        ["#2E75B6", "#C55A11", "#548235", "#7030A0"]
    )
)

S = np.zeros((4, 3))

for i, nm in enumerate(perts):
    S[i] = (
        observables(Vg, transfer_pert(nm, 0.5)) - O0
    ) / np.array([1.0, O0[1], O0[2]])

D = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12)
coh = D @ D.T
cond = np.linalg.cond(S)

print("Sensitivity (rows=pert, cols=V_P,I_P,FWHM):\n", np.round(S, 3))
print("cond(S) =", round(cond, 2))


# transient runs
t_b, Q_b = transient(
    8.0,
    D_ion=1.0,
    c0=1.0,
    eta_gate=eta_gate,
    Voffset=Voffset,
    nmax=nmax
)

# Temperature-dependent transient case
T_demo_K = T0_K + 15.0
T_demo = temperature_dependent_params(
    T_demo_K,
    eta_gate_ref=eta_gate,
    Voffset_ref=Voffset,
    nmax_ref=nmax,
    lam_ref=0.12,
    mu0_ref=1.0,
    p_ref=2.0,
    D_ion_ref=1.0
)

# Keep the same physical step gate as the original 8.0*VT_mV,
# then convert it into dimensionless V_T units at T_demo.
Vg_step_mV = 8.0 * VT_mV
Vg_step_T = Vg_step_mV / T_demo["VT_mV"]

t_T, Q_T = transient(
    Vg_step_T,
    D_ion=T_demo["D_ion"],
    c0=1.0,
    eta_gate=T_demo["eta_gate"],
    Voffset=T_demo["Voffset"],
    nmax=T_demo["nmax"],
    lam=T_demo["lam"]
)

t_f, Q_f = transient(
    8.0,
    D_ion=1.0,
    c0=0.6,
    eta_gate=eta_gate,
    Voffset=Voffset,
    nmax=nmax
)


# ================== FIGURE ==================
fig = plt.figure(figsize=(15, 8))

# (A) transfer curves
ax = fig.add_subplot(2, 4, 1)

ax.plot(
    Vg * VT_mV,
    G0,
    "k-",
    lw=2.2,
    label="baseline"
)

for nm in perts:
    ax.plot(
        Vg * VT_mV,
        transfer_pert(nm, 0.7),
        "--",
        color=colors[nm],
        lw=1.4,
        label=nm
    )

ax.set_title("(A) PNP transfer curve\n(intrinsic antiambipolar, BBL route)")
ax.set_xlabel("$V_G$ (mV)")
ax.set_ylabel("sheet $G$ (a.u.)")
ax.set_xlim(0, 400)
ax.legend(fontsize=6)


# (B) self-consistent profiles at peak
ax = fig.add_subplot(2, 4, 2)

z, phi, c, n = solve_PB(
    O0[0],
    eta_gate=eta_gate,
    Voffset=Voffset,
    nmax=nmax
)

ax.plot(
    z,
    phi,
    "b-",
    lw=1.8,
    label="$\\phi$ (V_T)"
)

ax.set_xlabel("depth $z$ (electrolyte$\\to$contact)")
ax.set_ylabel("$\\phi$", color="b")
ax.set_title("(B) Self-consistent profiles at $V_P$")

ax2 = ax.twinx()

ax2.plot(
    z,
    c,
    color="#C55A11",
    lw=1.4,
    label="cation $c$"
)

ax2.plot(
    z,
    n,
    color="#548235",
    lw=1.4,
    label="electron $n$"
)

ax2.set_ylabel("carrier density")
ax2.legend(fontsize=6, loc="upper right")


# (C) nonlinear volumetric capacitance
ax = fig.add_subplot(2, 4, 3)

Cstar = np.gradient(Q0, Vg)

ax.plot(
    Vg * VT_mV,
    Cstar,
    "m-",
    lw=1.8
)

ax.axvline(
    O0[0] * VT_mV,
    color="grey",
    ls=":",
    lw=1
)

ax.set_xlabel("$V_G$ (mV)")
ax.set_ylabel("$C^* = dQ/dV_G$ (a.u.)")
ax.set_title("(C) Nonlinear volumetric $C^*$\n(from PNP, not assumed constant)")
ax.set_xlim(0, 400)

# (D) transient Nernst-Planck kinetics
ax = fig.add_subplot(2, 4, 4)

ax.plot(
    t_b,
    Q_b / Q_b[-1],
    "k-",
    lw=1.8,
    label="baseline"
)

ax.plot(
    t_T,
    Q_T / Q_T[-1],
    color="#548235",
    lw=1.6,
    label="+temp (faster $D$)"
)

ax.plot(
    t_f,
    Q_f / Q_f[-1],
    color="#C55A11",
    lw=1.6,
    label="biofouling (low ion access)"
)

ax.set_xlabel("time  ($L^2/D_{ion}$)")
ax.set_ylabel("doping $Q_e(t)$ / final")
ax.set_title("(D) Transient ion drift-diffusion\n(where NP transport acts)")
ax.legend(fontsize=6)


# (E-G) observable responses
a_grid = np.linspace(0, 1, 7)

resp = {
    nm: np.array(
        [
            observables(Vg, transfer_pert(nm, a)) - O0
            for a in a_grid
        ]
    )
    for nm in perts
}

for oi, ttl in enumerate(["(E) $V_P$", "(F) $I_P$", "(G) FWHM"]):
    ax = fig.add_subplot(2, 4, 5 + oi)

    for nm in perts:
        sc = VT_mV if oi != 1 else 1.0

        ax.plot(
            a_grid,
            resp[nm][:, oi] * sc,
            color=colors[nm],
            lw=1.7,
            label=nm
        )

    ax.axhline(
        0,
        color="grey",
        lw=0.6
    )

    ax.set_xlabel("perturbation magnitude")

    unit = "mV" if oi != 1 else "a.u."

    ax.set_ylabel(f"$\\Delta${obs_names[oi]} ({unit})")
    ax.set_title(ttl)

    if oi == 0:
        ax.legend(fontsize=6)


# (H) sensitivity + coherence
ax = fig.add_subplot(2, 4, 8)

M = np.abs(S) / np.abs(S).max(axis=1, keepdims=True)

ax.imshow(
    M,
    cmap="viridis",
    aspect="auto"
)

ax.set_xticks(range(3))
ax.set_xticklabels(obs_names)

ax.set_yticks(range(4))
ax.set_yticklabels(perts, fontsize=7)

ax.set_title(f"(H) Normalised sensitivity\ncond(S) = {cond:.1f}")

for i in range(4):
    for j in range(3):
        ax.text(
            j,
            i,
            f"{M[i, j]:.2f}",
            ha="center",
            va="center",
            color="white" if M[i, j] < 0.6 else "black",
            fontsize=8
        )

plt.tight_layout()

plt.savefig(
    outpath("anti_p-type_pnp_eta_nmax.png"),
    dpi=150,
    bbox_inches="tight"
)

print(f"Saved {outpath('anti_p-type_pnp_eta_nmax.png')}")

