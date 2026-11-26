"""
TIER-3b: Mixed n-type/p-type heterojunction OECT channel.

Same self-consistent Poisson-Boltzmann engine as the original single-material
(BBL) script, but the antiambipolar shape now comes from a DIFFERENT physical
mechanism: instead of one material's mobility collapsing at high doping
(polaron -> bipolaron), this is a BLEND/BILAYER of two independently-doping,
single-carrier-type regions sharing one gate:

  * a P-TYPE region: ON at V_G = 0, depletes (holes removed) as V_G rises
  * an N-TYPE region: OFF at V_G = 0, fills in (electrons added) as V_G rises

Both regions see the same self-consistent phi(z) direction from one shared
gate/electrolyte, so BOTH use gate_sign = +1; only the carrier sign and the
rest-state doping level differ between them (this is the same "carrier-sign /
rest-doping / gate-sign" framework used for the four enhancement/depletion
modes earlier).

Current must pass through both regions, so they act as two conductances IN
SERIES, not in parallel:

    G_total(V_G) = G_p(V_G) * G_n(V_G) / ( G_p(V_G) + G_n(V_G) )

This alone produces the antiambipolar (rise-then-fall) transfer curve: G_total
is bottlenecked by whichever region is currently less conductive, so it is
small at both extremes (Gn~0 at low Vg, Gp~0 at high Vg) and peaks near the
crossover where both regions are simultaneously in a moderately-doped state.
No bipolaron-style mobility collapse is used anywhere in this script -- the
peak is a genuine property of the two-channel series combination.

NUMERICAL NOTE: the domain uses N=401 nodes (vs. 141 in the single-material
script). The ohmic contact is Dirichlet-pinned at phi(1)=0, so a thin
near-contact layer never fully depletes; its (finite-difference) contribution
to the depth integral shrinks as the mesh is refined. At N=141 this leaves a
non-negligible residual "floor" in each channel's off-state conductance that
partially masks the peak; N=401 reduces it enough for a clean antiambipolar
curve at these parameters.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
CL = lambda x: np.clip(x, -40, 40)

# ---------------- physical units, same convention as the original script ----------------
K_B_eV = 8.617333262e-5   # Boltzmann constant, eV/K
T0_K = 298.15             # room temperature
def thermal_voltage_V(T_K=T0_K):
    """V_T = kT/q in volts (numerically = k_B*T in eV, for a single elementary charge)."""
    return K_B_eV * T_K

VT = thermal_voltage_V()   # ~0.0257 V at room temperature -- converts dimensionless
                            # Vg (in V_T units) to physical volts: V_G[V] = Vg * VT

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


# ---------------- electronic density closing Poisson (unchanged mechanism) ----------------
# This is the carrier that sets the self-consistent electrostatics (screening/
# doping profile), exactly as in the original script. It is intentionally kept
# separate from the "transport carrier" readout below (carrier_density),
# mirroring the same decoupled-readout simplification used for the earlier
# enhancement/depletion-mode scripts.
def electron_density(phi, n0=1e-2, nmax=None):
    raw_n = n0 * np.exp(CL(phi))
    if nmax is None:
        return raw_n
    return nmax * raw_n / (nmax + raw_n + 1e-30)

def electron_density_derivative(phi, n0=1e-2, nmax=None):
    raw_n = n0 * np.exp(CL(phi))
    if nmax is None:
        return raw_n
    return (nmax**2) * raw_n / (nmax + raw_n + 1e-30)**2


# ---------------- DC Poisson-Boltzmann doping solve (unchanged) ----------------
def solve_PB(Vg, N=401, lam=0.6, c0=1.0, n0=1e-2,
             eta_gate=0.95, Voffset=0.0, nmax=100.0,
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

        F = np.zeros(N)
        F[1:-1] = L2 * (phi[:-2] - 2 * phi[1:-1] + phi[2:]) + (c[1:-1] - n[1:-1])
        F[0] = phi[0] - Vsurf
        F[-1] = phi[-1]

        a[0] = 0; b[0] = 1; cc[0] = 0
        a[-1] = 0; b[-1] = 1; cc[-1] = 0

        bb = b.copy()
        bb[1:-1] = -2 * L2 - c[1:-1] - dndphi[1:-1]

        dphi = thomas(a, bb, cc, -F)
        phi = phi + np.clip(dphi, -1.0, 1.0)

        if np.max(np.abs(F[1:-1])) < tol:
            break

    c = c0 * np.exp(CL(-(phi - Vsurf)))
    n = electron_density(phi, n0=n0, nmax=nmax)
    return z, phi, c, n


# ---------------- transport-carrier readout for ONE region ----------------
# sign = +1 -> electron-like (n-type region):  rho = rho0 * exp(+phi), capped
# sign = -1 -> hole-like     (p-type region):  rho = rho0 * exp(-phi), capped
def carrier_density(phi, rho0, rho_max, sign):
    raw = rho0 * np.exp(CL(sign * phi))
    return rho_max * raw / (rho_max + raw + 1e-30)


def region_conductance(n_or_p, z, mu0=1.0):
    sig = mu0 * n_or_p               # no bipolaron collapse -- single carrier type
    return trapz(sig, z), sig


def transfer_region(Vg_grid, rho0, rho_max, sign, mu0=1.0,
                     N=401, lam=0.6, c0=1.0, n0=1e-2, eta_gate=0.95,
                     Voffset=0.0, nmax=100.0):
    """DC transfer curve of ONE region (p-type or n-type), reusing the shared
    Poisson-Boltzmann engine but reading out its own carrier population."""
    G = np.zeros_like(Vg_grid)
    phi0 = None
    for i, vg in enumerate(Vg_grid):
        z, phi, c, n = solve_PB(vg, N=N, lam=lam, c0=c0, n0=n0, nmax=nmax,
                                 eta_gate=eta_gate, Voffset=Voffset, phi0=phi0)
        phi0 = phi
        rho = carrier_density(phi, rho0, rho_max, sign)
        G[i], _ = region_conductance(rho, z, mu0=mu0)
    return G


def series_combine(Gp, Gn):
    """The whole antiambipolar mechanism for this device: the measured device
    conductance is bottlenecked by whichever region is less conductive."""
    return Gp * Gn / (Gp + Gn + 1e-9)


# ---------------- observables: same peak/FWHM extraction as the original ----------------
# Valid again here because series_combine() restores a genuine rise-then-fall
# peak (unlike the single-carrier enhancement/depletion scripts).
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

# p-type region: ON at rest (large rho0), depletes as Vg rises (sign=-1)
Gp = transfer_region(Vg, rho0=1000, rho_max=100.0, sign=-1, Voffset=-4.0)

# n-type region: OFF at rest (small rho0), fills in as Vg rises (sign=+1).
# Voffset_n controls WHERE this channel turns on relative to the p-channel --
# this is the main knob that sets V_P (see tuning note below).
Voffset_n = -4.0
Gn = transfer_region(Vg, rho0=1e-2, rho_max=100.0, sign=+1, Voffset=Voffset_n)

G0 = series_combine(Gp, Gn)
O0 = observables(Vg, G0)

print(f"Mixed n/p device: V_P={O0[0]*VT*1000:.0f} mV, I_P={O0[1]:.4f}, FWHM={O0[2]*VT*1000:.0f} mV")
print(f"(tuning note: Voffset_n={Voffset_n} was chosen so the n-channel crosses "
      f"the p-channel while the p-channel is still actively depleting, not "
      f"after it has already flattened out near its floor -- too negative an "
      f"offset pushes the crossover past the p-channel's floor and the peak "
      f"washes out into a plateau instead of a clean bell shape)")


# ================== FIGURE (same template/units convention as the original script) ==================
fig, axes = plt.subplots(2, 3, figsize=(13, 8))

ax = axes[0, 0]
# ax.plot(Vg * VT, Gp, "--", color="#C55A11", lw=1.6, label="$G_p$ (p-region, depleting)")
# ax.plot(Vg * VT, Gn, "--", color="#548235", lw=1.6, label="$G_n$ (n-region, filling)")
ax.plot(Vg * VT, G0, "k-", lw=2.4, label="$I$ (measured device)")
ax.axvline(O0[0] * VT, color="grey", ls=":", lw=1)
ax.set_xlabel("$V_G$ (V)")
ax.set_ylabel("Current (a.u.)")
ax.set_title("(A) Mixed n/p heterojunction transfer curve\nantiambipolar via series bottleneck")
ax.legend(fontsize=7)

ax = axes[1, 0]
ax.plot(Vg * VT, Gp, "--", color="#C55A11", lw=1.6, label="$G_p$ (p-region, depleting)")
ax.plot(Vg * VT, Gn, "--", color="#548235", lw=1.6, label="$G_n$ (n-region, filling)")
# ax.plot(Vg * VT, G0, "k-", lw=2.4, label="$I$ (measured device)")
ax.axvline(O0[0] * VT, color="grey", ls=":", lw=1)
ax.set_xlabel("$V_G$ (V)")
ax.set_ylabel("Current (a.u.)")
ax.set_title("(A) Mixed n/p heterojunction transfer curve\nantiambipolar via series bottleneck")
ax.legend(fontsize=7)

ax = axes[0, 1]
z, phi_p, c_p, _ = solve_PB(O0[0], Voffset=0.0)
rho_p = carrier_density(phi_p, 80.0, 100.0, -1)
z, phi_n, c_n, _ = solve_PB(O0[0], Voffset=Voffset_n)
rho_n = carrier_density(phi_n, 1e-2, 100.0, +1)
ax.plot(z, rho_p, color="#C55A11", lw=1.6, label="hole density (p-region)")
# ax.plot(z, rho_n, color="#548235", lw=1.6, label="electron density (n-region)")
ax.set_xlabel("depth $z$ (electrolyte $\\to$ contact)")
ax.set_ylabel("carrier density")
ax.set_title(f"(B) Self-consistent profiles at $V_P$ = {O0[0]*VT*1000:.0f} mV")
ax.legend(fontsize=7)

ax = axes[1, 1]
z, phi_p, c_p, _ = solve_PB(O0[0], Voffset=0.0)
rho_p = carrier_density(phi_p, 80.0, 100.0, -1)
z, phi_n, c_n, _ = solve_PB(O0[0], Voffset=Voffset_n)
rho_n = carrier_density(phi_n, 1e-2, 100.0, +1)
# ax.plot(z, rho_p, color="#C55A11", lw=1.6, label="hole density (p-region)")
ax.plot(z, rho_n, color="#548235", lw=1.6, label="electron density (n-region)")
ax.set_xlabel("depth $z$ (electrolyte $\\to$ contact)")
ax.set_ylabel("carrier density")
ax.set_title(f"(B) Self-consistent profiles at $V_P$ = {O0[0]*VT*1000:.0f} mV")
ax.legend(fontsize=7)

ax = axes[0, 2]
Gp_par = Gp + Gn  # WRONG combination, shown only for contrast
ax.plot(Vg * VT, G0, "k-", lw=2.2, label="series (this device)")
# ax.plot(Vg * VT, Gp_par, color="grey", ls="-.", lw=1.6, label="parallel (wrong: no clean peak)")
ax.set_xlabel("$V_G$ (V)")
ax.set_ylabel("Current (a.u.)")
ax.set_title("(C) Series vs. parallel combination")
ax.legend(fontsize=8)

ax = axes[1, 2]
Gp_par = Gp + Gn  # WRONG combination, shown only for contrast
# ax.plot(Vg * VT, G0, "k-", lw=2.2, label="series (this device)")
ax.plot(Vg * VT, Gp_par, color="grey", ls="-.", lw=1.6, label="parallel (wrong: no clean peak)")
ax.set_xlabel("$V_G$ (V)")
ax.set_ylabel("Current (a.u.)")
ax.set_title("(C) Series vs. parallel combination")
ax.legend(fontsize=8)

outpath_1 = r"mixed_np_antiambipolar-2.png"
plt.tight_layout()
plt.savefig(outpath(outpath_1), dpi=150, bbox_inches="tight")
print(f"Saved {outpath(outpath_1)}")


# ================== TEMPERATURE SWEEP ==================
# Reuses the mixed n/p series-conductance device above, but re-solves the DC
# transfer curve at several channel temperatures using the compact
# temperature model defined earlier in this file. eta_gate, Voffset, nmax,
# lam, and mu0 are all replaced by their T-dependent values; D_ion(T) is also
# recorded (it doesn't enter the DC solve, but it sets the transient
# ion-uptake timescale, so it's useful to see alongside the DC shift).
#
# The p- and n-region rest-doping offsets (-4.0 V and Voffset_n) from the
# room-temperature run above are kept as the T0 baseline; the temperature
# model's Voffset(T) is added on top as an apparent threshold drift.

T_list_C = [5, 25, 45, 65, 85]                  # deg C
T_list_K = [T_C + 273.15 for T_C in T_list_C]

sweep_results = []
for T_K in T_list_K:
    p = temperature_dependent_params(T_K)

    Gp_T = transfer_region(
        Vg, rho0=1000, rho_max=100.0, sign=-1,
        mu0=p["mu0"], lam=p["lam"], eta_gate=p["eta_gate"],
        Voffset=-4.0 + p["Voffset"], nmax=p["nmax"]
    )
    Gn_T = transfer_region(
        Vg, rho0=1e-2, rho_max=100.0, sign=+1,
        mu0=p["mu0"], lam=p["lam"], eta_gate=p["eta_gate"],
        Voffset=Voffset_n + p["Voffset"], nmax=p["nmax"]
    )

    G_T = series_combine(Gp_T, Gn_T)
    O_T = observables(Vg, G_T)
    sweep_results.append(dict(T_K=T_K, params=p, Gp=Gp_T, Gn=Gn_T, G=G_T, obs=O_T))

    print(f"T={T_K-273.15:5.1f} C: V_P={O_T[0]*VT*1000:6.0f} mV, "
          f"I_P={O_T[1]:.4f}, FWHM={O_T[2]*VT*1000:6.0f} mV, "
          f"D_ion/D_ion(25C)={p['D_ion']:.3f}, mu0/mu0(25C)={p['mu0']:.3f}")

Ts_C_arr = np.array([r["T_K"] for r in sweep_results]) - 273.15
Vp_arr = np.array([r["obs"][0] for r in sweep_results]) * VT * 1000     # mV
Ip_arr = np.array([r["obs"][1] for r in sweep_results])
FWHM_arr = np.array([r["obs"][2] for r in sweep_results]) * VT * 1000   # mV
Dion_arr = np.array([r["params"]["D_ion"] for r in sweep_results])
mu0_arr = np.array([r["params"]["mu0"] for r in sweep_results])
nmax_arr = np.array([r["params"]["nmax"] for r in sweep_results])
lam_arr = np.array([r["params"]["lam"] for r in sweep_results])

cmap = plt.cm.coolwarm
colors = cmap(np.linspace(0.1, 0.9, len(sweep_results)))

fig2, axes2 = plt.subplots(2, 3, figsize=(14, 8))

ax = axes2[0, 0]
for r, col in zip(sweep_results, colors):
    ax.plot(Vg * VT, r["G"], color=col, lw=2.0, label=f"{r['T_K']-273.15:.0f} $^\\circ$C")
ax.set_xlabel("$V_G$ (V)")
ax.set_ylabel("Current (a.u.)")
ax.set_title("(A) Device transfer curve vs. temperature")
ax.legend(fontsize=7, title="$T$")

ax = axes2[0, 1]
ax.plot(Ts_C_arr, Vp_arr, "o-", color="k")
ax.set_xlabel("$T$ ($^\\circ$C)")
ax.set_ylabel("$V_P$ (mV)")
ax.set_title("(B) Peak voltage vs. $T$")

ax = axes2[0, 2]
ax.plot(Ts_C_arr, Ip_arr, "o-", color="#C00000")
ax.set_xlabel("$T$ ($^\\circ$C)")
ax.set_ylabel("$I_P$ (a.u.)")
ax.set_title("(C) Peak current vs. $T$")

ax = axes2[1, 0]
ax.plot(Ts_C_arr, FWHM_arr, "o-", color="#548235")
ax.set_xlabel("$T$ ($^\\circ$C)")
ax.set_ylabel("FWHM (mV)")
ax.set_title("(D) Peak width vs. $T$")

ax = axes2[1, 1]
ax.plot(Ts_C_arr, Dion_arr, "o-", label="$D_{ion}/D_{ion}(25^\\circ C)$", color="#2E75B6")
ax.plot(Ts_C_arr, mu0_arr, "s-", label="$\\mu_0/\\mu_0(25^\\circ C)$", color="#BF8F00")
ax.set_xlabel("$T$ ($^\\circ$C)")
ax.set_ylabel("normalized Arrhenius factor")
ax.set_title("(E) Ion diffusion & mobility (Arrhenius)")
ax.legend(fontsize=7)

ax = axes2[1, 2]
ax.plot(Ts_C_arr, nmax_arr, "o-", label="$n_{max}$ (swelling)", color="#7030A0")
axb = ax.twinx()
axb.plot(Ts_C_arr, lam_arr, "s--", label="$\\lambda$ (screening)", color="#808080")
ax.set_xlabel("$T$ ($^\\circ$C)")
ax.set_ylabel("$n_{max}$")
axb.set_ylabel("$\\lambda$")
ax.set_title("(F) Swelling-driven doping capacity & screening length")
l1, lab1 = ax.get_legend_handles_labels()
l2, lab2 = axb.get_legend_handles_labels()
ax.legend(l1 + l2, lab1 + lab2, fontsize=7)

outpath_2 = r"mixed_np_antiambipolar_temperature_sweep-2.png"
plt.tight_layout()
plt.savefig(outpath(outpath_2), dpi=150, bbox_inches="tight")
print(f"Saved {outpath(outpath_2)}")
