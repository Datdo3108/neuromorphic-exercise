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

plt.tight_layout()
plt.savefig(outpath("mixed_np_antiambipolar.png"), dpi=150, bbox_inches="tight")
print(f"Saved {outpath('mixed_np_antiambipolar.png')}")
