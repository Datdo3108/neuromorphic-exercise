"""
N-TYPE DEPLETION-MODE OECT channel (vertical / through-film axis).

Physical picture:
  - Transport carrier = ELECTRONS. Boltzmann relation: n(z) = n0 * exp(+phi(z))
    (electrons pool where the electrostatic potential is HIGH -- fixed by charge sign).
  - Rest-state doping n0 is set LARGE (near the saturation cap n_max), so the
    channel is heavily n-doped and ON at V_G = 0.
  - gate_sign = -1: V_surf = -eta_gate*V_G, so INCREASING the applied V_G LOWERS
    the interfacial potential, which *removes* electrons (de-dopes the channel).
    This directional choice is not free -- it stands in for the material's
    actual redox potential relative to the reference electrode; a real n-type
    depletion-mode device is the one whose chemistry makes this the doping-
    removing direction.
  - No bipolaron mobility collapse: mu_e is held CONSTANT so the transfer
    curve is a monotonic single-carrier depletion curve, not an antiambipolar
    peak (which would need a competing collapse mechanism -- see the earlier
    Tier-3 antiambipolar script for that case).

GOVERNING EQUATIONS (dimensionless: potentials in V_T = kT/q, z in [0,1]):
  Poisson:   lambda^2 d2(phi)/dz2 = -( c - n )
  Cation:    c(z) = c0 * exp( -(phi - V_surf) )        [Boltzmann / DC limit]
  Electron:  n(z) = n0 * exp( +phi ),  saturably capped at n_max
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
CL = lambda x: np.clip(x, -40, 40)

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


# ---------------- electron density (saturable), rest doping large ----------------
def electron_density(phi, n0, nmax):
    # raw_n = n0 * np.exp(CL(phi))
    # return nmax * raw_n / (nmax + raw_n + 1e-30)
    raw_n = n0 * np.exp(CL(-phi))     # was CL(phi)
    # and its derivative gets a matching sign flip:
    return -(nmax**2) * raw_n / (nmax + raw_n + 1e-30)**2   # extra minus from d(-phi)/dphi

def electron_density_derivative(phi, n0, nmax):
    raw_n = n0 * np.exp(CL(phi))
    return (nmax**2) * raw_n / (nmax + raw_n + 1e-30)**2


# ---------------- DC Poisson-Boltzmann solve ----------------
def solve_PB(Vg, N=141, lam=0.12, c0=1.0, n0=80, nmax=100.0,
             eta_gate=0.95, Voffset=0.0, gate_sign=-1.0,
             phi0=None, tol=1e-9, itmax=200):

    z = np.linspace(0, 1, N)
    h = z[1] - z[0]

    # gate_sign = -1: increasing Vg LOWERS the interfacial potential -> de-dopes.
    Vsurf = gate_sign * eta_gate * Vg + Voffset

    phi = np.linspace(Vsurf, 0, N) if phi0 is None else phi0.copy()
    L2 = lam**2 / h**2

    for _ in range(itmax):
        c = c0 * np.exp(CL(-(phi - Vsurf)))
        n = electron_density(phi, n0, nmax)
        dndphi = electron_density_derivative(phi, n0, nmax)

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
    n = electron_density(phi, n0, nmax)
    return z, phi, c, n


# ---------------- conductance: constant mobility, no bipolaron collapse ----------------
def conductance(n, z, mu0=1.0):
    sig = mu0 * n
    return trapz(sig, z), sig


def transfer(Vg_grid, N=141, lam=0.12, c0=1.0, n0=80.0, nmax=100.0,
             mu0=1.0, eta_gate=0.95, Voffset=0.0, gate_sign=-1.0):
    G = np.zeros_like(Vg_grid)
    Q = np.zeros_like(Vg_grid)
    phi0 = None
    for i, vg in enumerate(Vg_grid):
        z, phi, c, n = solve_PB(vg, N=N, lam=lam, c0=c0, n0=n0, nmax=nmax,
                                 eta_gate=eta_gate, Voffset=Voffset,
                                 gate_sign=gate_sign, phi0=phi0)
        phi0 = phi
        G[i], _ = conductance(n, z, mu0=mu0)
        Q[i] = trapz(n, z)
    return G, Q


# ---------------- depletion-mode observables ----------------
def observables(Vg, G):
    """G_rest = on-current at Vg=0 (rest state). V_off = voltage where G first
    drops to half of G_rest. V_gm = voltage of steepest turn-off (min dG/dVg)."""
    Grest = G[0]
    half = Grest / 2

    ri = np.where(G <= half)[0]
    if len(ri):
        b = ri[0]
        if b == 0:
            Voff = Vg[0]
        else:
            Voff = Vg[b - 1] + (Vg[b] - Vg[b - 1]) * (G[b - 1] - half) / (G[b - 1] - G[b])
    else:
        Voff = Vg[-1]

    gm = np.gradient(G, Vg)
    Vgm = Vg[int(np.argmin(gm))]  # most negative slope = steepest turn-off

    return np.array([Grest, Voff, Vgm])


# ================== RUN ==================
Vg = np.linspace(0, 22, 100)   # magnitude of applied gate voltage, de-doping direction
G0, Q0 = transfer(Vg)
Grest, Voff, Vgm = observables(Vg, G0)

print(f"N-type depletion mode: G_rest(Vg=0)={Grest:.2f}, "
      f"V_off (half-current)={Voff:.2f}, V_gm (steepest turn-off)={Vgm:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

ax = axes[0]
ax.plot(Vg, G0, "k-", lw=2)
ax.axvline(Voff, color="grey", ls=":", lw=1, label="$V_{off}$ (half-$G_{rest}$)")
ax.axvline(Vgm, color="C0", ls="--", lw=1, label="$V_{gm}$ (steepest turn-off)")
ax.set_xlabel("$V_G$ (V_T units, de-doping direction)")
ax.set_ylabel("sheet $G$ (a.u.)")
ax.set_title("N-type depletion-mode transfer curve")
ax.legend(fontsize=8)

ax = axes[1]
z, phi, c, n = solve_PB(0.0)
ax.plot(z, n, "k-", lw=1.8, label="$n(z)$ at $V_G=0$ (ON)")
z, phi, c, n = solve_PB(Vg[-1])
ax.plot(z, n, "C0--", lw=1.8, label=f"$n(z)$ at $V_G={Vg[-1]:.0f}$ (OFF)")
ax.set_xlabel("depth $z$ (electrolyte $\\to$ contact)")
ax.set_ylabel("electron density $n(z)$")
ax.set_title("Doping profile: ON \u2192 OFF")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(outpath("ntype_depletion.png"), dpi=140)
print(f"Saved {outpath('ntype_depletion.png')}")
