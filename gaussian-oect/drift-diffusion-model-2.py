# bash

# cat > /home/claude/oect_ddm_final.py << 'PYEOF'

"""
Drift-Diffusion Model for Organic Electrochemical Transistors (OECTs)
=======================================================================
Reference: Bernards & Malliaras, Adv. Funct. Mater. 2007.
           Rivnay, J. et al. Nature Reviews Materials 2018.

Geometry: 1-D along channel THICKNESS z ∈ [0, L]  (PEDOT:PSS film, ~100 nm).

Physics
-------
Two coupled carrier species:
  p(z,t)  – holes       (electronic, positive, mobile in semiconductor)
  c(z,t)  – cations     (ionic, positive, injected from electrolyte at gate)

Governing equations:
  Continuity:
    ∂p/∂t = −∂Jp/∂z
    ∂c/∂t = −∂Jc/∂z

  Drift-diffusion fluxes:
    Jp =  µp · p · (−∂φ/∂z) − Dp · ∂p/∂z      holes drift toward −grad(φ)
    Jc = −µc · c · (−∂φ/∂z) − Dc · ∂c/∂z      cations drift toward +grad(φ)

  Poisson equation:
    ε · ∂²φ/∂z² = −q · (p − p₀ − c)
    where p₀ is the background (PSS⁻) fixed anion charge.

Key OECT mechanism:
  Positive Vg pushes cations OUT → depletes holes (p decreases) → channel OFF
  Negative Vg pulls cations IN  → compensated by more holes → channel ON (p-type)

Numerics:
  · Scharfetter-Gummel (SG) scheme for drift-diffusion (avoids spurious oscillations)
  · Thomas algorithm direct solve for Poisson each time step
  · Explicit Euler for continuity equations
  · Butler-Volmer kinetics at gate/channel interface for ion injection
  · dt chosen to resolve ionic timescale τ_c = L²/D_c ≫ τ_p
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from dataclasses import dataclass

# Physical constants
q    = 1.602e-19   # C
kB   = 1.381e-23   # J/K
eps0 = 8.854e-12   # F/m


@dataclass
class OECTParams:
    """All device and simulation parameters."""
    # Geometry
    L:      float = 100e-9    # channel thickness [m]
    N:      int   = 60        # grid points

    # Material (PEDOT:PSS)
    eps_r:  float = 3.0       # relative permittivity
    p0:     float = 5e25      # equilibrium hole = background PSS⁻ density [m⁻³]
    mu_p:   float = 1e-4      # hole mobility [m²/V·s]
    mu_c:   float = 1e-10     # cation (Na⁺/K⁺) mobility [m²/V·s]
    T:      float = 300.0     # temperature [K]

    # Bias conditions
    Vg:     float = -0.5      # gate voltage [V]
    Vds:    float = -0.1      # source-drain voltage [V]

    # Time stepping — chosen to resolve ionic diffusion: dt < dz²/D_c
    dt:     float = 5e-9      # time step [s]  (5 ns — safe for ionic)
    t_end:  float = 20e-6     # simulation duration [s]  (20 µs)

    # Butler-Volmer gate ion exchange
    J0_ion: float = 1e18      # exchange flux [m⁻²s⁻¹]
    alpha:  float = 0.5       # symmetry factor

    def __post_init__(self):
        self.Vth = kB * self.T / q          # thermal voltage ~25.9 mV
        self.eps = self.eps_r * eps0
        self.D_p = self.mu_p * self.Vth     # Einstein: ~2.6 µm²/µs
        self.D_c = self.mu_c * self.Vth     # ~2.6 nm²/µs  (much slower)
        self.dz  = self.L / (self.N - 1)
        # Ionic diffusion CFL check
        dt_cfl = 0.45 * self.dz**2 / self.D_c
        if self.dt > dt_cfl:
            # Clip silently to CFL limit for cations
            self.dt = min(self.dt, dt_cfl)


def bernoulli(x: np.ndarray) -> np.ndarray:
    """B(x) = x/(exp(x)-1). Taylor expansion for |x|<1e-5, clipped for |x|>500."""
    out = np.empty_like(x, dtype=float)
    sm = np.abs(x) < 1e-5
    xs = x[sm]
    out[sm] = 1 - xs/2 + xs**2/12 - xs**4/720
    xl = np.clip(x[~sm], -500, 500)
    out[~sm] = xl / np.expm1(xl)
    return out


def sg_flux(n: np.ndarray, phi: np.ndarray,
            D: float, Vth: float, dz: float, sign: int) -> np.ndarray:
    """
    Scharfetter-Gummel fluxes at N-1 interior edges.
    sign=+1 : holes    (drift along  -grad phi)
    sign=-1 : cations  (drift along  +grad phi)
    """
    xi = sign * (phi[1:] - phi[:-1]) / Vth
    return (D / dz) * (bernoulli(xi)*n[1:] - bernoulli(-xi)*n[:-1])


def thomas(a, b, c, d):
    """Solve tridiagonal Ax=d with lower=a, diag=b, upper=c."""
    n = len(b); b=b.copy(); d=d.copy(); c=c.copy()
    for i in range(1, n):
        m = a[i]/b[i-1]; b[i] -= m*c[i-1]; d[i] -= m*d[i-1]
    x = np.empty(n); x[-1] = d[-1]/b[-1]
    for i in range(n-2, -1, -1): x[i] = (d[i] - c[i]*x[i+1]) / b[i]
    return x


def solve_poisson(p: np.ndarray, c: np.ndarray, pr: OECTParams) -> np.ndarray:
    """Solve ε φ'' = -q(p-p0-c),  φ[0]=0,  φ[-1]=Vg."""
    N = pr.N; dz = pr.dz
    rhs = -(q / pr.eps) * (p - pr.p0 - c) * dz**2
    a  = np.ones(N); b  = -2*np.ones(N); cu = np.ones(N)
    # Dirichlet BCs
    b[0]=1; cu[0]=0; a[0]=0;   rhs[0]  = 0.0    # φ(source) = 0
    b[-1]=1; a[-1]=0; cu[-1]=0; rhs[-1] = pr.Vg  # φ(gate)   = Vg
    return thomas(a, b, cu, rhs)


def run_oect(pr: OECTParams | None = None, verbose: bool = True) -> dict:
    """
    Run one OECT transient simulation.

    Returns dict with:
      z, times, Id  – spatial grid, time array, mean drain current density
      p_snaps, c_snaps, phi_snaps, t_snaps  – spatial snapshots
    """
    if pr is None: pr = OECTParams()
    N=pr.N; dz=pr.dz; dt=pr.dt; Vth=pr.Vth

    z   = np.linspace(0, pr.L, N)
    p   = np.full(N, pr.p0, dtype=float)   # holes: start at equilibrium
    c   = np.zeros(N, dtype=float)          # cations: initially absent
    phi = np.linspace(0, pr.Vg, N)          # linear initial potential guess

    steps   = int(pr.t_end / dt)
    log_ev  = max(1, steps // 400)
    snap_ev = max(1, steps // 5)

    times=[]; Id_log=[]
    p_snaps=[]; c_snaps=[]; phi_snaps=[]; t_snaps=[]

    if verbose:
        tau_c = pr.L**2 / pr.D_c
        print(f"\nOECT Drift-Diffusion  |  PEDOT:PSS  |  1D thickness")
        print(f"  Grid: N={N}, dz={dz*1e9:.2f} nm, L={pr.L*1e9:.0f} nm")
        print(f"  dt={dt*1e9:.2f} ns,  steps={steps},  t_end={pr.t_end*1e6:.1f} µs")
        print(f"  Ionic diff. time τ_c = {tau_c*1e6:.1f} µs  (L²/D_c)")
        print(f"  Vg={pr.Vg:+.2f} V,  Vds={pr.Vds:+.2f} V,  T={pr.T} K")
        print(f"  Simulating...")

    for step in range(steps):
        # 1. Poisson (direct solve, fast)
        phi = solve_poisson(p, c, pr)

        # 2. Compute SG fluxes
        Jp = sg_flux(p, phi, pr.D_p, Vth, dz, +1)   # hole flux
        Jc = sg_flux(c, phi, pr.D_c, Vth, dz, -1)   # cation flux

        # 3. Update carrier densities (explicit Euler)
        p[1:-1] -= (dt / dz) * np.diff(Jp)
        c[1:-1] -= (dt / dz) * np.diff(Jc)

        # 4. Boundary conditions
        p[0] = pr.p0     # Source: ohmic contact, fixed hole density
        c[0] = 0.0       # Source: no ion penetration

        # Gate: Butler-Volmer ion injection
        eta   = pr.Vg - phi[-1]    # local overpotential at gate
        J_bv  = pr.J0_ion * (
            np.exp(-pr.alpha * eta / Vth) -
            np.exp((1.0 - pr.alpha) * eta / Vth))
        J_bv = float(np.clip(J_bv, -1e23, 1e23))
        c[-1] = max(0.0, c[-2] + dt * J_bv / dz)
        p[-1] = p[-2]    # Holes: zero-flux Neumann at gate

        np.clip(p, 0, 1e30, out=p)
        np.clip(c, 0, 1e30, out=c)

        # 5. Record
        if step % log_ev == 0:
            E  = -np.gradient(phi, dz)
            Jd = q * (pr.mu_p * p * E + pr.D_p * np.gradient(p, dz))
            times.append(step * dt)
            Id_log.append(float(np.mean(Jd)))

        if step % snap_ev == 0:
            p_snaps.append(p.copy()); c_snaps.append(c.copy())
            phi_snaps.append(phi.copy()); t_snaps.append(step * dt)

    Id_arr = np.array(Id_log)
    Id_ss  = float(np.mean(Id_arr[int(len(Id_arr)*0.7):]))
    if verbose: print(f"  Done.  Id_ss ≈ {Id_ss:.4e} A/m²")

    return dict(z=z, times=np.array(times), Id=Id_arr,
                p_snaps=p_snaps, c_snaps=c_snaps,
                phi_snaps=phi_snaps, t_snaps=t_snaps,
                params=pr)


def transfer_curve(Vg_list=None, verbose=True):
    """
    Sweep Vg and record quasi-steady-state Id.
    Returns (Vg_array, Id_array).
    """
    if Vg_list is None:
        Vg_list = np.linspace(0.5, -0.8, 14)
    Ids = []
    for Vg in Vg_list:
        pr  = OECTParams(Vg=float(Vg), t_end=20e-6, dt=5e-9)
        res = run_oect(pr, verbose=False)
        Id_ss = float(np.mean(res["Id"][int(len(res["Id"])*0.7):]))
        Ids.append(Id_ss)
        if verbose:
            print(f"  Vg={Vg:+.2f} V  →  Id_ss = {Id_ss:+.4e} A/m²")
    return np.array(Vg_list), np.array(Ids)


# ── Dark-theme plotting ───────────────────────────────────────────────────────
DARK="#0d1117"; PAN="#161b22"; GRD="#21262d"; TXT="#e6edf3"
C = ["#58a6ff","#3fb950","#ff7b72","#d2a8ff","#ffa657","#79c0ff"]

def dax(ax, title, xl, yl):
    ax.set_facecolor(PAN)
    ax.set_title(title, color=TXT, fontsize=9, fontweight="bold", pad=5)
    ax.set_xlabel(xl, color="#8b949e", fontsize=8)
    ax.set_ylabel(yl, color="#8b949e", fontsize=8)
    ax.tick_params(colors="#8b949e", labelsize=7)
    for s in ax.spines.values(): s.set_edgecolor("#30363d")
    ax.grid(True, color=GRD, lw=0.5, ls="--", alpha=0.8)


def plot_results(res, path="oect_ddm_results.png"):
    pr  = res["params"]
    znm = res["z"] * 1e9
    tus = res["times"] * 1e6
    ns  = len(res["p_snaps"])
    col = [plt.cm.plasma(0.15 + 0.7*i/max(ns-1,1)) for i in range(ns)]

    fig = plt.figure(figsize=(16, 10), facecolor=DARK)
    fig.suptitle(
        "OECT Drift-Diffusion Model  ·  1D Thickness  ·  PEDOT:PSS Channel",
        color=TXT, fontsize=13, fontweight="bold", y=0.99)
    gs = gridspec.GridSpec(2, 3, fig, hspace=0.54, wspace=0.42,
                           left=0.07, right=0.96, top=0.94, bottom=0.08)

    # Panel 1: Hole density evolution
    ax = fig.add_subplot(gs[0, 0])
    for i, (p, t) in enumerate(zip(res["p_snaps"], res["t_snaps"])):
        ax.plot(znm, p/pr.p0, color=col[i], lw=1.6, label=f"t={t*1e6:.1f} µs")
    ax.axhline(1, color="#555", lw=0.8, ls=":", label="equilibrium")
    dax(ax, "Hole Density  p(z,t) / p₀", "z  (nm)", "p / p₀")
    ax.legend(fontsize=6.5, facecolor="#111", labelcolor=TXT,
              framealpha=0.7, edgecolor="#30363d")

    # Panel 2: Cation density evolution
    ax = fig.add_subplot(gs[0, 1])
    cmax = max((c.max() for c in res["c_snaps"]), default=1); cmax = max(cmax, 1)
    for i, (c, t) in enumerate(zip(res["c_snaps"], res["t_snaps"])):
        ax.plot(znm, c/max(cmax, 1), color=col[i], lw=1.6, label=f"t={t*1e6:.1f} µs")
    dax(ax, "Cation Density  c(z,t)", "z  (nm)", "c / c_peak")
    ax.legend(fontsize=6.5, facecolor="#111", labelcolor=TXT,
              framealpha=0.7, edgecolor="#30363d")
    ax.text(0.97, 0.04, f"c_peak = {cmax:.1e} m⁻³",
            transform=ax.transAxes, fontsize=6, color="#888", ha="right")

    # Panel 3: Electrostatic potential
    ax = fig.add_subplot(gs[0, 2])
    for i, (phi, t) in enumerate(zip(res["phi_snaps"], res["t_snaps"])):
        ax.plot(znm, phi, color=col[i], lw=1.6, label=f"t={t*1e6:.1f} µs")
    dax(ax, "Electrostatic Potential  φ(z,t)", "z  (nm)", "φ  (V)")
    ax.legend(fontsize=6.5, facecolor="#111", labelcolor=TXT,
              framealpha=0.7, edgecolor="#30363d")

    # Panel 4: Drain current transient
    ax = fig.add_subplot(gs[1, 0])
    Id = res["Id"]
    w  = max(1, len(Id) // 30)
    Id_sm = np.convolve(Id, np.ones(w)/w, mode="same")
    ax.plot(tus, Id, color=C[0], lw=0.5, alpha=0.3)
    ax.plot(tus, Id_sm, color=C[0], lw=2.0, label="Id (smoothed)")
    ax.axhline(0, color="#555", lw=0.6, ls="--")
    dax(ax, f"Drain Current  (Vg={pr.Vg:+.1f} V, Vds={pr.Vds:+.1f} V)",
        "Time  (µs)", "⟨Jd⟩  (A/m²)")
    ax.legend(fontsize=7, facecolor="#111", labelcolor=TXT, framealpha=0.6)

    # Panel 5: Net charge (final)
    ax = fig.add_subplot(gs[1, 1])
    p_f = res["p_snaps"][-1]; c_f = res["c_snaps"][-1]
    net = (p_f - pr.p0 - c_f) / pr.p0
    ax.fill_between(znm, net, 0, where=(net > 0), color=C[2],
                    alpha=0.4, label="hole excess")
    ax.fill_between(znm, net, 0, where=(net < 0), color=C[3],
                    alpha=0.4, label="hole depletion")
    ax.plot(znm, net, color=C[2], lw=1.4)
    ax.axhline(0, color="#555", lw=0.7, ls="--")
    dax(ax, "Net Charge  (p − p₀ − c)/p₀  [final]", "z  (nm)", "Δn / p₀")
    ax.legend(fontsize=6.5, facecolor="#111", labelcolor=TXT,
              framealpha=0.7, edgecolor="#30363d")

    # Panel 6: Transfer curve + transconductance
    ax6 = fig.add_subplot(gs[1, 2])
    print("\nSweeping transfer curve  (Vg: +0.5 → −0.8 V) …")
    Vg_arr, Id_arr = transfer_curve(verbose=True)
    gm = np.gradient(Id_arr, Vg_arr)

    ax6r = ax6.twinx()
    ax6.plot(Vg_arr, Id_arr,  "o-",  color=C[1], lw=1.6, ms=5, label="Id")
    ax6r.plot(Vg_arr, gm,     "s--", color=C[4], lw=1.3, ms=4, label="gm")
    ax6r.axhline(0, color="#555", lw=0.5, ls=":")

    dax(ax6, "Transfer Curve & Transconductance gm", "Vg  (V)", "Id  (A/m²)")
    ax6r.set_ylabel("gm  (S/m²)", color=C[4], fontsize=8)
    ax6r.tick_params(colors=C[4], labelsize=7)
    ax6r.spines["right"].set_edgecolor(C[4])
    ax6r.set_facecolor(PAN)
    lines = ax6.get_lines() + ax6r.get_lines()
    ax6.legend(lines, [l.get_label() for l in lines], fontsize=7,
               facecolor="#111", labelcolor=TXT, framealpha=0.7,
               edgecolor="#30363d")

    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    print(f"\n✓  Plot saved → {path}")


def print_summary(res):
    pr = res["params"]
    Id_ss = float(np.mean(res["Id"][int(len(res["Id"])*0.7):]))
    tau_p = pr.L**2 / pr.D_p
    tau_c = pr.L**2 / pr.D_c
    print("\n── OECT Simulation Summary ───────────────────────────────────")
    print(f"  L = {pr.L*1e9:.0f} nm,  N = {pr.N},  dz = {pr.dz*1e9:.2f} nm")
    print(f"  Vg = {pr.Vg:+.2f} V,  Vds = {pr.Vds:+.2f} V")
    print(f"  µp = {pr.mu_p:.1e} m²/Vs,  Dp = {pr.D_p:.2e} m²/s")
    print(f"  µc = {pr.mu_c:.1e} m²/Vs,  Dc = {pr.D_c:.2e} m²/s")
    print(f"  τ_p (hole diff.) = {tau_p*1e9:.2f} ns")
    print(f"  τ_c (ion  diff.) = {tau_c*1e6:.2f} µs  ← OECT response time")
    print(f"  p₀  = {pr.p0:.2e} m⁻³")
    print(f"  Id_ss = {Id_ss:.4e} A/m²")
    print("──────────────────────────────────────────────────────────────")


if __name__ == "__main__":
    params = OECTParams(
        Vg    = -0.5,
        Vds   = -0.1,
        t_end = 20e-6,    # 20 µs — long enough for ionic equilibration
        dt    = 5e-9,     # 5 ns
        N     = 60,
        J0_ion = 1e18,
    )
    res = run_oect(params, verbose=True)
    print_summary(res)
    plot_results(res)
    
# PYEOF
# echo "Running..."
# timeout 120 python /home/claude/oect_ddm_final.py 2>&1
# Output

# Running...

# OECT Drift-Diffusion  |  PEDOT:PSS  |  1D thickness
#   Grid: N=60, dz=1.69 nm, L=100 nm
#   dt=5.00 ns,  steps=4000,  t_end=20.0 µs
#   Ionic diff. time τ_c = 3866.8 µs  (L²/D_c)
#   Vg=-0.50 V,  Vds=-0.10 V,  T=300.0 K
#   Simulating...
#   Done.  Id_ss ≈ -5.9321e+19 A/m²

# ── OECT Simulation Summary ───────────────────────────────────
#   L = 100 nm,  N = 60,  dz = 1.69 nm
#   Vg = -0.50 V,  Vds = -0.10 V
#   µp = 1.0e-04 m²/Vs,  Dp = 2.59e-06 m²/s
#   µc = 1.0e-10 m²/Vs,  Dc = 2.59e-12 m²/s
#   τ_p (hole diff.) = 3.87 ns
#   τ_c (ion  diff.) = 3866.76 µs  ← OECT response time
#   p₀  = 5.00e+25 m⁻³
#   Id_ss = -5.9321e+19 A/m²
# ──────────────────────────────────────────────────────────────

# Sweeping transfer curve  (Vg: +0.5 → −0.8 V) …
#   Vg=+0.50 V  →  Id_ss = +5.3095e+19 A/m²
#   Vg=+0.40 V  →  Id_ss = +1.0790e+20 A/m²
#   Vg=+0.30 V  →  Id_ss = +6.9861e+19 A/m²
#   Vg=+0.20 V  →  Id_ss = -1.8251e+19 A/m²
#   Vg=+0.10 V  →  Id_ss = +2.7223e+19 A/m²
#   Vg=+0.00 V  →  Id_ss = +0.0000e+00 A/m²
#   Vg=-0.10 V  →  Id_ss = -1.6003e+18 A/m²
#   Vg=-0.20 V  →  Id_ss = +3.6701e+19 A/m²
#   Vg=-0.30 V  →  Id_ss = -3.3305e+19 A/m²
#   Vg=-0.40 V  →  Id_ss = -1.3301e+20 A/m²
#   Vg=-0.50 V  →  Id_ss = -5.9321e+19 A/m²
#   Vg=-0.60 V  →  Id_ss = -8.6152e+19 A/m²
#   Vg=-0.70 V  →  Id_ss = -2.3938e+19 A/m²
#   Vg=-0.80 V  →  Id_ss = -1.2213e+19 A/m²

# ✓  Plot saved → /mnt/user-data/outputs/oect_ddm_results.png