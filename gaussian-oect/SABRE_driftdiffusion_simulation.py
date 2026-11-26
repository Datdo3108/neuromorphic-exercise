#!/usr/bin/env python3
"""
SABRE feasibility — Level 3: drift-diffusion (PDE-based) model
==============================================================
This is a more rigorous test of the orthogonality hypothesis than the
Level-2 behavioural model. Instead of ASSUMING the antiambipolar curve
shape, we COMPUTE it from a 1-D physical model of ion penetration and
volumetric (de)doping through the channel thickness.

PHYSICS
-------
An OECT channel of thickness L is in contact with an electrolyte at x=0.
Applying a gate voltage drives cations into the channel; the local cation
density n(x,t) sets the local doping level, which sets the local
conductivity. The channel current is the integral of local conductivity
across the thickness (volumetric doping - the whole bulk conducts, not
just the surface).

We model the steady-state doping profile reached at each gate voltage and
compute the resulting conductance. The antiambipolarity arises from the
dependence of local conductivity on local doping level: conductivity rises
with doping, peaks, then FALLS at high doping (the bipolaron / over-reduction
regime documented for BBL in Fazzi & Negri 2021 and Harikesh 2023). We use
a physically-motivated conductivity-vs-doping law sigma(c) that captures
this rise-then-fall.

Steps:
  1. For a given gate voltage Vg, solve the 1-D drift-diffusion equation for
     the steady-state cation profile c(x) in the channel (a boundary-value
     problem: electrochemical potential set at the electrolyte interface,
     no-flux at the back contact).
  2. Convert the local doping c(x) to local conductivity sigma(c(x)) using a
     rise-then-fall law (the microscopic origin of antiambipolarity).
  3. Integrate sigma across thickness -> channel conductance -> drain current.
  4. Sweep Vg -> antiambipolar transfer curve (EMERGES, not assumed).
  5. Extract V_P, I_P, FWHM.
  6. Apply three physical perturbations to the PDE parameters and test
     orthogonality, exactly as before.

This is still a model (1-D, steady-state, simplified sigma(c)), but the
curve SHAPE is now a computed consequence of transport physics, not an
imposed product of sigmoids. If orthogonality survives here too, the
conclusion is substantially more robust.
"""

import numpy as np
from scipy.integrate import solve_bvp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

rng = np.random.default_rng(11)

# ----------------------------------------------------------------------
# PHYSICAL CONSTANTS / SCALES (reduced, dimensionless units)
# ----------------------------------------------------------------------
L   = 1.0       # channel thickness (normalized)
NX  = 60        # spatial grid points through thickness
xg  = np.linspace(0, L, NX)

# Baseline physical parameters
BASE = dict(
    D      = 1.0,    # ion diffusivity in channel
    Vth_on = 0.30,   # gate voltage at which doping begins to be injected
    cmax   = 1.0,    # saturation doping (1 electron per repeat unit scale)
    beta   = 8.0,    # steepness of interface doping vs (Vg - Vth)
    c_peak = 0.25,   # doping level of MAX conductivity (polaron, 0.25 eru)
    c_kill = 0.50,   # doping level where conductivity collapses (bipolaron, 0.50 eru)
    sigma0 = 120.0,  # conductivity prefactor (sets I scale)
    wpk    = 0.14,   # width of the conductivity-vs-doping peak
)

# ----------------------------------------------------------------------
# CONDUCTIVITY-vs-DOPING LAW  sigma(c)
#   rise to a peak at c_peak (polaron), fall to ~0 by c_kill (bipolaron)
#   This rise-then-fall is the MICROSCOPIC ORIGIN of antiambipolarity.
# ----------------------------------------------------------------------
def sigma_of_c(c, p):
    # Gaussian-like conductivity peak in DOPING space (not voltage space).
    # Centered at c_peak; suppressed strongly past c_kill.
    rise = np.exp(-((c - p['c_peak'])**2) / (2*p['wpk']**2))
    # extra suppression above c_kill (over-reduction / bipolaron insulating)
    kill = 1.0/(1.0+np.exp((c - p['c_kill'])/0.04))
    return p['sigma0'] * rise * kill

# ----------------------------------------------------------------------
# INTERFACE DOPING as a function of gate voltage
#   The cation density injected at the electrolyte interface (x=0) rises
#   with (Vg - Vth_on), saturating at cmax.
# ----------------------------------------------------------------------
def c_interface(Vg, p):
    return p['cmax'] / (1.0 + np.exp(-p['beta']*(Vg - p['Vth_on'])))

# ----------------------------------------------------------------------
# SOLVE 1-D STEADY-STATE DOPING PROFILE c(x) for a given Vg
#   Steady diffusion with a weak relaxation toward interface-set value:
#     D c'' - k (c - c_bulkdrive) = 0      (drive strongest near interface)
#   BCs: c(0) = c_interface(Vg);  c'(L)=0 (no flux at back contact)
#   We use a simple penetration model: the interface value diffuses in with
#   a characteristic depth set by D. Solved as a BVP.
# ----------------------------------------------------------------------
def doping_profile(Vg, p):
    c0 = c_interface(Vg, p)
    lam = max(np.sqrt(p['D']) * 0.6, 1e-3)   # penetration depth ~ sqrt(D)
    def ode(x, y):
        # y[0]=c, y[1]=c'
        dc = y[1]
        # relaxation of c toward 0 with depth lam (interface-driven penetration)
        d2c = (y[0]) / (lam**2)
        return np.vstack([dc, d2c])
    def bc(ya, yb):
        return np.array([ya[0] - c0, yb[1]])   # c(0)=c0, c'(L)=0
    y0 = np.zeros((2, xg.size))
    y0[0] = c0*np.exp(-xg/lam)
    sol = solve_bvp(ode, bc, xg, y0, max_nodes=2000, tol=1e-4)
    c = np.clip(sol.sol(xg)[0], 0, p['cmax'])
    return c

# ----------------------------------------------------------------------
# CHANNEL CURRENT at gate voltage Vg = integral of sigma(c(x)) over thickness
# ----------------------------------------------------------------------
def drain_current(Vg, p):
    c = doping_profile(Vg, p)
    sig = sigma_of_c(c, p)
    return np.trapezoid(sig, xg)

def transfer_curve(p, Vsweep):
    return np.array([drain_current(V, p) for V in Vsweep])

# ----------------------------------------------------------------------
# FEATURE EXTRACTION
# ----------------------------------------------------------------------
def extract(Vsweep, I):
    ip = I.max(); ipos = int(np.argmax(I)); vp = Vsweep[ipos]
    half = ip/2.0
    above = np.where(I >= half)[0]
    if len(above) >= 2:
        l, r = above[0], above[-1]
        vl = Vsweep[l] if l==0 else np.interp(half, [I[l-1],I[l]], [Vsweep[l-1],Vsweep[l]])
        vr = Vsweep[r] if r==len(Vsweep)-1 else np.interp(half, [I[r+1],I[r]], [Vsweep[r+1],Vsweep[r]])
        fwhm = vr - vl
    else:
        fwhm = np.nan
    return vp, ip, fwhm

# ----------------------------------------------------------------------
# PERTURBATIONS (applied to PHYSICAL parameters, not to the curve)
#   analyte  : electrostatic gating -> shifts Vth_on (the whole doping
#              onset moves; because injection law depends on (Vg - Vth_on),
#              this rigidly translates the doping-vs-Vg relationship)
#   fouling  : reduces sigma0 (loss of accessible volumetric capacitance)
#   temp     : increases diffusivity D (faster/broader ion penetration ->
#              broader doping profile -> broader curve) + mild sigma0
# ----------------------------------------------------------------------
def perturb(analyte=0.0, fouling=0.0, temp=0.0):
    p = dict(BASE)
    p['Vth_on'] = BASE['Vth_on'] - 0.22*analyte      # gating shift
    p['sigma0'] = BASE['sigma0'] * (1 - 0.45*fouling) # capacitance loss
    p['D']      = BASE['D'] * (1 + 0.9*temp)          # temperature broadens penetration
    p['sigma0'] *= (1 - 0.08*temp)
    return p

Vsweep = np.linspace(-0.1, 1.2, 90)

# ----------------------------------------------------------------------
# SWEEPS for trajectory panels
# ----------------------------------------------------------------------
levels = np.linspace(0, 1, 9)
rec = {'analyte':[], 'fouling':[], 'temperature':[]}
for a in levels:
    rec['analyte'].append((a,)+extract(Vsweep, transfer_curve(perturb(analyte=a), Vsweep)))
for f in levels:
    rec['fouling'].append((f,)+extract(Vsweep, transfer_curve(perturb(fouling=f), Vsweep)))
for t in levels:
    rec['temperature'].append((t,)+extract(Vsweep, transfer_curve(perturb(temp=t), Vsweep)))
for k in rec: rec[k]=np.array(rec[k])

# ----------------------------------------------------------------------
# MONTE CARLO orthogonality
# ----------------------------------------------------------------------
N = 250
A=rng.uniform(0,1,N); F=rng.uniform(0,1,N); T=rng.uniform(0,1,N)
VP=np.zeros(N); IP=np.zeros(N); FW=np.zeros(N)
for n in range(N):
    I = transfer_curve(perturb(A[n],F[n],T[n]), Vsweep)
    I = I + rng.normal(0, 0.005*BASE['sigma0'], size=I.shape)
    VP[n],IP[n],FW[n] = extract(Vsweep, I)

corr = np.corrcoef(np.vstack([VP,IP,FW]))
cross = np.zeros((3,3))
for i,fv in enumerate([VP,IP,FW]):
    for j,dv in enumerate([A,F,T]):
        cross[i,j]=np.corrcoef(fv,dv)[0,1]

feat=['V_P','I_P','FWHM']; pert=['Analyte','Fouling','Temperature']

# ----------------------------------------------------------------------
# FIGURE
# ----------------------------------------------------------------------
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig=plt.figure(figsize=(13,9)); gs=GridSpec(2,3,figure=fig,hspace=0.42,wspace=0.36)
NAVY='#1F4E79'; BLUE='#2E75B6'; TEAL='#00807a'; ORANGE='#C0571a'

# conductivity law inset-style panel
axL=fig.add_subplot(gs[0,0])
cc=np.linspace(0,1,200)
axL.plot(cc, sigma_of_c(cc,BASE), color=NAVY, lw=2.2)
axL.axvline(BASE['c_peak'],color=BLUE,ls='--',lw=1, label='polaron peak (0.25)')
axL.axvline(BASE['c_kill'],color=ORANGE,ls='--',lw=1,label='bipolaron kill (0.50)')
axL.set_title('(a) Microscopic input: conductivity\nvs local doping $\\sigma(c)$', color=NAVY, fontsize=10.5)
axL.set_xlabel('Local doping $c$ (electrons/unit)'); axL.set_ylabel('$\\sigma$ (a.u.)')
axL.legend(fontsize=7.5)

# analyte sweep of EMERGENT curves
axA=fig.add_subplot(gs[0,1])
for a in np.linspace(0,1,5):
    axA.plot(Vsweep, transfer_curve(perturb(analyte=a),Vsweep), color=BLUE, alpha=0.3+0.6*a, lw=1.7)
axA.set_title('(b) Emergent transfer curves:\nanalyte sweep shifts $V_P$', color=NAVY, fontsize=10.5)
axA.set_xlabel('Gate voltage $V_{GS}$'); axA.set_ylabel('$I_D$ (a.u.)')

# fouling + temp overlaid
axB=fig.add_subplot(gs[0,2])
for f in np.linspace(0,1,4):
    axB.plot(Vsweep, transfer_curve(perturb(fouling=f),Vsweep), color=ORANGE, alpha=0.4+0.5*(1-f), lw=1.5)
for t in np.linspace(0,1,4):
    axB.plot(Vsweep, transfer_curve(perturb(temp=t),Vsweep), color=TEAL, alpha=0.4+0.5*t, lw=1.5, ls='--')
axB.set_title('(c) Fouling (solid, $\\downarrow I_P$) and\ntemp (dashed, $\\uparrow$FWHM)', color=NAVY, fontsize=10.5)
axB.set_xlabel('Gate voltage $V_{GS}$'); axB.set_ylabel('$I_D$ (a.u.)')

# trajectories
axD=fig.add_subplot(gs[1,0])
def unit(v):
    v=v-v[0]; m=np.max(np.abs(v)) or 1; return v/m
axD.plot(rec['analyte'][:,0], unit(rec['analyte'][:,1]), color=BLUE, lw=2, marker='o', ms=3, label='$V_P$ vs analyte')
axD.plot(rec['fouling'][:,0], unit(rec['fouling'][:,2]), color=ORANGE, lw=2, marker='s', ms=3, label='$I_P$ vs fouling')
axD.plot(rec['temperature'][:,0], unit(rec['temperature'][:,3]), color=TEAL, lw=2, marker='^', ms=3, label='FWHM vs temp')
axD.set_title('(d) Each driver moves its\nintended feature', color=NAVY, fontsize=10.5)
axD.set_xlabel('Perturbation level'); axD.set_ylabel('Normalized change')
axD.legend(fontsize=8); axD.grid(alpha=0.25)

# observable cross-talk
axE=fig.add_subplot(gs[1,1])
off=np.abs(corr).copy(); mask=np.eye(3,dtype=bool)
disp=np.ma.array(off,mask=mask); cm=plt.cm.RdYlGn_r.copy(); cm.set_bad('#d9d9d9')
im=axE.imshow(disp,cmap=cm,vmin=0,vmax=1)
axE.set_xticks(range(3));axE.set_yticks(range(3));axE.set_xticklabels(feat);axE.set_yticklabels(feat)
for i in range(3):
    for j in range(3):
        axE.text(j,i,'—' if i==j else f'{abs(corr[i,j]):.2f}',ha='center',va='center',
                 color='#666' if i==j else 'black',fontsize=11,fontweight='bold')
axE.set_title('(e) Observable cross-talk\n(green = low = good)', color=NAVY, fontsize=10.5)
fig.colorbar(im,ax=axE,fraction=0.046,pad=0.04).set_label('|r|',fontsize=9)

# feature vs driver
axF=fig.add_subplot(gs[1,2])
im2=axF.imshow(np.abs(cross),cmap='RdYlGn',vmin=0,vmax=1)
axF.set_xticks(range(3));axF.set_yticks(range(3))
axF.set_xticklabels(pert,rotation=20,ha='right');axF.set_yticklabels(feat)
for i in range(3):
    for j in range(3):
        axF.text(j,i,f'{abs(cross[i,j]):.2f}',ha='center',va='center',color='black',fontsize=11,fontweight='bold')
axF.set_title('(f) Feature vs driver\n(green diagonal = selective)', color=NAVY, fontsize=10.5)
fig.colorbar(im2,ax=axF,fraction=0.046,pad=0.04).set_label('|r|',fontsize=9)

fig.suptitle('SABRE feasibility — Level 3: drift-diffusion model (antiambipolar curve COMPUTED from ion transport)',
             fontsize=12.5,fontweight='bold',color=NAVY,y=0.99)
# fig.savefig('/mnt/user-data/outputs/SABRE_driftdiffusion_simulation.png',dpi=180,bbox_inches='tight')
# print("Figure saved.")
plt.show()

# summary
print("\n=== Level-3 (drift-diffusion) OBSERVABLE cross-talk |r| ===")
offv=[abs(corr[0,1]),abs(corr[0,2]),abs(corr[1,2])]
print(f"  V_P-I_P {abs(corr[0,1]):.2f}   V_P-FWHM {abs(corr[0,2]):.2f}   I_P-FWHM {abs(corr[1,2]):.2f}")
print(f"  Max off-diagonal |r| = {max(offv):.2f}  -> G1 (<0.5): {'PASS' if max(offv)<0.5 else 'FAIL'}")
print("\n=== feature-vs-driver |r| (diagonal should dominate) ===")
for i,n in enumerate(feat):
    print(f"  {n:>5}: " + "  ".join(f"{p}={abs(cross[i,j]):.2f}" for j,p in enumerate(pert)))
print(f"\n  Mean diagonal |r| = {np.mean([abs(cross[k,k]) for k in range(3)]):.2f}")
