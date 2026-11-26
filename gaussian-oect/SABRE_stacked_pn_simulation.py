#!/usr/bin/env python3
"""
SABRE feasibility — Level 3b: STACKED p/n channel (series bilayer)
==================================================================
Tests whether a vertically stacked p/n channel decouples V_P and FWHM
better than a single antiambipolar material.

KEY DIFFERENCE FROM THE SINGLE-LAYER MODEL
-------------------------------------------
Single BBL film: the antiambipolar PEAK comes from ONE material whose
conductivity rises then falls with doping (sigma(c) peak). Because V_P and
FWHM are both set by that same sigma(c) law, they are physically coupled
(we measured |r|~0.54 in the single-layer drift-diffusion model).

Stacked p/n bilayer: two films share one electrolyte and carry current in
SERIES. Each layer turns on over a different gate-voltage range:
  - n-layer conducts when gate drives n-doping (one polarity range)
  - p-layer conducts when gate drives p-doping (opposite range)
The device only conducts where BOTH layers are simultaneously ON - the
OVERLAP WINDOW. Series resistances add, so current is throttled by the
weaker layer. The antiambipolar peak is this overlap window.

This gives INDEPENDENT design knobs:
  - threshold offset (dVth between n-onset and p-onset)  -> sets V_P & overlap
  - thickness ratio (Ln/Lp)                              -> sets I_P balance
Because V_P is now set mainly by the threshold offset and FWHM by the
overlap width, the hypothesis is that the stack DECOUPLES V_P from FWHM
better than the single material.

We model each layer's conductance vs gate voltage, combine in series, and
extract V_P, I_P, FWHM. We then run the same orthogonality test and COMPARE
to the single-layer result.
"""

import numpy as np
from scipy.integrate import solve_bvp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

rng = np.random.default_rng(23)

NX = 50
def grid(L): return np.linspace(0, L, NX)

# ----------------------------------------------------------------------
# Per-layer doping profile (same penetration physics as before, per layer)
# ----------------------------------------------------------------------
def layer_profile(Vg, L, D, Vth, beta, cmax, polarity):
    """
    polarity = +1 for n-layer (dopes as Vg rises above Vth)
    polarity = -1 for p-layer (dopes as Vg falls below Vth, i.e. mirror)
    Returns doping profile c(x) >=0 across this layer's thickness.
    """
    drive = polarity * (Vg - Vth)
    c0 = cmax / (1.0 + np.exp(-beta * drive))   # interface doping level
    lam = max(np.sqrt(D) * 0.55, 1e-3)
    xg = grid(L)
    def ode(x, y): return np.vstack([y[1], y[0]/(lam**2)])
    def bc(ya, yb): return np.array([ya[0]-c0, yb[1]])
    y0 = np.zeros((2, xg.size)); y0[0] = c0*np.exp(-xg/lam)
    sol = solve_bvp(ode, bc, xg, y0, max_nodes=1500, tol=1e-4)
    return xg, np.clip(sol.sol(xg)[0], 0, cmax)

def sigma_of_c(c, c_peak, c_kill, wpk, sigma0):
    rise = np.exp(-((c - c_peak)**2)/(2*wpk**2))
    kill = 1.0/(1.0+np.exp((c - c_kill)/0.04))
    return sigma0 * rise * kill

def layer_conductance(Vg, P):
    xg, c = layer_profile(Vg, P['L'], P['D'], P['Vth'], P['beta'], P['cmax'], P['pol'])
    sig = sigma_of_c(c, P['c_peak'], P['c_kill'], P['wpk'], P['sigma0'])
    G = np.trapezoid(sig, xg)
    return max(G, 1e-6)

# ----------------------------------------------------------------------
# Baseline n- and p-layer parameters
# ----------------------------------------------------------------------
def base_layers(dVth=0.22, ratio=1.0):
    """dVth = threshold offset between layers; ratio = Ln/Lp.
    A MODERATE offset makes the two conducting windows overlap into a SINGLE
    merged antiambipolar peak (the engineering target). Too large an offset
    splits the response into two humps (avoid)."""
    n = dict(L=1.0*ratio, D=1.0, Vth=0.32,        beta=6.5, cmax=1.0,
             c_peak=0.25, c_kill=0.50, wpk=0.16, sigma0=120.0, pol=+1)
    p = dict(L=1.0,       D=1.0, Vth=0.32+dVth,   beta=6.5, cmax=1.0,
             c_peak=0.25, c_kill=0.50, wpk=0.16, sigma0=120.0, pol=-1)
    return n, p

def stacked_current(Vg, n, p):
    Gn = layer_conductance(Vg, n)
    Gp = layer_conductance(Vg, p)
    return 1.0/(1.0/Gn + 1.0/Gp)   # series

def transfer(n, p, Vs): return np.array([stacked_current(V, n, p) for V in Vs])

def extract(Vs, I):
    ip=I.max(); vp=Vs[int(np.argmax(I))]; half=ip/2
    ab=np.where(I>=half)[0]
    if len(ab)>=2:
        l,r=ab[0],ab[-1]
        vl=Vs[l] if l==0 else np.interp(half,[I[l-1],I[l]],[Vs[l-1],Vs[l]])
        vr=Vs[r] if r==len(Vs)-1 else np.interp(half,[I[r+1],I[r]],[Vs[r+1],Vs[r]])
        fw=vr-vl
    else: fw=np.nan
    return vp,ip,fw

Vs = np.linspace(-0.3, 1.5, 90)

# ----------------------------------------------------------------------
# DEMONSTRATION 1: threshold offset independently controls V_P and FWHM
# ----------------------------------------------------------------------
offsets = np.linspace(0.10, 0.34, 5)
ratios  = np.linspace(0.5, 2.0, 5)

# ----------------------------------------------------------------------
# Perturbations for orthogonality test (same three drivers)
#   analyte : shifts BOTH layer thresholds together (rigid) -> moves overlap -> V_P
#   fouling : reduces both sigma0 -> I_P
#   temp    : raises both D -> broader penetration -> FWHM
# ----------------------------------------------------------------------
def perturbed_stack(analyte=0, fouling=0, temp=0, dVth=0.45, ratio=1.0):
    n,p = base_layers(dVth, ratio)
    for layer in (n,p):
        layer['Vth']   -= 0.22*analyte
        layer['sigma0']*= (1-0.45*fouling)*(1-0.08*temp)
        layer['D']     *= (1+0.9*temp)
    return n,p

# Monte Carlo orthogonality for the STACK
N=200
A=rng.uniform(0,1,N); F=rng.uniform(0,1,N); T=rng.uniform(0,1,N)
VP=np.zeros(N); IP=np.zeros(N); FW=np.zeros(N)
for i in range(N):
    n,p = perturbed_stack(A[i],F[i],T[i])
    I = transfer(n,p,Vs) + rng.normal(0,0.005*120,size=Vs.shape)
    VP[i],IP[i],FW[i]=extract(Vs,I)
corr=np.corrcoef(np.vstack([VP,IP,FW]))
cross=np.zeros((3,3))
for a,fv in enumerate([VP,IP,FW]):
    for b,dv in enumerate([A,F,T]):
        cross[a,b]=np.corrcoef(fv,dv)[0,1]

feat=['V_P','I_P','FWHM']; pert=['Analyte','Fouling','Temperature']

# ----------------------------------------------------------------------
# FIGURE
# ----------------------------------------------------------------------
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig=plt.figure(figsize=(13,9)); gs=GridSpec(2,3,figure=fig,hspace=0.42,wspace=0.36)
NAVY='#1F4E79'; BLUE='#2E75B6'; TEAL='#00807a'; ORANGE='#C0571a'; PURP='#5B2D8E'

# (a) the two layers' conductances vs Vg + their series product
axA=fig.add_subplot(gs[0,0])
n,p=base_layers()
Gn=np.array([layer_conductance(V,n) for V in Vs])
Gp=np.array([layer_conductance(V,p) for V in Vs])
Itot=transfer(n,p,Vs)
axA.plot(Vs,Gn,color=BLUE,lw=1.8,label='n-layer $G_n$')
axA.plot(Vs,Gp,color=ORANGE,lw=1.8,label='p-layer $G_p$')
axA.plot(Vs,Itot,color=NAVY,lw=2.6,label='series $I_D$ (peak)')
axA.set_title('(a) Series of two layers:\noverlap window = antiambipolar peak',color=NAVY,fontsize=10.5)
axA.set_xlabel('Gate voltage $V_{GS}$'); axA.set_ylabel('Conductance / current (a.u.)')
axA.legend(fontsize=8)

# (b) threshold offset shifts V_P AND sets width
axB=fig.add_subplot(gs[0,1])
for o in offsets:
    n,p=base_layers(dVth=o)
    axB.plot(Vs,transfer(n,p,Vs),color=PURP,alpha=0.35+0.5*(o-offsets.min())/(np.ptp(offsets)),lw=1.8)
axB.set_title('(b) Threshold offset $\\Delta V_{th}$\ntunes $V_P$ and width',color=NAVY,fontsize=10.5)
axB.set_xlabel('Gate voltage $V_{GS}$'); axB.set_ylabel('$I_D$ (a.u.)')

# (c) thickness ratio sets I_P with little V_P move
axC=fig.add_subplot(gs[0,2])
for rr in ratios:
    n,p=base_layers(ratio=rr)
    axC.plot(Vs,transfer(n,p,Vs),color=TEAL,alpha=0.35+0.5*(rr-ratios.min())/(np.ptp(ratios)),lw=1.8)
axC.set_title('(c) Thickness ratio $L_n/L_p$\ntunes $I_P$ (height)',color=NAVY,fontsize=10.5)
axC.set_xlabel('Gate voltage $V_{GS}$'); axC.set_ylabel('$I_D$ (a.u.)')

# (d) V_P and FWHM vs threshold offset -> show they track offset differently
axD=fig.add_subplot(gs[1,0])
vps=[]; fws=[]
for o in np.linspace(0.10,0.34,10):
    n,p=base_layers(dVth=o); vp,ip,fw=extract(Vs,transfer(n,p,Vs)); vps.append(vp); fws.append(fw)
axD.plot(np.linspace(0.10,0.34,10),vps,color=BLUE,lw=2,marker='o',ms=3,label='$V_P$')
axD.plot(np.linspace(0.10,0.34,10),fws,color=PURP,lw=2,marker='s',ms=3,label='FWHM')
axD.set_title('(d) $V_P$ and FWHM respond\ndifferently to $\\Delta V_{th}$',color=NAVY,fontsize=10.5)
axD.set_xlabel('Threshold offset $\\Delta V_{th}$ (V)'); axD.set_ylabel('Voltage (V)')
axD.legend(fontsize=8); axD.grid(alpha=0.25)

# (e) observable cross-talk for the STACK
axE=fig.add_subplot(gs[1,1])
off=np.abs(corr).copy(); mask=np.eye(3,dtype=bool)
disp=np.ma.array(off,mask=mask); cm=plt.cm.RdYlGn_r.copy(); cm.set_bad('#d9d9d9')
im=axE.imshow(disp,cmap=cm,vmin=0,vmax=1)
axE.set_xticks(range(3));axE.set_yticks(range(3));axE.set_xticklabels(feat);axE.set_yticklabels(feat)
for i in range(3):
    for j in range(3):
        axE.text(j,i,'—' if i==j else f'{abs(corr[i,j]):.2f}',ha='center',va='center',
                 color='#666' if i==j else 'black',fontsize=11,fontweight='bold')
axE.set_title('(e) STACK observable cross-talk\n(green = low = good)',color=NAVY,fontsize=10.5)
fig.colorbar(im,ax=axE,fraction=0.046,pad=0.04).set_label('|r|',fontsize=9)

# (f) feature vs driver for the STACK
axF=fig.add_subplot(gs[1,2])
im2=axF.imshow(np.abs(cross),cmap='RdYlGn',vmin=0,vmax=1)
axF.set_xticks(range(3));axF.set_yticks(range(3))
axF.set_xticklabels(pert,rotation=20,ha='right');axF.set_yticklabels(feat)
for i in range(3):
    for j in range(3):
        axF.text(j,i,f'{abs(cross[i,j]):.2f}',ha='center',va='center',color='black',fontsize=11,fontweight='bold')
axF.set_title('(f) STACK feature vs driver\n(green diagonal = selective)',color=NAVY,fontsize=10.5)
fig.colorbar(im2,ax=axF,fraction=0.046,pad=0.04).set_label('|r|',fontsize=9)

fig.suptitle('SABRE feasibility — stacked p/n channel: series overlap gives independent $V_P$ / $I_P$ / FWHM control',
             fontsize=12,fontweight='bold',color=NAVY,y=0.99)
fig.savefig('/mnt/user-data/outputs/SABRE_stacked_pn_simulation.png',dpi=180,bbox_inches='tight')
print("Figure saved.")

offv=[abs(corr[0,1]),abs(corr[0,2]),abs(corr[1,2])]
print("\n=== STACKED p/n: observable cross-talk |r| ===")
print(f"  V_P-I_P {abs(corr[0,1]):.2f}   V_P-FWHM {abs(corr[0,2]):.2f}   I_P-FWHM {abs(corr[1,2]):.2f}")
print(f"  Max off-diagonal |r| = {max(offv):.2f}  -> G1(<0.5): {'PASS' if max(offv)<0.5 else 'FAIL'}")
print("\n  COMPARISON:")
print("    single-layer drift-diffusion  max off-diag |r| = 0.54  (V_P-FWHM coupled)")
print(f"    stacked p/n bilayer           max off-diag |r| = {max(offv):.2f}")
print("\n=== STACK feature-vs-driver |r| ===")
for i,nm in enumerate(feat):
    print(f"  {nm:>5}: " + "  ".join(f"{pp}={abs(cross[i,j]):.2f}" for j,pp in enumerate(pert)))
print(f"\n  Mean diagonal |r| = {np.mean([abs(cross[k,k]) for k in range(3)]):.2f}")
