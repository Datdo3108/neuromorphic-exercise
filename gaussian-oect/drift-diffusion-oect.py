import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root

# ==========================================
# 1. Physical Constants & Device Parameters
# ==========================================
q = 1.602e-19          # Elementary charge (C)
kB = 1.381e-23         # Boltzmann constant (J/K)
T = 300                # Temperature (K)
V_th = (kB * T) / q    # Thermal voltage (~0.0259 V)
eps_0 = 8.854e-12      # Vacuum permittivity (F/m)

# Geometry
d_elec = 100e-9        # Electrolyte thickness (100 nm)
d_chan = 40e-9         # Channel thickness (40 nm)
L_total = d_elec + d_chan

# Grid Setup
N = 150                # Number of grid points
y = np.linspace(0, L_total, N)
dy = y[1] - y[0]

# Domain Mask (True for Channel, False for Electrolyte)
is_channel = y > d_elec

# Material Properties
eps_r_elec = 80.0      # Water-based electrolyte
eps_r_chan = 3.0       # Organic polymer matrix
eps = np.where(is_channel, eps_r_chan * eps_0, eps_r_elec * eps_0)

# Doping profile: Immobile PSS- anions in the channel (m^-3)
A_minus = np.where(is_channel, 1e26, 0.0) 
# Baseline background holes matching baseline doping
p_0 = np.where(is_channel, 1e26, 0.0) 

# Boundary Conditions
C0 = 1e25              # Bulk electrolyte ion concentration (m^-3)

# ==========================================
# 2. Numerical Helper Functions
# ==========================================
def bernoulli(x):
    """Numerically stable Bernoulli function B(x) = x / (exp(x) - 1)"""
    # Use Taylor expansion near zero to avoid 0/0 division errors
    # return np.where(np.abs(x) < 1e-12, 1.0 - 0.5 * x + (x**2) / 12.0, x / (np.exp(x) - 1.0))

    x = np.asarray(x)

    small = np.abs(x) < 1e-12

    # stable expression for x / (exp(x) - 1)
    # expm1(x) = exp(x) - 1 but numerically stable
    big = x / np.exp(x) - 1

    # Taylor expansion near 0
    small_approx = 1.0 - 0.5 * x + (x**2) / 12.0

    return np.where(small, small_approx, big)

def solve_oect_1d(V_g):
    """Solves the coupled Poisson-Nernst-Planck equations for a given Gate Voltage"""
    
    def equations(vars_vec):
        # Unpack flat vector array back into physical profiles
        psi = vars_vec[0:N]
        C = vars_vec[N:2*N]
        
        res_psi = np.zeros(N)
        res_C = np.zeros(N)
        
        # ----------------------------------------------------
        # Internal Nodes (Finite Difference + Scharfetter-Gummel)
        # ----------------------------------------------------
        for i in range(1, N - 1):
            # A. Poisson Equation: d/dy( eps * dpsi/dy ) = -rho
            # Central difference for graded permittivity interfaces
            eps_plus  = 0.5 * (eps[i] + eps[i+1])
            eps_minus = 0.5 * (eps[i] + eps[i-1])
            
            d2psi = (eps_plus * (psi[i+1] - psi[i]) - eps_minus * (psi[i] - psi[i-1])) / (dy**2)
            
            # Simple approximation for localized hole depletion: p = A_minus - C
            p_local = np.maximum(0.0, A_minus[i] - C[i]) if is_channel[i] else 0.0
            rho = q * (p_local + C[i] - A_minus[i])
            
            res_psi[i] = d2psi + rho
            
            # B. Cation Flux Continuity: dJ/dy = 0
            # Normalized potential differences
            dpsi_right = (psi[i+1] - psi[i]) / V_th
            dpsi_left  = (psi[i] - psi[i-1]) / V_th
            
            # Scharfetter-Gummel normalized flux evaluation
            J_right = (bernoulli(-dpsi_right) * C[i+1] - bernoulli(dpsi_right) * C[i]) / dy
            J_left  = (bernoulli(-dpsi_left) * C[i] - bernoulli(dpsi_left) * C[i-1]) / dy
            
            res_C[i] = J_right - J_left

        # ----------------------------------------------------
        # Boundary Conditions
        # ----------------------------------------------------
        # Top Boundary (Gate Contact, y = 0)
        res_psi[0] = psi[0] - V_g
        res_C[0]   = C[0] - C0
        
        # Bottom Boundary (Channel/Substrate Interface, y = L_total)
        # Zero-flux/blocking boundary condition for ions at the bottom wall
        res_psi[-1] = (psi[-1] - psi[-2]) / dy  # Electric field E_y = 0
        res_C[-1]   = (C[-1] - C[-2]) / dy      # No ion exit path
        
        return np.concatenate([res_psi, res_C])

    # Initial guess initialization (Flat profiles scaled to boundary values)
    psi_guess = np.linspace(V_g, 0, N)
    C_guess = np.where(is_channel, 0.1 * C0, C0)
    init_guess = np.concatenate([psi_guess, C_guess])
    
    # Solve system using a standard nonlinear Levenberg-Marquardt solver
    sol = root(equations, init_guess, method='lm')
    
    if not sol.success:
        print(f"Warning: Solver encountered issues at V_g = {V_g} V")
        
    psi_final = sol.x[0:N]
    C_final = sol.x[N:2*N]
    p_final = np.where(is_channel, np.maximum(0.0, A_minus - C_final), 0.0)
    
    return psi_final, C_final, p_final

# ==========================================
# 3. Execution & Multi-bias Calculation
# ==========================================
gate_biases = [0.0, 0.2, 0.5]  # Positive voltages push cations into channel (Depletion)
results = {}

for V_g in gate_biases:
    psi, C, p = solve_oect_1d(V_g)
    results[V_g] = {'psi': psi, 'C': C, 'p': p}

# ==========================================
# 4. Visualization Engine
# ==========================================
fig, axes = plt.subplots(3, 1, figsize=(8, 12), sharex=True)
y_nm = y * 1e9  # Convert distance units to nanometers for readability

colors = {0.0: '#2c3e50', 0.2: '#e67e22', 0.5: '#e74c3c'}

for V_g in gate_biases:
    lbl = f"$V_G$ = {V_g} V"
    axes[0].plot(y_nm, results[V_g]['psi'], label=lbl, color=colors[V_g], lw=2)
    axes[1].plot(y_nm, results[V_g]['C'] * 1e-6, label=lbl, color=colors[V_g], lw=2)    # Convert to cm^-3
    axes[2].plot(y_nm, results[V_g]['p'] * 1e-6, label=lbl, color=colors[V_g], lw=2)    # Convert to cm^-3

# Graph formatting tweaks
axes[0].set_ylabel("Potential psi (V)", fontsize=11)
axes[0].set_title("OECT Interface Profiles (Drift-Diffusion Sim)", fontsize=14, fontweight='bold')
axes[1].set_ylabel("Cation Conc. $C_+$ ($\text{cm}^{-3}$)", fontsize=11)
axes[2].set_ylabel("Hole Conc. $p$ ($\text{cm}^{-3}$)", fontsize=11)
axes[2].set_xlabel("Depth Position $y$ (nm)", fontsize=11)

# Highlight domain interface boundary visually
for ax in axes:
    ax.axvline(x=d_elec*1e9, color='purple', linestyle='--', alpha=0.7, lw=1.5)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='best')

# Annotation labels for regions
axes[0].text(d_elec*1e9/2, axes[0].get_ylim()[1]*0.8, "Electrolyte Region", ha='center', color='blue', alpha=0.7)
axes[0].text(d_elec*1e9 + d_chan*1e9/2, axes[0].get_ylim()[1]*0.8, "Polymer Channel", ha='center', color='green', alpha=0.7)

plt.tight_layout()
plt.show()