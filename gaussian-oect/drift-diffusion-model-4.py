import numpy as np
import matplotlib.pyplot as plt

def simulate_ddm(v, a, z, sigma, dt, max_time):
    """
    Simulates a single trial of the Drift-Diffusion Model.
    
    Parameters:
    v        : Drift rate (speed of evidence accumulation)
    a        : Decision threshold (upper boundary; 0 is lower boundary)
    z        : Starting point (initial bias, typically a/2)
    sigma    : Diffusion coefficient (amount of noise)
    dt       : Time step for simulation
    max_time : Maximum allowed time for a single decision
    """
    t = 0
    evidence = z
    trajectory = [evidence]
    time_points = [t]
    
    # Run the simulation until a threshold is reached or max time is exceeded
    while 0 < evidence < a and t < max_time:
        # DDM equation: dX = v*dt + sigma*dW
        # np.random.normal(0, np.sqrt(dt)) samples the Wiener process (dW)
        evidence += v * dt + sigma * np.random.normal(0, np.sqrt(dt))
        t += dt
        trajectory.append(evidence)
        time_points.append(t)
        
    return np.array(time_points), np.array(trajectory)

# --- Configuration & Parameters ---
v = 0.5        # Drift rate (positive leans toward upper, negative toward lower)
a = 1.5        # Decision threshold boundary
z = 0.75       # Starting point (0.75 is exactly neutral since it is a/2)
sigma = 0.3    # Diffusion / noise scale
dt = 0.001     # Time step (1 ms)
max_time = 3.0 # Maximum time limit in seconds
num_trials = 5 # Number of simulated trials to show

# Set random seed for reproducibility
np.random.seed(42)

# --- Visualization ---
fig, ax = plt.subplots(figsize=(10, 6))

for i in range(num_trials):
    times, trajectory = simulate_ddm(v, a, z, sigma, dt, max_time)
    
    # Color code trajectories based on which boundary they cross
    if trajectory[-1] >= a:
        color = '#1f77b4' # Blue for upper threshold
        label = 'Upper Choice'
    elif trajectory[-1] <= 0:
        color = '#d62728' # Red for lower threshold
        label = 'Lower Choice'
    else:
        color = '#7f7f7f' # Gray if time ran out
        label = 'Timeout'
        
    ax.plot(times, trajectory, color=color, alpha=0.8, linewidth=1.5, label=label)

# Draw boundaries and starting point lines
ax.axhline(y=a, color='black', linestyle='--', linewidth=2, label='Upper Boundary (a)')
ax.axhline(y=0, color='black', linestyle='--', linewidth=2, label='Lower Boundary (0)')
ax.axhline(y=z, color='gray', linestyle=':', linewidth=1.5, label='Starting Point (z)')

# Clean up duplicate labels from the legend
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), loc='upper right', frameon=True)

# Customizing axes
ax.set_xlabel('Time (seconds)', fontsize=12)
ax.set_ylabel('Accumulated Evidence', fontsize=12)
ax.set_title('Drift-Diffusion Model (DDM) Simulation', fontsize=14, fontweight='bold')
ax.set_xlim(0, max_time)
ax.set_ylim(-0.2, a + 0.2)
ax.grid(axis='x', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('ddm_simulation.png', dpi=300)