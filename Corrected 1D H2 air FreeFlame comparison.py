import cantera as ct
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Corrected 1D H2/air FreeFlame comparison
# Baseline vs OH-seeded
# ============================================================

# -----------------------------
# User settings
# -----------------------------
mech = "h2o2.yaml"                 # Reaction mechanism
phi = 1.0                          # Stoichiometric mixture
Tin = 300.0                        # Inlet temperature [K]
Pin = ct.one_atm                   # Inlet pressure [Pa]
width = 0.03                       # Domain width [m] = 30 mm
oh_seed = 1e-6                     # Smaller OH seed, more physical
transport_model = "mixture-averaged"
loglevel = 1

# Refinement criteria
refine_ratio = 3
refine_slope = 0.06
refine_curve = 0.12

# -----------------------------
# Helper: create gas mixture
# -----------------------------
def make_gas(add_oh=False):
    gas = ct.Solution(mech)

    # Stoichiometric hydrogen-air mixture
    gas.set_equivalence_ratio(phi, fuel="H2:1", oxidizer="O2:1, N2:3.76")

    if add_oh:
        X = gas.X.copy()
        idx_oh = gas.species_names.index("OH")
        X[idx_oh] += oh_seed
        X /= np.sum(X)
        gas.TPX = Tin, Pin, X
    else:
        gas.TP = Tin, Pin

    return gas

# -----------------------------
# Helper: solve flame
# -----------------------------
def solve_flame(gas, initial_guess=None):
    flame = ct.FreeFlame(gas, width=width)
    flame.transport_model = transport_model

    flame.set_refine_criteria(
        ratio=refine_ratio,
        slope=refine_slope,
        curve=refine_curve
    )

    # Use previous flame as initial guess if available
    if initial_guess is not None:
        flame.set_initial_guess(data=initial_guess.to_array())

    flame.solve(loglevel=loglevel, auto=True)
    return flame

# -----------------------------
# Solve baseline case
# -----------------------------
print("Solving baseline flame...")
gas_base = make_gas(add_oh=False)
flame_base = solve_flame(gas_base)

# -----------------------------
# Solve OH-seeded case
# Use baseline as initial guess
# -----------------------------
print("\nSolving OH-seeded flame...")
gas_oh = make_gas(add_oh=True)
flame_oh = solve_flame(gas_oh, initial_guess=flame_base)

# -----------------------------
# Extract flame speeds
# -----------------------------
Su_base = flame_base.velocity[0]
Su_oh = flame_oh.velocity[0]

print("\n=== Laminar Flame Speed Results ===")
print(f"Baseline flame speed  = {Su_base:.4f} m/s")
print(f"OH-seeded flame speed = {Su_oh:.4f} m/s")
print(f"Percent difference    = {(Su_oh - Su_base)/Su_base*100:.4f} %")

# -----------------------------
# Extract data
# -----------------------------
x_base = flame_base.grid * 1000.0   # convert m -> mm
x_oh = flame_oh.grid * 1000.0       # convert m -> mm

T_base = flame_base.T
T_oh = flame_oh.T

# Species indices
def get_species_profiles(flame, species_name):
    idx = flame.gas.species_index(species_name)
    return flame.X[idx, :]

X_H2_base  = get_species_profiles(flame_base, "H2")
X_O2_base  = get_species_profiles(flame_base, "O2")
X_OH_base  = get_species_profiles(flame_base, "OH")
X_H2O_base = get_species_profiles(flame_base, "H2O")

X_H2_oh  = get_species_profiles(flame_oh, "H2")
X_O2_oh  = get_species_profiles(flame_oh, "O2")
X_OH_oh  = get_species_profiles(flame_oh, "OH")
X_H2O_oh = get_species_profiles(flame_oh, "H2O")

# -----------------------------
# Estimate flame thickness
# delta ~ (T_b - T_u) / max(dT/dx)
# -----------------------------
def estimate_flame_thickness(x_mm, T):
    x_m = x_mm / 1000.0
    dTdx = np.gradient(T, x_m)
    Tu = np.min(T)
    Tb = np.max(T)
    thickness = (Tb - Tu) / np.max(np.abs(dTdx))
    return thickness * 1000.0   # convert to mm

delta_base = estimate_flame_thickness(x_base, T_base)
delta_oh = estimate_flame_thickness(x_oh, T_oh)

print("\n=== Estimated Flame Thickness ===")
print(f"Baseline thickness  = {delta_base:.4f} mm")
print(f"OH-seeded thickness = {delta_oh:.4f} mm")

# -----------------------------
# Find reaction zone center for zooming
# Use max temperature gradient location
# -----------------------------
def reaction_zone_center(x_mm, T):
    x_m = x_mm / 1000.0
    dTdx = np.gradient(T, x_m)
    idx = np.argmax(np.abs(dTdx))
    return x_mm[idx]

center_base = reaction_zone_center(x_base, T_base)
center_oh = reaction_zone_center(x_oh, T_oh)

zoom_center = 0.5 * (center_base + center_oh)
zoom_half_width = 1.5   # mm

zoom_min = max(0.0, zoom_center - zoom_half_width)
zoom_max = zoom_center + zoom_half_width

# -----------------------------
# Plot 1: Full temperature profile
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(x_base, T_base, label="Baseline")
plt.plot(x_oh, T_oh, label="OH-seeded")
plt.xlabel("Distance [mm]")
plt.ylabel("Temperature [K]")
plt.title("1D Premixed Flame Temperature Profile")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Plot 2: Zoomed temperature profile
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(x_base, T_base, label="Baseline")
plt.plot(x_oh, T_oh, label="OH-seeded")
plt.xlim(zoom_min, zoom_max)
plt.xlabel("Distance [mm]")
plt.ylabel("Temperature [K]")
plt.title("Zoomed Reaction Zone")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Plot 3: OH profile full
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(x_base, X_OH_base, label="Baseline")
plt.plot(x_oh, X_OH_oh, label="OH-seeded")
plt.xlabel("Distance [mm]")
plt.ylabel("OH Mole Fraction")
plt.title("OH Profile in the 1D Flame")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Plot 4: OH profile zoomed
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(x_base, X_OH_base, label="Baseline")
plt.plot(x_oh, X_OH_oh, label="OH-seeded")
plt.xlim(zoom_min, zoom_max)
plt.xlabel("Distance [mm]")
plt.ylabel("OH Mole Fraction")
plt.title("Zoomed OH Profile")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Plot 5: Species comparison
# -----------------------------
fig, ax = plt.subplots(2, 2, figsize=(11, 8))

ax[0, 0].plot(x_base, X_H2_base, label="Baseline")
ax[0, 0].plot(x_oh, X_H2_oh, label="OH-seeded")
ax[0, 0].set_title("H2")
ax[0, 0].set_xlabel("Distance [mm]")
ax[0, 0].set_ylabel("Mole Fraction")
ax[0, 0].grid(True)
ax[0, 0].legend()

ax[0, 1].plot(x_base, X_O2_base, label="Baseline")
ax[0, 1].plot(x_oh, X_O2_oh, label="OH-seeded")
ax[0, 1].set_title("O2")
ax[0, 1].set_xlabel("Distance [mm]")
ax[0, 1].set_ylabel("Mole Fraction")
ax[0, 1].grid(True)
ax[0, 1].legend()

ax[1, 0].plot(x_base, X_OH_base, label="Baseline")
ax[1, 0].plot(x_oh, X_OH_oh, label="OH-seeded")
ax[1, 0].set_title("OH")
ax[1, 0].set_xlabel("Distance [mm]")
ax[1, 0].set_ylabel("Mole Fraction")
ax[1, 0].grid(True)
ax[1, 0].legend()

ax[1, 1].plot(x_base, X_H2O_base, label="Baseline")
ax[1, 1].plot(x_oh, X_H2O_oh, label="OH-seeded")
ax[1, 1].set_title("H2O")
ax[1, 1].set_xlabel("Distance [mm]")
ax[1, 1].set_ylabel("Mole Fraction")
ax[1, 1].grid(True)
ax[1, 1].legend()

plt.tight_layout()
plt.show()

# -----------------------------
# Plot 6: Zoomed species comparison near flame
# -----------------------------
fig, ax = plt.subplots(2, 2, figsize=(11, 8))

ax[0, 0].plot(x_base, X_H2_base, label="Baseline")
ax[0, 0].plot(x_oh, X_H2_oh, label="OH-seeded")
ax[0, 0].set_title("H2")
ax[0, 0].set_xlabel("Distance [mm]")
ax[0, 0].set_ylabel("Mole Fraction")
ax[0, 0].set_xlim(zoom_min, zoom_max)
ax[0, 0].grid(True)
ax[0, 0].legend()

ax[0, 1].plot(x_base, X_O2_base, label="Baseline")
ax[0, 1].plot(x_oh, X_O2_oh, label="OH-seeded")
ax[0, 1].set_title("O2")
ax[0, 1].set_xlabel("Distance [mm]")
ax[0, 1].set_ylabel("Mole Fraction")
ax[0, 1].set_xlim(zoom_min, zoom_max)
ax[0, 1].grid(True)
ax[0, 1].legend()

ax[1, 0].plot(x_base, X_OH_base, label="Baseline")
ax[1, 0].plot(x_oh, X_OH_oh, label="OH-seeded")
ax[1, 0].set_title("OH")
ax[1, 0].set_xlabel("Distance [mm]")
ax[1, 0].set_ylabel("Mole Fraction")
ax[1, 0].set_xlim(zoom_min, zoom_max)
ax[1, 0].grid(True)
ax[1, 0].legend()

ax[1, 1].plot(x_base, X_H2O_base, label="Baseline")
ax[1, 1].plot(x_oh, X_H2O_oh, label="OH-seeded")
ax[1, 1].set_title("H2O")
ax[1, 1].set_xlabel("Distance [mm]")
ax[1, 1].set_ylabel("Mole Fraction")
ax[1, 1].set_xlim(zoom_min, zoom_max)
ax[1, 1].grid(True)
ax[1, 1].legend()

plt.tight_layout()
plt.show()