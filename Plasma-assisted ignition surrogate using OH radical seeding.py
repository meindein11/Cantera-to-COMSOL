import cantera as ct
import numpy as np


# Plasma-assisted ignition surrogate using radical seeding
#
# Core reactor-advance logic is exposed as compute_source_terms(), a single
# per-timestep call intended to be driven from an external orchestration
# script (e.g. a COMSOL-Cantera coupling loop). It creates a fresh 0D
# constant-pressure reactor from the given state, optionally injects
# plasma-produced radicals, advances by dt, and returns the updated state
# plus reaction source terms.

# Physically reasonable bounds for the h2o2.yaml (GRI 3.0 H2/O2 submechanism)
# NASA-7 thermo fits are valid over 200-3500 K; pressure bounds are a loose
# sanity range (~0.01-1000 atm) to catch obviously bad inputs.
T_MIN = 200.0     # K
T_MAX = 3500.0    # K
P_MIN = 1.0e3     # Pa
P_MAX = 1.0e8     # Pa

MASS_FRACTION_TOL = 1e-6


def _resolve_mass_fractions(Y, species_names):
    """Convert Y (dict or array-like) into an array ordered like species_names."""
    n = len(species_names)
    if isinstance(Y, dict):
        y = np.zeros(n)
        for name, value in Y.items():
            if name not in species_names:
                raise ValueError(f"Unknown species '{name}' in Y - not present in mechanism.")
            y[species_names.index(name)] = value
    else:
        y = np.asarray(Y, dtype=float)
        if y.shape != (n,):
            raise ValueError(
                f"Y array has shape {y.shape}, expected ({n},) to match "
                f"mechanism species: {species_names}"
            )
    return y


def _validate_T_P(T, P):
    if not (T_MIN <= T <= T_MAX):
        raise ValueError(
            f"T={T:.2f} K is outside the physically reasonable range "
            f"[{T_MIN}, {T_MAX}] K for this mechanism."
        )
    if not (P_MIN <= P <= P_MAX):
        raise ValueError(
            f"P={P:.3e} Pa is outside the physically reasonable range "
            f"[{P_MIN:.1e}, {P_MAX:.1e}] Pa."
        )


def compute_source_terms(T, P, Y, dt, radical_source=None, mech="h2o2.yaml",
                          n_substeps=10, adaptive_substeps=False, gas=None):
    """
    Advance a 0D constant-pressure reactor by one timestep dt, optionally
    injecting plasma-produced radicals at the start of the step.

    T: temperature [K]
    P: pressure [Pa]
    Y: species mass fractions, dict {species_name: value} or array matching
       gas.species_names. Species not mentioned in a dict are treated as zero.
    dt: timestep to advance [s]
    radical_source: optional dict of {species_name: mole_fraction_to_add},
       representing plasma-produced radicals (OH, O, H, N, ...) injected
       once at the start of the dt window (not re-applied at each sub-step).
       Added as a mole-fraction increment to the current composition, then
       the whole composition is renormalized - this generalizes the
       original OH-only seeding logic to any species.
    mech: Cantera mechanism file. Ignored if `gas` is provided.
    n_substeps: when adaptive_substeps=False, dt is divided into this many
       equal internal advances of the same ReactorNet (sim.advance() is
       called at each sub-step boundary instead of jumping straight to dt).
       Only changes internal resolution/output checkpoints, not the
       returned state's units or structure.
    adaptive_substeps: when True, n_substeps is ignored. Instead, the
       ReactorNet is advanced with sim.step() using Cantera's own adaptive
       internal step size, with no forced intermediate checkpoints, until
       the accumulated time reaches dt. Useful as a "ground truth"
       trajectory to compare fixed sub-stepping against. Note: because
       Cantera cannot integrate backward in time, the final internal step
       may overshoot dt slightly (bounded by that last step's size) - if
       landing exactly on dt matters, use the default fixed-substep mode.
    gas: optional pre-built ct.Solution(mech) to reuse across many calls
       (e.g. one per mesh point in a batch) instead of re-parsing the
       mechanism file every call - that parse is the expensive part of
       "loading Cantera", not the Python import. The passed-in object's
       state is fully overwritten by this function (T, P and composition
       are set from scratch below), so reuse across calls/points is safe.
       If omitted, a fresh Solution is constructed from `mech` as before.

    Returns: dict with updated T, P, Y after advancing dt, plus
       net_production_rates ({species_name: rate [kmol/m^3/s]}),
       heat_release_rate [W/m^3], and R_H2/R_O2/R_OH/R_H2O (net molar
       production rates for those four species specifically, converted to
       mol/(m^3*s), positive = net production, negative = net
       consumption - see the TODO below for how this was verified).
    """
    if gas is None:
        gas = ct.Solution(mech)
    species_names = gas.species_names

    y = _resolve_mass_fractions(Y, species_names)

    if np.any(y < 0):
        idx = int(np.argmin(y))
        raise ValueError(
            f"Negative mass fraction for species '{species_names[idx]}': {y[idx]:.3e}"
        )

    y_sum = y.sum()
    if y_sum <= 0:
        raise ValueError("Species mass fractions sum to zero or less; cannot normalize.")
    if abs(y_sum - 1.0) > MASS_FRACTION_TOL:
        y = y / y_sum

    _validate_T_P(T, P)

    gas.TPY = T, P, y

    if radical_source:
        X = gas.X.copy()
        for name, frac in radical_source.items():
            if name not in species_names:
                raise ValueError(f"Unknown species '{name}' in radical_source.")
            if frac < 0:
                raise ValueError(f"radical_source['{name}']={frac} is negative.")
            X[species_names.index(name)] += frac

        X_sum = X.sum()
        if X_sum <= 0:
            raise ValueError("Mole fractions sum to zero or less after radical_source injection.")
        X /= X_sum
        gas.TPX = T, P, X

    reactor = ct.IdealGasConstPressureReactor(gas, clone=False)
    sim = ct.ReactorNet([reactor])

    if adaptive_substeps:
        while sim.time < dt:
            sim.step()
    else:
        n = max(1, int(n_substeps))
        for i in range(1, n + 1):
            sim.advance(i * dt / n)

    # TODO: VERIFIED - gas.net_production_rates (Cantera native units:
    # kmol/(m^3*s)) was checked against reactor.kinetics.net_production_rates
    # for this exact reactor setup: values matched exactly (gas IS the
    # reactor's phase object here, since it's constructed with
    # clone=False above), confirming either call is equivalent. Note
    # reactor.kinetics is itself deprecated as of Cantera 3.2 (renamed to
    # reactor.phase) - gas.net_production_rates is the non-deprecated
    # choice and is what's used below. Sign convention was also checked
    # against a live advancing H2/air reactor mid-ignition: H2 and O2
    # (fuel/oxidizer being consumed) came back negative
    # (-9.36e-05, -6.52e-05 kmol/m^3/s), OH and H2O (radicals/product
    # being formed) came back positive (+4.05e-06, +4.28e-05 kmol/m^3/s) -
    # i.e. positive = net production, negative = net consumption, as
    # expected.
    npr = gas.net_production_rates  # kmol/(m^3*s)
    R = {}
    for name in ("H2", "O2", "OH", "H2O"):
        R[f"R_{name}"] = npr[species_names.index(name)] * 1000.0  # kmol -> mol

    return {
        "T": gas.T,
        "P": gas.P,
        "Y": dict(zip(species_names, gas.Y)),
        "net_production_rates": dict(zip(species_names, gas.net_production_rates)),
        "heat_release_rate": gas.heat_release_rate,
        **R,
    }


def estimate_ignition_delay(times, T_hist):
    """
    Ignition delay estimation: time of max dT/dt.

    Decoupled from compute_source_terms() - the caller (e.g. the
    orchestration loop) is responsible for accumulating a (times, T_hist)
    trajectory across repeated per-step calls and passing it in here.

    times: array of time points [s]
    T_hist: array of temperatures [K] at each time point

    Returns: tau_ign, the estimated ignition delay [s]
    """
    times = np.asarray(times, dtype=float)
    T_hist = np.asarray(T_hist, dtype=float)
    dTdt = np.gradient(T_hist, times)
    ign_index = np.argmax(dTdt)
    return times[ign_index]


def convergence_check(T, P, Y, dt, radical_source, mech="h2o2.yaml",
                       substep_list=(1, 2, 5, 10, 20, 50)):
    """
    Call compute_source_terms() once per n_substeps value in substep_list
    (fixed sub-stepping mode) and report the final T and the final mole
    fraction of each species named in radical_source, so the sub-step
    count where the result stops changing can be read off directly instead
    of guessed at.

    Returns a list of dicts, one per substep_list entry, each with keys
    "n_substeps", "T", and "X_<species>" for every species in
    radical_source. Also prints the same data as a table.
    """
    gas = ct.Solution(mech)
    species_names = gas.species_names
    seed_species = list(radical_source.keys())

    rows = []
    for n in substep_list:
        result = compute_source_terms(T, P, Y, dt, radical_source=radical_source,
                                       mech=mech, n_substeps=n, adaptive_substeps=False)

        y_arr = np.array([result["Y"][name] for name in species_names])
        gas.TPY = result["T"], result["P"], y_arr

        row = {"n_substeps": n, "T": result["T"]}
        for name in seed_species:
            row[f"X_{name}"] = gas.X[species_names.index(name)]
        rows.append(row)

    header = ["n_substeps", "T [K]"] + [f"X_{name}" for name in seed_species]
    print(" | ".join(f"{h:>12}" for h in header))
    for row in rows:
        cells = [f"{row['n_substeps']:>12d}", f"{row['T']:>12.4f}"]
        cells += [f"{row[f'X_{name}']:>12.4e}" for name in seed_species]
        print(" | ".join(cells))

    return rows


if __name__ == "__main__":
    # Standalone sanity check: call compute_source_terms() in a loop for a
    # handful of steps, seeding OH radicals only on the first step, and
    # print T and the injected species' mole fraction after each step.
    mech = "h2o2.yaml"
    T0 = 1200.0
    P0 = ct.one_atm
    dt = 2.5e-6
    n_steps = 8
    seed_species = "OH"
    oh_seed = 5e-4

    gas0 = ct.Solution(mech)
    gas0.TP = T0, P0
    gas0.set_equivalence_ratio(1.0, fuel="H2:1", oxidizer="O2:1, N2:3.76")

    T = T0
    P = P0
    Y = dict(zip(gas0.species_names, gas0.Y))

    print("=== compute_source_terms() standalone sanity check ===")
    for step in range(n_steps):
        radical_source = {seed_species: oh_seed} if step == 0 else None
        result = compute_source_terms(T, P, Y, dt, radical_source=radical_source, mech=mech)

        T, P, Y = result["T"], result["P"], result["Y"]

        # Y is mass fractions; convert to mole fraction for the seeded
        # species just for display, via a throwaway gas state.
        gas0.TPY = T, P, np.array([Y[name] for name in gas0.species_names])
        X_seed = gas0.X[gas0.species_index(seed_species)]

        print(
            f"step {step}: T = {T:.2f} K, "
            f"X_{seed_species} = {X_seed:.3e} (mole fraction), "
            f"q = {result['heat_release_rate']:.3e} W/m^3"
        )

    print("\n=== convergence_check(): fixed n_substeps sweep ===")
    gas1 = ct.Solution(mech)
    gas1.TP = T0, P0
    gas1.set_equivalence_ratio(1.0, fuel="H2:1", oxidizer="O2:1, N2:3.76")
    Y1 = dict(zip(gas1.species_names, gas1.Y))

    convergence_check(
        T0, P0, Y1, dt,
        radical_source={seed_species: oh_seed},
        mech=mech,
        substep_list=[1, 2, 5, 10, 20, 50],
    )
