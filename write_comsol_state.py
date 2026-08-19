"""
write_comsol_state.py

Writes a fake "COMSOL state" JSON file (comsol_state.json) representing
what COMSOL would export for MANY mesh points at once after one timestep.
This lets the Cantera side of a COMSOL-Cantera coupling loop be built and
tested before COMSOL is actually wired in.

Primary (batch) schema of comsol_state.json - COMSOL's real export must
match this format later:

{
    "timestamp": float,          # time.time() when this file was written -
                                  # used by run_cantera_step.py to detect a
                                  # stale / not-yet-finished write
    "dt": float,                 # timestep to advance [s], shared by all points
    "mech": str,                 # Cantera mechanism file name, shared by all points
    "points": [
        {
            "point_id": int,                # simple integer, for logging/
                                             # debugging only - x/y are the
                                             # primary spatial reference
            "x": float,                     # spatial coordinate [m], matching
                                             # COMSOL's domain
            "y": float,                     # spatial coordinate [m], matching
                                             # COMSOL's domain
            "T": float,                     # temperature [K]
            "P": float,                     # pressure [Pa]
            "Y": {species_name: float},     # mass fractions
            "radical_source": {species_name: float} or null
                                             # optional plasma-produced radicals
                                             # injected this step, as a
                                             # mole-fraction increment per species
        },
        ...
    ]
}

The target domain for this first pass is a 0.03 m x 0.005 m rectangle
(x in [0, 0.03] m, y in [0, 0.005] m). make_default_points() below lays
points evenly along x at a single fixed y (mid-height, y=0.0025 m by
default) since the model has no y-variation yet.

Legacy single-point schema (kept for backward compatibility - write via
--legacy-single-point / write_state()): the same fields as above but
flat, with no "points" list, and only one mesh point per file.
run_cantera_step.py still accepts this format (falling back to
x=y=0.0 if absent), but new code should use the batch schema above.
"""
import argparse
import json
import time

import numpy as np
import cantera as ct

DEFAULT_MECH = "h2o2.yaml"

# Target 2D domain for this first pass: 0.03 m x 0.005 m rectangle, no
# y-variation yet, so fake points sit at a single fixed mid-height y.
DOMAIN_X_MIN = 0.0
DOMAIN_X_MAX = 0.03
DOMAIN_Y_FIXED = 0.0025

# Default single-point template (legacy schema) / basis for batch point
# generation below: a stoichiometric H2/air mixture at 1200 K, 1 atm, no
# plasma seeding. Edit these values directly, or override via CLI flags.
_default_gas = ct.Solution(DEFAULT_MECH)
_default_gas.TP = 1200.0, ct.one_atm
_default_gas.set_equivalence_ratio(1.0, fuel="H2:1", oxidizer="O2:1, N2:3.76")

CONFIG = {
    "x": 0.5 * (DOMAIN_X_MIN + DOMAIN_X_MAX),
    "y": DOMAIN_Y_FIXED,
    "T": 1200.0,
    "P": ct.one_atm,
    "Y": dict(zip(_default_gas.species_names, _default_gas.Y)),
    "radical_source": None,
    "dt": 2.5e-6,
    "mech": DEFAULT_MECH,
}


def _to_jsonable(obj):
    """Recursively convert numpy scalars to plain Python types for json.dump."""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def make_default_points(n_points, T_base=1200.0, P=None, mech=DEFAULT_MECH,
                         seed_first_point=True, rng_seed=42,
                         x_min=DOMAIN_X_MIN, x_max=DOMAIN_X_MAX, y_fixed=DOMAIN_Y_FIXED):
    """
    Build a batch of n_points synthetic mesh points laid out evenly along x
    from x_min to x_max (all at the fixed y_fixed, since the model has no
    y-variation yet), with a systematic T ramp across points plus small
    random per-species composition jitter, so a batch isn't just the same
    point repeated.
    """
    if P is None:
        P = ct.one_atm

    gas = ct.Solution(mech)
    gas.TP = T_base, P
    gas.set_equivalence_ratio(1.0, fuel="H2:1", oxidizer="O2:1, N2:3.76")
    base_Y = dict(zip(gas.species_names, gas.Y))

    x_positions = np.linspace(x_min, x_max, n_points) if n_points > 1 else np.array([x_min])

    rng = np.random.default_rng(rng_seed)
    points = []
    for i in range(n_points):
        T_i = T_base + 2.0 * i
        Y_i = {
            name: max(0.0, val * (1.0 + rng.normal(0.0, 1e-3)))
            for name, val in base_Y.items()
        }
        radical_source = {"OH": 5e-4} if (seed_first_point and i == 0) else None
        points.append({
            "point_id": i,
            "x": float(x_positions[i]),
            "y": y_fixed,
            "T": T_i,
            "P": P,
            "Y": Y_i,
            "radical_source": radical_source,
        })
    return points


def write_batch_state(points, dt, mech=DEFAULT_MECH, output_path="comsol_state.json"):
    """Write the primary batch schema: shared timestamp/dt/mech + points list."""
    batch = {
        "timestamp": time.time(),
        "dt": dt,
        "mech": mech,
        "points": [_to_jsonable(dict(p)) for p in points],
    }
    with open(output_path, "w") as f:
        json.dump(batch, f, indent=2)
    return batch


def write_state(config, output_path="comsol_state.json"):
    """Legacy single-point writer, kept for backward compatibility."""
    state = _to_jsonable(dict(config))
    state["timestamp"] = time.time()
    with open(output_path, "w") as f:
        json.dump(state, f, indent=2)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-points", type=int, default=10, help="number of mesh points in the batch")
    parser.add_argument("--T-base", dest="T_base", type=float, default=1200.0, help="temperature [K] of point 0")
    parser.add_argument("--P", type=float, default=None, help="pressure [Pa], shared by all points")
    parser.add_argument("--dt", type=float, default=2.5e-6, help="timestep [s]")
    parser.add_argument("--mech", type=str, default=DEFAULT_MECH, help="Cantera mechanism file")
    parser.add_argument("--x-min", dest="x_min", type=float, default=DOMAIN_X_MIN, help="domain x start [m]")
    parser.add_argument("--x-max", dest="x_max", type=float, default=DOMAIN_X_MAX, help="domain x end [m]")
    parser.add_argument("--y", dest="y_fixed", type=float, default=DOMAIN_Y_FIXED,
                         help="fixed y coordinate [m] for all points (no y-variation yet)")
    parser.add_argument("--output", type=str, default="comsol_state.json")
    parser.add_argument("--legacy-single-point", action="store_true",
                         help="write the old flat single-point schema instead of a batch")
    args = parser.parse_args()

    if args.legacy_single_point:
        config = dict(CONFIG)
        config["dt"] = args.dt
        config["mech"] = args.mech
        config["y"] = args.y_fixed
        if args.P is not None:
            config["P"] = args.P
        state = write_state(config, args.output)
        print(
            f"[write_comsol_state] wrote {args.output} (legacy single-point): "
            f"x={state['x']:.4f} m, y={state['y']:.4f} m, "
            f"T={state['T']:.2f} K, P={state['P']:.1f} Pa, dt={state['dt']:.3e} s, "
            f"radical_source={state['radical_source']}, timestamp={state['timestamp']:.6f}"
        )
    else:
        points = make_default_points(args.n_points, T_base=args.T_base, P=args.P, mech=args.mech,
                                      x_min=args.x_min, x_max=args.x_max, y_fixed=args.y_fixed)
        batch = write_batch_state(points, args.dt, mech=args.mech, output_path=args.output)
        print(
            f"[write_comsol_state] wrote {args.output}: {len(points)} point(s) "
            f"spanning x=[{args.x_min:.4f}, {args.x_max:.4f}] m at y={args.y_fixed:.4f} m, "
            f"dt={args.dt:.3e} s, mech={args.mech}, timestamp={batch['timestamp']:.6f}"
        )


if __name__ == "__main__":
    main()
