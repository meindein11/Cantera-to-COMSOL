"""
run_roundtrip_test.py

README
------
This script validates the FILE-EXCHANGE PROTOCOL and TIMING between a
(currently fake) COMSOL batch export and this Cantera coupling function,
before any real COMSOL integration exists. It does not run COMSOL - it
runs write_comsol_state.py, run_cantera_step.py, and read_cantera_result.py
in sequence, for N_ITERATIONS simulated coupling steps, each iteration
exporting a BATCH of N_POINTS fake mesh points at once (not just one
point) so the harness exercises the same shape of exchange a real COMSOL
run would produce.

Batch schema (comsol_state.json / cantera_result.json): a shared
top-level timestamp/dt/mech plus a "points" list, one entry per mesh
point, each with its own point_id (a simple integer, for logging/
debugging only), spatial coordinates x/y [m], T, P, Y, and optional
radical_source (input) or net_production_rates/heat_release_rate
(output). x/y are the primary spatial reference now - point_id is just a
convenience label. This is exactly what COMSOL's real export (all mesh
points at once) and the result COMSOL later imports must match - see the
docstrings in write_comsol_state.py and run_cantera_step.py for the full
schema.

The target domain for this first pass is the same 0.03 m x 0.005 m
rectangle used in write_comsol_state.py: N_POINTS points evenly spaced
along x in [DOMAIN_X_MIN, DOMAIN_X_MAX], all at a fixed mid-height y
(DOMAIN_Y_FIXED), since there's no y-variation yet. Each point's T/Y
evolves independently across iterations (systematic per-point spread
plus small random per-step jitter) while x/y stay fixed - this isn't the
same point repeated 20 times, it approximates 20 coupling steps across a
small 1D-in-x mesh with genuinely different states at each node.

Final step: after the last iteration, this script writes
cantera_result_for_comsol.csv - a plain CSV with columns
x, y, T, Y_<species>..., heat_release_rate, R_<species>..., sorted by x
ascending. This CSV (not JSON) is the actual file format COMSOL would
import on its side, e.g. pointed at from Definitions -> Functions ->
Interpolation in a real COMSOL model, once real coupling replaces this
fake harness.

The R_<species> columns (R_H2, R_O2, R_OH, R_H2O) are net molar
production rates from compute_source_terms(), units mol/(m^3*s):
positive = net production, negative = net consumption (see the TODO
comment in compute_source_terms() for how the sign convention and the
underlying Cantera call were verified). These give COMSOL's Transport of
Diluted Species "Reactions" node a proper per-species rate term to
reference, the same way heat_release_rate already drives the Heat Source
node - as opposed to just Y_<species> mass-fraction snapshots, which
have no rate information.
"""
import csv
import time

import numpy as np
import cantera as ct

import write_comsol_state
import run_cantera_step
import read_cantera_result

N_ITERATIONS = 20
N_POINTS = 24
STATE_PATH = "comsol_state.json"
RESULT_PATH = "cantera_result.json"
CSV_PATH = "cantera_result_for_comsol.csv"
MECH = "h2o2.yaml"
DT = 2.5e-6

DOMAIN_X_MIN = write_comsol_state.DOMAIN_X_MIN
DOMAIN_X_MAX = write_comsol_state.DOMAIN_X_MAX
DOMAIN_Y_FIXED = write_comsol_state.DOMAIN_Y_FIXED

# Species columns to export to the COMSOL-facing CSV, if present in the
# mechanism's species list (h2o2.yaml has all four of these).
CSV_SPECIES = ["H2", "O2", "OH", "H2O"]

# Reference baseline measured previously with one point per file (mechanism
# reloaded every step): roughly 12-19 ms/point. Used only to print a
# before/after comparison at the end of this run.
PREVIOUS_SINGLE_POINT_BASELINE_MS = (12.0, 19.0)


def write_comsol_csv(points, csv_path=CSV_PATH, species=CSV_SPECIES):
    """
    Write the successful entries of a cantera_result.json "points" list to
    a plain CSV COMSOL's Interpolation function node could import:
    x, y, T, Y_<species>..., heat_release_rate, R_<species>..., sorted by
    x ascending. Points that recorded an error are skipped.

    R_<species> (R_H2, R_O2, R_OH, R_H2O by default) are net molar
    production rates from compute_source_terms(), units mol/(m^3*s):
    positive = net production, negative = net consumption. Present only
    for species that have an "R_<species>" key on the point entry (i.e.
    the ones compute_source_terms() computes this for), same presence
    check pattern as Y_<species> above.
    """
    ok_points = [p for p in points if "error" not in p]
    ok_points.sort(key=lambda p: p["x"])

    present_species = [s for s in species if ok_points and s in ok_points[0]["Y"]]
    present_rate_species = [s for s in species if ok_points and f"R_{s}" in ok_points[0]]
    header = (
        ["x", "y", "T"]
        + [f"Y_{s}" for s in present_species]
        + ["heat_release_rate"]
        + [f"R_{s}" for s in present_rate_species]
    )

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for p in ok_points:
            row = [p["x"], p["y"], p["T"]]
            row += [p["Y"][s] for s in present_species]
            row.append(p["heat_release_rate"])
            row += [p[f"R_{s}"] for s in present_rate_species]
            writer.writerow(row)

    return len(ok_points), header


def main():
    gas = ct.Solution(MECH)
    gas.TP = 1200.0, ct.one_atm
    gas.set_equivalence_ratio(1.0, fuel="H2:1", oxidizer="O2:1, N2:3.76")
    base_Y = dict(zip(gas.species_names, gas.Y))

    rng = np.random.default_rng(123)

    x_positions = np.linspace(DOMAIN_X_MIN, DOMAIN_X_MAX, N_POINTS)

    # Per-point state, evolving independently across iterations: a
    # systematic temperature spread across mesh points plus small random
    # per-species composition jitter as a starting point. x/y are fixed
    # spatial coordinates and never change across iterations.
    points_state = []
    for i in range(N_POINTS):
        points_state.append({
            "point_id": i,
            "x": float(x_positions[i]),
            "y": DOMAIN_Y_FIXED,
            "T": 1200.0 + 3.0 * i,
            "P": ct.one_atm,
            "Y": {
                name: max(0.0, val * (1.0 + rng.normal(0.0, 2e-3)))
                for name, val in base_Y.items()
            },
        })

    T_initial_rep = points_state[0]["T"]

    step_times = []
    per_point_times = []
    total_failures = 0
    last_checked = None

    print(f"=== run_roundtrip_test: {N_ITERATIONS} iterations x {N_POINTS} points/iteration ===\n")

    for it in range(N_ITERATIONS):
        t0 = time.time()

        points_payload = []
        for i, pt in enumerate(points_state):
            radical_source = {"OH": 5e-4} if (it == 0 and i == 0) else None
            Y_jittered = {
                name: max(0.0, val * (1.0 + 1e-3 * rng.normal()))
                for name, val in pt["Y"].items()
            }
            points_payload.append({
                "point_id": pt["point_id"],
                "x": pt["x"],
                "y": pt["y"],
                "T": pt["T"],
                "P": pt["P"],
                "Y": Y_jittered,
                "radical_source": radical_source,
            })

        print(f"--- iteration {it} ---")
        write_comsol_state.write_batch_state(points_payload, DT, mech=MECH, output_path=STATE_PATH)
        run_cantera_step.run_step(STATE_PATH, RESULT_PATH)
        checked = read_cantera_result.read_result(RESULT_PATH)
        read_cantera_result.print_result(checked)

        result_by_id = {p["point_id"]: p for p in checked["points"] if "error" not in p}
        for pt in points_state:
            r = result_by_id.get(pt["point_id"])
            if r is not None:
                pt["T"], pt["P"], pt["Y"] = r["T"], r["P"], r["Y"]
                # x, y are relayed unchanged by run_cantera_step.py; keep
                # points_state's copy authoritative rather than overwriting.

        total_failures += len(checked.get("_failed_point_ids", []))
        last_checked = checked

        step_time = time.time() - t0
        step_times.append(step_time)
        per_point_times.append(step_time / len(points_payload))

        print(
            f"iteration {it}: {step_time * 1e3:.2f} ms total, "
            f"{step_time / len(points_payload) * 1e3:.3f} ms/point\n"
        )

    total_time = sum(step_times)
    avg_per_point = sum(per_point_times) / len(per_point_times)
    lo, hi = PREVIOUS_SINGLE_POINT_BASELINE_MS

    print("=== run_roundtrip_test summary ===")
    print(f"Iterations             : {N_ITERATIONS}")
    print(f"Points per iteration   : {N_POINTS}")
    print(f"Total round-trip time  : {total_time * 1e3:.2f} ms")
    print(f"Average per-point time : {avg_per_point * 1e3:.3f} ms")
    print(
        f"Previous single-point-per-file baseline was ~{lo:.0f}-{hi:.0f} ms/point "
        f"(mechanism reloaded every point); "
        f"{'DROPPED significantly' if avg_per_point * 1e3 < lo else 'DID NOT drop'} "
        f"with batched loading."
    )
    print(f"Total point failures across all iterations: {total_failures}")

    T_final_rep = points_state[0]["T"]
    T_changed = abs(T_final_rep - T_initial_rep) > 1e-9
    print(f"Representative point 0: initial T = {T_initial_rep:.4f} K, final T = {T_final_rep:.4f} K")
    print(f"Sanity check (final T differs from initial T): {'PASS' if T_changed else 'FAIL'}")

    n_written, header = write_comsol_csv(last_checked["points"], CSV_PATH)
    print(f"\nWrote {CSV_PATH}: {n_written} point(s), columns {header}")
    print("This CSV is what COMSOL's Definitions -> Functions -> Interpolation node would import.")


if __name__ == "__main__":
    main()
