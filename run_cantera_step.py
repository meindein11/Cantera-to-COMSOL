"""
run_cantera_step.py

Reads comsol_state.json (written by write_comsol_state.py), checks it
isn't stale, calls compute_source_terms() from the ignition script once
per mesh point in the batch, and writes cantera_result.json.

The ignition module and the Cantera mechanism (a ct.Solution built from
"mech") are each loaded/built exactly ONCE per run_step() call and reused
across every point in the batch - re-parsing the mechanism file per point
would be far too expensive for a real many-point COMSOL export.

Accepted input: either the primary batch schema (top-level "points" list)
or the legacy flat single-point schema (no "points" key - treated as one
point with point_id=0), both documented in write_comsol_state.py.

x and y (spatial coordinates [m] in COMSOL's domain) are read from each
input point and carried through UNCHANGED into the corresponding output
entry - this script never computes or modifies them, it only relays them
alongside the Cantera-computed fields so the result file has
(x, y, T, Y, net_production_rates, heat_release_rate) together per point,
which is the row structure COMSOL's spatial interpolation import needs.

Output schema of cantera_result.json is always the batch schema, even if
the input was a single legacy point:

{
    "timestamp": float,
    "points": [
        {
            "point_id": int or str,
            "x": float, "y": float,          # carried through from input, unchanged
            "T": float, "P": float, "Y": {species_name: float},
            "net_production_rates": {species_name: float},  # [kmol/m^3/s]
            "heat_release_rate": float,                      # [W/m^3]
        },
        # OR, if compute_source_terms() raised for this point:
        {"point_id": int or str, "x": float, "y": float, "error": str},
        ...
    ]
}
"""
import argparse
import importlib.util
import json
import os
import time

import cantera as ct

STALE_THRESHOLD_S = 5.0

_MODULE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Plasma-assisted ignition surrogate using OH radical seeding.py",
)


def _load_ignition_module():
    spec = importlib.util.spec_from_file_location("ignition_module", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _to_jsonable(obj):
    """Recursively convert numpy scalars to plain Python types for json.dump."""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def _load_comsol_state(input_path, stale_threshold):
    with open(input_path, "r") as f:
        state = json.load(f)

    age = time.time() - state["timestamp"]
    if age > stale_threshold:
        print(
            f"[run_cantera_step] WARNING: {input_path} is {age:.2f} s old "
            f"(> {stale_threshold:.1f} s threshold) - COMSOL may not have "
            f"finished writing yet, or this is leftover from a previous run."
        )

    if "points" in state:
        points = state["points"]
    else:
        # Legacy flat single-point schema - fall back to x=y=0.0 since it
        # predates the spatial (x, y) fields.
        points = [dict(state, point_id=state.get("point_id", 0),
                       x=state.get("x", 0.0), y=state.get("y", 0.0))]

    dt = state["dt"]
    mech = state.get("mech", "h2o2.yaml")
    return points, dt, mech


def run_step(input_path="comsol_state.json", output_path="cantera_result.json",
             stale_threshold=STALE_THRESHOLD_S):
    t_start = time.time()

    points, dt, mech = _load_comsol_state(input_path, stale_threshold)
    print(
        f"[run_cantera_step] read {input_path}: {len(points)} point(s), "
        f"dt={dt:.3e} s, mech={mech}"
    )

    # Load the ignition module and build the mechanism context ONCE per
    # run, then reuse both across every point in the batch below.
    ignition = _load_ignition_module()
    gas = ct.Solution(mech)

    entries = []
    n_ok = 0
    n_failed = 0
    failed_ids = []

    t_compute_start = time.time()
    for pt in points:
        point_id = pt.get("point_id")
        x = pt.get("x", 0.0)
        y = pt.get("y", 0.0)
        try:
            result = ignition.compute_source_terms(
                T=pt["T"],
                P=pt["P"],
                Y=pt["Y"],
                dt=dt,
                radical_source=pt.get("radical_source"),
                mech=mech,
                gas=gas,
            )
            entry = _to_jsonable(dict(result))
            entry["point_id"] = point_id
            entry["x"] = x
            entry["y"] = y
            n_ok += 1
        except Exception as e:
            entry = {"point_id": point_id, "x": x, "y": y, "error": str(e)}
            n_failed += 1
            failed_ids.append(point_id)
        entries.append(entry)
    compute_elapsed = time.time() - t_compute_start

    result_out = {
        "timestamp": time.time(),
        "points": entries,
    }
    with open(output_path, "w") as f:
        json.dump(result_out, f, indent=2)

    total_elapsed = time.time() - t_start
    avg_per_point = compute_elapsed / len(points) if points else 0.0

    print(
        f"[run_cantera_step] batch of {len(points)} point(s): {n_ok} ok, {n_failed} failed"
        + (f" (point_ids {failed_ids})" if failed_ids else "")
    )
    print(
        f"[run_cantera_step] compute time {compute_elapsed * 1e3:.2f} ms "
        f"(avg {avg_per_point * 1e3:.3f} ms/point); "
        f"total step time {total_elapsed * 1e3:.2f} ms -> wrote {output_path}"
    )

    return result_out, total_elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, default="comsol_state.json")
    parser.add_argument("--output", type=str, default="cantera_result.json")
    parser.add_argument("--stale-threshold", type=float, default=STALE_THRESHOLD_S)
    args = parser.parse_args()
    run_step(args.input, args.output, args.stale_threshold)


if __name__ == "__main__":
    main()
