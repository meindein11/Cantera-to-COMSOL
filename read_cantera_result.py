"""
read_cantera_result.py

Reads cantera_result.json (written by run_cantera_step.py) and prints it
in a readable form, simulating what COMSOL's interpolation-function
import step would need to parse. Validates that every successful point
has all expected keys (including the spatial x, y coordinates [m]) and
finite values (no NaN/Inf); points that recorded an "error" from
run_cantera_step.py are reported separately rather than treated as a
validation failure.

Expected schema: see the docstring in run_cantera_step.py.
"""
import argparse
import json
import math

EXPECTED_POINT_KEYS = ["x", "y", "T", "P", "Y", "net_production_rates", "heat_release_rate"]


def _check_finite(value, path):
    if isinstance(value, dict):
        for k, v in value.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite value at {path}: {value}")


def read_result(path="cantera_result.json"):
    with open(path, "r") as f:
        result = json.load(f)

    if "timestamp" not in result:
        raise ValueError(f"{path} is missing top-level 'timestamp'")
    if "points" not in result:
        raise ValueError(f"{path} is missing top-level 'points' list")

    ok_ids = []
    failed_ids = []
    for pt in result["points"]:
        point_id = pt.get("point_id")

        if "error" in pt:
            failed_ids.append(point_id)
            continue

        missing = [k for k in EXPECTED_POINT_KEYS if k not in pt]
        if missing:
            raise ValueError(f"point_id={point_id} is missing expected keys: {missing}")

        for key in EXPECTED_POINT_KEYS:
            _check_finite(pt[key], f"point_id={point_id}.{key}")

        ok_ids.append(point_id)

    result["_ok_point_ids"] = ok_ids
    result["_failed_point_ids"] = failed_ids
    return result


def print_result(result, max_detail=5):
    points = result["points"]
    ok_ids = result.get("_ok_point_ids", [])
    failed_ids = result.get("_failed_point_ids", [])

    print("=== cantera_result.json (batch) ===")
    print(f"timestamp = {result['timestamp']:.6f}")
    summary = f"{len(ok_ids)}/{len(points)} points succeeded, {len(failed_ids)} failed"
    if failed_ids:
        summary += f": point_ids {failed_ids}"
    print(summary)

    by_id = {pt.get("point_id"): pt for pt in points}
    shown = 0
    for point_id in ok_ids:
        if shown >= max_detail:
            break
        pt = by_id[point_id]
        print(
            f"  point_id={point_id} (x={pt['x']:.4f} m, y={pt['y']:.4f} m): "
            f"T={pt['T']:.4f} K, P={pt['P']:.1f} Pa, "
            f"heat_release_rate={pt['heat_release_rate']:.3e} W/m^3"
        )
        shown += 1
    if len(ok_ids) > max_detail:
        print(f"  ... ({len(ok_ids) - max_detail} more succeeded point(s) not shown)")

    for point_id in failed_ids:
        pt = by_id[point_id]
        x, y = pt.get("x"), pt.get("y")
        loc = f" (x={x:.4f} m, y={y:.4f} m)" if x is not None and y is not None else ""
        print(f"  point_id={point_id}{loc}: ERROR - {pt['error']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, default="cantera_result.json")
    args = parser.parse_args()

    result = read_result(args.input)
    print_result(result)


if __name__ == "__main__":
    main()
