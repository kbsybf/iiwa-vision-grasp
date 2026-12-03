"""Independent 3D check points in mm against the World frame. No robot connection."""
import argparse
import json
import math
from pathlib import Path

from grasp.pose import validate_rigid

# Acceptance limits from the implementation plan.
LIMITS = {"mean_mm": 20.0, "max_mm": 25.0}

DEMO = {
    "source": "synthetic",
    "T_world_camera": [[0, -1, 0, 100], [1, 0, 0, 20],
                       [0, 0, 1, 50], [0, 0, 0, 1]],
    "points": [{"id": "A", "camera_mm": [10, 20, 300],
                "reference_world_mm": [80, 30, 350]},
               {"id": "B", "camera_mm": [30, 50, 310],
                "reference_world_mm": [47, 46, 360]}],
}


def vector(values, n):
    if not isinstance(values, list) or len(values) != n or not all(
        type(v) in (int, float) and math.isfinite(v) for v in values
    ):
        raise ValueError(f"expected {n} finite numbers")
    return values


def evaluate(data):
    source = data["source"]
    if source not in ("synthetic", "physical"):
        raise ValueError("source must be synthetic or physical")
    matrix = validate_rigid(data["T_world_camera"], "T_world_camera")
    results = []
    seen = set()
    for point in data["points"]:
        name = point["id"]
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("point IDs must be unique nonempty strings")
        seen.add(name)
        camera = vector(point["camera_mm"], 3) + [1]
        reference = vector(point["reference_world_mm"], 3)
        predicted = [sum(x * y for x, y in zip(row, camera)) for row in matrix[:3]]
        delta = [x - y for x, y in zip(predicted, reference)]
        results.append(dict(id=name, delta_mm=delta, error_mm=math.hypot(*delta)))
    if not results:
        raise ValueError("at least one check point required")
    errors = [r["error_mm"] for r in results]
    report = dict(source=source, points=results, mean_mm=sum(errors) / len(errors),
                  max_mm=max(errors), total=len(errors))
    verdict = {"mean_ok": report["mean_mm"] < LIMITS["mean_mm"],
               "max_ok": report["max_mm"] < LIMITS["max_mm"]}
    verdict["pass"] = verdict["mean_ok"] and verdict["max_ok"]
    report["limits"] = LIMITS
    report["verdict"] = verdict
    if "reprojection_residual_px" in data:
        residuals = data["reprojection_residual_px"]
        values = [v for v in residuals if isinstance(v, (int, float)) and math.isfinite(v)]
        if len(values) != len(residuals) or not values:
            raise ValueError("reprojection_residual_px must be a nonempty list of finite numbers")
        report["reprojection_px"] = {"mean": round(sum(values) / len(values), 4), "max": max(values),
                                     "samples": len(values)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--demo", action="store_true")
    options.add_argument("--example", action="store_true")
    options.add_argument("file", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        data = DEMO if args.file is None else json.loads(args.file.read_text("utf-8-sig"))
        print(json.dumps(data if args.example else evaluate(data), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f"Input error: {error}\n")
