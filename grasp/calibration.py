"""Evaluate independent 3D check points in mm. No robot connection."""
import argparse
import json
import math
from pathlib import Path


DEMO = {
    "source": "synthetic",
    "T_base_camera_mm": [[0, -1, 0, 100], [1, 0, 0, 20],
                         [0, 0, 1, 50], [0, 0, 0, 1]],
    "points": [{"id": "A", "camera_mm": [10, 20, 300],
                "reference_base_mm": [80, 30, 350]},
               {"id": "B", "camera_mm": [30, 50, 310],
                "reference_base_mm": [47, 46, 360]}],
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
    matrix = [vector(row, 4) for row in data["T_base_camera_mm"]]
    if len(matrix) != 4 or matrix[3] != [0, 0, 0, 1]:
        raise ValueError("expected homogeneous 4x4 T_base_camera_mm")
    a, b, c = [row[:3] for row in matrix[:3]]
    cross = [a[(i+1)%3]*b[(i+2)%3] - a[(i+2)%3]*b[(i+1)%3] for i in range(3)]
    if any(abs(math.hypot(*row)-1) > 0.0001 for row in (a, b, c)) or math.dist(cross, c) > 0.0001 or abs(sum(x*y for x, y in zip(a,b))) > 0.0001:
        raise ValueError("expected a right-handed orthonormal rotation")
    results = []
    seen = set()
    for point in data["points"]:
        name = point["id"]
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("point IDs must be unique nonempty strings")
        seen.add(name)
        xyz = vector(point["camera_mm"], 3) + [1]
        ref = vector(point["reference_base_mm"], 3)
        predicted = [sum(x*y for x, y in zip(row, xyz)) for row in matrix[:3]]
        delta = [x-y for x, y in zip(predicted, ref)]
        results.append(dict(id=name, delta_mm=delta, error_mm=math.hypot(*delta)))
    if not results:
        raise ValueError("at least one check point required")
    errors = [r["error_mm"] for r in results]
    return dict(source=source, points=results, mean_mm=sum(errors)/len(errors),
                max_mm=max(errors), below_20_mm=sum(e < 20 for e in errors),
                total=len(errors))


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
