"""Replay a single-object depth pair and report its foreground centroid."""
import argparse
import json
import math
from pathlib import Path


def foreground_center(background, current, threshold_mm):
    if not math.isfinite(threshold_mm) or threshold_mm <= 0:
        raise ValueError("threshold_mm must be positive and finite")
    if not background or not background[0] or len(background) != len(current):
        raise ValueError("expected two nonempty depth images of the same size")
    width = len(background[0])
    count = sum_u = sum_v = 0
    for v, (before, after) in enumerate(zip(background, current)):
        if len(before) != width or len(after) != width:
            raise ValueError("depth images must be rectangular and aligned")
        for u, (base, observed) in enumerate(zip(before, after)):
            if not all(math.isfinite(z) and z > 0 for z in (base, observed)):
                continue
            if base - observed > threshold_mm:
                count += 1
                sum_u += u
                sum_v += v
    center = [sum_u / count, sum_v / count] if count else None
    return {"foreground_pixels": count, "center_uv_px": center}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    data = json.loads(parser.parse_args().pair.read_text(encoding="utf-8-sig"))
    print(json.dumps(foreground_center(data["background_mm"], data["current_mm"],
                                       data["threshold_mm"]), indent=2))
