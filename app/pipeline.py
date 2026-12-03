"""Replay a recorded pair or synthetic frame. Produces measurements only."""
import argparse
import json
from pathlib import Path
import numpy as np
from perception.plush import candidate


def replay(bg, current, config):
    source = config["source"]
    if source not in ("synthetic", "recorded"):
        raise ValueError("source must be synthetic or recorded")
    result = candidate(bg, current, config["intrinsics"], config["thresholds"])
    result["source"] = source
    result["frame_id"] = config["frame_id"]
    if "T_world_camera" in config:
        T = np.asarray(config["T_world_camera"], dtype=float)
        if (T.shape != (4, 4) or not np.isfinite(T).all()
                or not np.allclose(T[3], [0, 0, 0, 1])
                or not np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(T[:3,:3]), 1, atol=1e-5)):
            raise ValueError("invalid rigid T_world_camera")
        if result["status"] == "candidate":
            result["world_surface_mm"] = (T @ [*result["camera_mm"], 1])[:3].tolist()
    return result


DEMO_CONFIG = {"source": "synthetic", "frame_id": "demo-01",
               "intrinsics": [150, 150, 40, 32],
               "thresholds": {"plane_tol_mm": 2, "min_height_mm": 10, "min_delta_mm": 8,
                              "max_std_mm": 4, "min_clearance_px": 3, "min_area_px": 40}}


def demo():
    v, u = np.indices((65, 81))
    bg = np.full(v.shape, 700.)
    z = bg.copy()
    body = ((u-40)/13)**2 + ((v-32)/16)**2 <= 1
    z[body] = 650
    z[18:23, 47:52] = 654
    return bg, z


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--record", type=Path, help="JSON metadata; frames_npz relative to this file")
    args = parser.parse_args()
    if args.demo:
        result = replay(*demo(), DEMO_CONFIG)
    else:
        config = json.loads(args.record.read_text(encoding="utf-8-sig"))
        with np.load(args.record.parent / config["frames_npz"], allow_pickle=False) as frames:
            result = replay(frames["background_mm"], frames["current_mm"], config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
