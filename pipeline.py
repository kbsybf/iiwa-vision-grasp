"""Offline entry: one depth frame in, candidate point and step plan out. No robot connection."""
import argparse
import json
from pathlib import Path
import numpy as np
from grasp.pose import tcp_target, validate_rigid
from grasp.sequence import plan
from perception.plush import candidate


def _grasp(result, config):
    """Attach the World surface point, TCP target and step plan when the inputs allow it."""
    if result["status"] != "candidate":
        result["grasp"] = {"status": "blocked", "reason": "no_candidate",
                           "detail": result.get("reason", "")}
        return result
    extrinsic = config.get("T_world_camera")
    if extrinsic is None:
        result["grasp"] = {"status": "blocked", "reason": "no_extrinsics"}
        return result
    t_world_camera = validate_rigid(extrinsic, "T_world_camera")
    surface = (t_world_camera @ [*result["camera_mm"], 1])[:3]
    result["world_surface_mm"] = surface.tolist()
    if config.get("T_grasp_tcp") is None:
        result["grasp"] = {"status": "blocked", "reason": "tcp_uncalibrated",
                           "detail": "先按 KUKA 流程测工具 TCP，填入 T_grasp_tcp"}
        return result
    pose = tcp_target(surface, config.get("yaw_deg", 0.0), config["T_grasp_tcp"],
                      config.get("grasp_depth_mm", 0.0))
    result["grasp"] = {"status": "ok", **pose}
    result["plan"] = plan(pose["T_world_tcp"], config.get("place_mm"), config.get("plan"))
    return result


def replay(bg, current, config):
    source = config["source"]
    if source not in ("synthetic", "recorded"):
        raise ValueError("source must be synthetic or recorded")
    result = candidate(bg, current, config["intrinsics"], config["thresholds"])
    result["source"] = source
    result["frame_id"] = config["frame_id"]
    return _grasp(result, config)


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
    parser.add_argument("--config", type=Path,
                        help="JSON overriding the demo config, e.g. extrinsics and TCP")
    args = parser.parse_args()
    if args.demo:
        config = dict(DEMO_CONFIG)
        if args.config:
            config.update(json.loads(args.config.read_text(encoding="utf-8-sig")))
        result = replay(*demo(), config)
    else:
        config = json.loads(args.record.read_text(encoding="utf-8-sig"))
        with np.load(args.record.parent / config["frames_npz"], allow_pickle=False) as frames:
            result = replay(frames["background_mm"], frames["current_mm"], config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
