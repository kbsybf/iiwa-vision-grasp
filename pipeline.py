"""Offline entry: one depth frame in, candidate point and step plan out. No robot connection."""
import argparse
import json
from pathlib import Path
import numpy as np
from grasp.pose import (tcp_from_surface, tcp_from_tip, tcp_target,
                        validate_rigid, world_camera_matrix)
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
    # 手眼外参在 Texture 系求解，感知点云在 Depth 系反投影；给出出厂
    # Texture->Depth 外参时先对齐相机系，否则几十毫米系统误差（见 pose.py）。
    t_world_camera = world_camera_matrix(extrinsic, config.get("T_texture_depth"))
    surface = (t_world_camera @ [*result["camera_mm"], 1])[:3]
    result["world_surface_mm"] = surface.tolist()
    if config.get("T_grasp_tcp") is None:
        result["grasp"] = {"status": "blocked", "reason": "tcp_uncalibrated",
                           "detail": "先按 KUKA 流程测工具 TCP，填入 T_grasp_tcp"}
        return result
    tool_abc = config.get("tool_abc_rad")
    depth_mode = config.get("grasp_depth_mode", "approach")
    if depth_mode not in ("approach", "vertical"):
        raise ValueError("grasp_depth_mode must be approach or vertical")
    place_tcp = None
    if tool_abc is None:
        pose = tcp_target(surface, config.get("yaw_deg", 0.0), config["T_grasp_tcp"],
                          config.get("grasp_depth_mm", 0.0))
    else:
        # 实测姿态模式：现场工具是 27° 倾斜，plan 必须带真实 A/B/C 才不会被
        # grasp_run 的起点姿态闸门拒绝，也不会把垂直姿态的路径当成已验证路径。
        pose = tcp_from_surface(surface, tool_abc, config["T_grasp_tcp"],
                                config.get("grasp_depth_mm", 0.0),
                                vertical_depth=(depth_mode == "vertical"))
        pose.setdefault("warnings", [])
        if config.get("yaw_deg") not in (None, 0.0):
            pose["warnings"].append(
                "yaw_deg 在实测 tool_abc_rad 模式下被忽略，朝向由 A/B/C 决定")
        # place_mm 是方块底面落点；尖端要抬到落点+方块高，再按实测姿态换 TCP。
        place = config.get("place_mm")
        if place is not None:
            height = result.get("surface_height_mm")
            if height is None:
                raise ValueError("tool_abc_rad 模式下放件需要 surface_height_mm")
            tip = np.asarray(place, dtype=float) + np.array([0.0, 0.0, float(height)])
            place_tcp = tcp_from_tip(tip, tool_abc, config["T_grasp_tcp"])[:3, 3].tolist()
            pose["place_tcp_mm"] = place_tcp
    result["grasp"] = {"status": "ok", **pose}
    result["plan"] = plan(pose["T_world_tcp"], config.get("place_mm"), config.get("plan"),
                          place_tcp_mm=place_tcp)
    return result


def _missing_input(config):
    """现场实测才能填的输入；缺一个就停，绝不假设。

    depth_scale_mm 单独列在这里，因为它的失效方式最隐蔽：系数错 k 倍，所有坐标等比
    缩放，而 plane_tol_mm / min_height_mm 这些阈值仍是"毫米"的字面值——结果是检测不到
    目标、或检测到错误的目标，症状看起来像感知算法坏了，实际是单位错了。
    """
    if config.get("depth_scale_mm") is None:
        return ("no_depth_scale",
                "深度原始码值到毫米的乘数未提供（相机 DepthScaleUnit）；"
                "1.0 表示 SDK 已输出毫米")
    return None, ""


def replay(bg, current, config):
    source = config["source"]
    if source not in ("synthetic", "recorded"):
        raise ValueError("source must be synthetic or recorded")
    reason, detail = _missing_input(config)
    if reason:
        return {"status": "reject", "reason": reason, "detail": detail,
                "source": source, "frame_id": config.get("frame_id"),
                "grasp": {"status": "blocked", "reason": reason}}
    result = candidate(bg, current, config["intrinsics"], config["thresholds"],
                       config["depth_scale_mm"], config.get("roi_xywh"))
    result["source"] = source
    result["frame_id"] = config["frame_id"]
    return _grasp(result, config)


DEMO_CONFIG = {"source": "synthetic", "frame_id": "demo-01",
               "intrinsics": [150, 150, 40, 32],
               # 合成帧本身就是毫米，所以 1.0；真实帧由 --record 的 JSON 给
               "depth_scale_mm": 1.0,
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
