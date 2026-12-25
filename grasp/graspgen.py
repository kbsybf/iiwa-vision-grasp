"""GraspGen 6-DoF 候选接入：相机系（米）→ 世界系 T_world_tcp。不连机器人、不依赖 torch。

上游：https://github.com/NVlabs/GraspGen（commit 2dd8852e1be60f5f9d277fafcc621835cdf59110，
NVIDIA License；权重在 Hugging Face `adithyamurali/GraspGenModels`）。模型推理在云端 GPU 的
ZMQ 服务上跑，本模块只消费导出的候选 JSON（格式见 docs/graspgen.md），不加载模型。

上游约定（docs/GRIPPER_DESCRIPTION.md）：
- 每个 4x4 位姿是夹爪 base link 在输入点云坐标系下的位姿，平移单位米；
- +Z 为接近方向，+X 为两指闭合方向；指尖/TCP 系在 base 系 +Z 方向 depth 处。

本仓库约定（grasp/pose.py、grasp/tcp_four_point.py）：
- 抓取系原点在指尖/接触点，+Z 沿接近方向，两指张开方向沿抓取系 Y（T_grasp_tcp 的 R=I 约定）；
- T_grasp_tcp 把抓取系映射到控制柜 TCP，必须实测。

于是一个候选落成目标：
    T_camera_grasp = P @ translate(0, 0, depth_mm) @ Rz(-90deg + yaw_offset_deg)
    T_world_grasp  = T_world_camera @ T_camera_grasp
    T_world_tcp    = T_world_grasp @ T_grasp_tcp

发给 GraspGen 的点云是从 Depth 像素反投影出来的，所以变换到 World 时必须用
Depth→World 的有效矩阵。配置里的 ``T_world_camera`` 与 ``pipeline.py`` 同义，是
在手眼板图像（Texture 系）上解出的 Texture→World 外参；当同时给出 ``T_texture_depth``
（出厂 Texture→Depth）时，``world_camera_matrix`` 会把 ``inv(T_texture_depth)``
折进去，得到本模块要用的 Depth→World。不要把已经折好的 Depth→World 矩阵再填进
``T_world_camera`` 并同时保留 ``T_texture_depth``——那会把基线逆变换乘两次，在本机
实测基线下 0.65 m 处偏约 55 mm、1.25 m 处偏约 85 mm。只有手眼本身就在 Depth 系
求解、且不提供 ``T_texture_depth`` 时，才直接填 Depth→World 矩阵。

本模块只做坐标换算、顶抓倾角过滤、置信度阈值与排序；桌面间隙、手指碰撞、可达性与夹爪
实测开口仍未校核——候选不是验收通过的目标，最终真值仍看独立点误差与 30 次连续测试。
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from grasp.pose import (choose_wrist_yaw_deg, euler_zyx, pose_from_xyz_abc,
                        rotate_abc_world_z, tcp_from_tip,
                        tilt_from_vertical_deg, translate, validate_rigid,
                        world_camera_matrix)
from grasp.sequence import plan

DEFAULT_POLICY = {
    "max_tilt_deg": 15.0,
    "min_confidence": 0.5,
    "max_candidates": 20,
    "yaw_offset_deg": 0.0,
    "depth_mismatch_warn_mm": 10.0,
}

DEFAULT_VERTICAL_POLICY = {
    "max_tilt_deg": 15.0,
    "min_confidence": 0.5,
    "max_candidates": 20,
    "depth_mismatch_warn_mm": 10.0,
    "min_tip_z_mm": 5.0,
    "tip_depth_offset_mm": 0.0,
    "max_base_tilt_deg": 5.0,
    "base_closing_axis_world_deg": 0.0,
    "base_a7_deg": 80.38,
    "max_abs_a7_deg": 165.0,
    "max_delta_deg": None,
    "yaw_offset_deg": 0.0,
    # 可选：传入实测 World 点云时启用 AG-95 指垫区实心宽度与防顶边浅抓过滤（默认 None 关闭）。
    "min_local_span_mm": None,
    "max_local_span_mm": None,
    "max_local_half_mm": None,
    "max_tip_z_quantile": None,
    "min_pregrasp_clearance_mm": None,
}

ALLOWED_UNITS = ("m",)
REQUIRED_FRAME = "camera_depth_optical"
UPSTREAM_SOURCE = "graspgen"

DEMO_CONFIG = {
    # 合成相机：桌面正上方 900 mm 向下看，Depth 光学系 z 朝下。
    "T_world_camera": [[1.0, 0.0, 0.0, 0.0],
                       [0.0, -1.0, 0.0, 0.0],
                       [0.0, 0.0, -1.0, 900.0],
                       [0.0, 0.0, 0.0, 1.0]],
    # 合成 TCP：200 mm 量级杆长，不是实测值。
    "T_grasp_tcp": [[1.0, 0.0, 0.0, 0.5765],
                    [0.0, 1.0, 0.0, -2.9987],
                    [0.0, 0.0, 1.0, -200.4494],
                    [0.0, 0.0, 0.0, 1.0]],
}


def _finite_number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def parse_result(data):
    """Validate a GraspGen candidate export and normalise metres → millimetres."""
    if not isinstance(data, dict):
        raise ValueError("result must be a JSON object")
    if data.get("source") != UPSTREAM_SOURCE:
        raise ValueError("source must be 'graspgen'（其它来源不要走这个入口）")
    if data.get("frame") != REQUIRED_FRAME:
        raise ValueError("frame must be 'camera_depth_optical'（Depth 光学系，与 pipeline 点云一致）")
    if data.get("unit") not in ALLOWED_UNITS:
        raise ValueError("unit must be 'm'（GraspGen 按米训练；本模块换算成 mm，不接受其他单位）")

    gripper = data.get("gripper")
    if not isinstance(gripper, dict):
        raise ValueError("gripper must be an object with depth_m")
    depth_m = _finite_number(gripper.get("depth_m"), "gripper.depth_m")
    if depth_m <= 0:
        raise ValueError("gripper.depth_m must be positive（base link → 指尖，米）")
    name = gripper.get("name", "unknown")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("gripper.name must be a nonempty string")
    opening = gripper.get("max_opening_m")
    if opening is not None:
        opening = _finite_number(opening, "gripper.max_opening_m")
        if opening <= 0:
            raise ValueError("gripper.max_opening_m must be positive when present")

    grasps = data.get("grasps")
    confidences = data.get("confidences")
    if not isinstance(grasps, list) or not isinstance(confidences, list):
        raise ValueError("grasps and confidences must be lists")
    if not grasps or len(grasps) != len(confidences):
        raise ValueError("grasps and confidences must be nonempty lists of equal length")

    poses = []
    for index, raw in enumerate(grasps):
        try:
            pose = validate_rigid(raw, f"grasps[{index}]")
        except (TypeError, ValueError) as error:
            raise ValueError(f"grasps[{index}]: {error}") from error
        pose = pose.copy()
        pose[:3, 3] *= 1000.0
        poses.append(pose)

    scores = np.asarray(
        [_finite_number(value, f"confidences[{index}]") for index, value in enumerate(confidences)],
        dtype=float)
    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("confidences must be within [0, 1]（判别器分数，不是宽度或米数）")

    return {
        "grasps_mm": np.stack(poses),
        "confidences": scores,
        "gripper": {
            "name": name.strip(),
            "depth_mm": depth_m * 1000.0,
            "max_opening_mm": None if opening is None else opening * 1000.0,
        },
    }


def _policy(overrides):
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("policy must be an object")
    unknown = sorted(set(overrides or {}) - set(DEFAULT_POLICY))
    if unknown:
        raise ValueError("unknown policy key(s): " + ", ".join(unknown))
    policy = dict(DEFAULT_POLICY)
    policy.update(overrides or {})
    for key in ("max_tilt_deg", "min_confidence", "yaw_offset_deg", "depth_mismatch_warn_mm"):
        policy[key] = _finite_number(policy[key], key)
    if not 0.0 <= policy["max_tilt_deg"] <= 180.0:
        raise ValueError("max_tilt_deg must be within 0-180")
    if not 0.0 <= policy["min_confidence"] <= 1.0:
        raise ValueError("min_confidence must be within 0-1")
    if policy["depth_mismatch_warn_mm"] < 0.0:
        raise ValueError("depth_mismatch_warn_mm must be non-negative")
    if type(policy["max_candidates"]) is not int or policy["max_candidates"] <= 0:
        raise ValueError("max_candidates must be a positive integer")
    return policy


def to_targets(data, config, policy=None):
    """Convert GraspGen candidates into World-frame T_world_tcp targets for this repo."""
    policy = _policy(policy)
    parsed = parse_result(data)

    if config.get("T_world_camera") is None:
        return {"status": "blocked", "reason": "no_extrinsics",
                "detail": "先按 D3–D5 冻结 T_world_camera；没有外参不生成目标",
                "candidates": []}
    if config.get("T_grasp_tcp") is None:
        return {"status": "blocked", "reason": "tcp_uncalibrated",
                "detail": "先按 KUKA 流程测工具 TCP，填入 T_grasp_tcp",
                "candidates": []}

    t_world_camera = world_camera_matrix(config["T_world_camera"], config.get("T_texture_depth"))
    t_grasp_tcp = validate_rigid(config["T_grasp_tcp"], "T_grasp_tcp")
    gripper = parsed["gripper"]
    warnings = []

    measured_mm = float(np.linalg.norm(t_grasp_tcp[:3, 3]))
    if measured_mm < 1.0:
        warnings.append("T_grasp_tcp 平移接近 0，可能仍是法兰中心，先做工具 TCP 标定")
    elif abs(gripper["depth_mm"] - measured_mm) > policy["depth_mismatch_warn_mm"]:
        warnings.append(
            f"GraspGen 夹爪 depth={gripper['depth_mm']:.1f} mm 与实测接触点距离 {measured_mm:.1f} mm "
            f"相差 {gripper['depth_mm'] - measured_mm:+.1f} mm，接触点会整体偏移")

    # GraspGen +X 是闭合方向；本仓库抓取系 Y 是两指张开方向（R=I 约定），
    # 所以抓取系绕接近轴比 GraspGen 多转 -90°。yaw_offset_deg 吸收安装绕 Z 偏角。
    depth_step = translate([0.0, 0.0, gripper["depth_mm"]])
    depth_step[:3, :3] = _rot_z(math.radians(-90.0 + policy["yaw_offset_deg"]))

    rejected = {"confidence": 0, "tilt": 0, "max_candidates": 0}
    accepted = []
    total = len(parsed["grasps_mm"])
    for index in range(total):
        confidence = float(parsed["confidences"][index])
        if confidence < policy["min_confidence"]:
            rejected["confidence"] += 1
            continue

        camera_grasp = validate_rigid(parsed["grasps_mm"][index] @ depth_step, "T_camera_grasp")
        world_grasp = validate_rigid(t_world_camera @ camera_grasp, "T_world_grasp")
        approach = world_grasp[:3, 2]
        cos_tilt = float(np.clip(approach @ np.array([0.0, 0.0, -1.0]), -1.0, 1.0))
        tilt = math.degrees(math.acos(cos_tilt))
        if tilt > policy["max_tilt_deg"] + 1e-9:
            rejected["tilt"] += 1
            continue

        t_world_tcp = validate_rigid(world_grasp @ t_grasp_tcp, "T_world_tcp")
        accepted.append({
            "grasp_index": index,
            "confidence": confidence,
            "tilt_deg": tilt,
            "T_world_grasp": world_grasp.tolist(),
            "T_world_tcp": t_world_tcp.tolist(),
            "xyz_mm": t_world_tcp[:3, 3].tolist(),
            "xyz_m": (t_world_tcp[:3, 3] / 1000.0).tolist(),
            "abc_rad": euler_zyx(t_world_tcp[:3, :3]),
        })

    accepted.sort(key=lambda item: (-item["confidence"], item["grasp_index"]))
    if len(accepted) > policy["max_candidates"]:
        rejected["max_candidates"] = len(accepted) - policy["max_candidates"]
        accepted = accepted[:policy["max_candidates"]]

    result = {
        "status": "ok" if accepted else "reject",
        "total": total,
        "accepted": len(accepted),
        "rejected": rejected,
        "gripper": gripper,
        "policy": policy,
        "warnings": warnings,
        "candidates": accepted,
    }
    if not accepted:
        result["reason"] = "filtered_out"
    return result


def _vertical_policy(overrides, config):
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("policy must be an object")
    unknown = sorted(set(overrides or {}) - set(DEFAULT_VERTICAL_POLICY))
    if unknown:
        raise ValueError("unknown vertical policy key(s): " + ", ".join(unknown))
    policy = dict(DEFAULT_VERTICAL_POLICY)
    auto_yaw_cfg = config.get("auto_yaw") if isinstance(config.get("auto_yaw"), dict) else {}
    for key in ("base_closing_axis_world_deg", "base_a7_deg", "max_abs_a7_deg", "max_delta_deg"):
        if key in auto_yaw_cfg:
            policy[key] = auto_yaw_cfg[key]
    policy.update(overrides or {})
    for key in ("max_tilt_deg", "min_confidence", "depth_mismatch_warn_mm",
                "min_tip_z_mm", "tip_depth_offset_mm", "max_base_tilt_deg",
                "base_closing_axis_world_deg", "max_abs_a7_deg", "yaw_offset_deg"):
        policy[key] = _finite_number(policy[key], key)
    if policy["base_a7_deg"] is not None:
        policy["base_a7_deg"] = _finite_number(policy["base_a7_deg"], "base_a7_deg")
    if policy["max_delta_deg"] is not None:
        policy["max_delta_deg"] = _finite_number(policy["max_delta_deg"], "max_delta_deg")
        if policy["max_delta_deg"] < 0:
            raise ValueError("max_delta_deg must be non-negative")
    for key in ("min_local_span_mm", "max_local_span_mm", "max_local_half_mm",
                "min_pregrasp_clearance_mm"):
        if policy[key] is not None:
            policy[key] = _finite_number(policy[key], key)
            if policy[key] < 0:
                raise ValueError(f"{key} must be non-negative")
    if policy["max_tip_z_quantile"] is not None:
        policy["max_tip_z_quantile"] = _finite_number(policy["max_tip_z_quantile"], "max_tip_z_quantile")
        if not 0.0 < policy["max_tip_z_quantile"] <= 1.0:
            raise ValueError("max_tip_z_quantile must be within (0, 1]")
    if not 0.0 <= policy["max_tilt_deg"] <= 180.0:
        raise ValueError("max_tilt_deg must be within 0-180")
    if not 0.0 <= policy["min_confidence"] <= 1.0:
        raise ValueError("min_confidence must be within 0-1")
    if policy["depth_mismatch_warn_mm"] < 0.0:
        raise ValueError("depth_mismatch_warn_mm must be non-negative")
    if policy["max_abs_a7_deg"] <= 0.0:
        raise ValueError("max_abs_a7_deg must be positive")
    if type(policy["max_candidates"]) is not int or policy["max_candidates"] <= 0:
        raise ValueError("max_candidates must be a positive integer")
    return policy


def _local_cloud_span(pts_world_mm, tip_xy, tip_z_mm, closing_deg, pad_height_mm=34.0,
                      band_half_mm=15.0):
    """统计沿候选闭合轴、AG-95 指垫高度区间 [tip_z, tip_z + pad_height] 内的实测点云宽度。"""
    c1, s1 = math.cos(math.radians(closing_deg)), math.sin(math.radians(closing_deg))
    axis = np.array([c1, s1], dtype=float)
    perp = np.array([-s1, c1], dtype=float)
    rel = pts_world_mm[:, :2] - np.asarray(tip_xy, dtype=float)
    z_lo = max(float(tip_z_mm), 15.0)
    z_hi = float(tip_z_mm) + float(pad_height_mm)
    band = (np.abs(rel @ perp) <= band_half_mm) & (pts_world_mm[:, 2] >= z_lo) & (pts_world_mm[:, 2] <= z_hi)
    count = int(band.sum())
    if count < 20:
        return {"span_mm": 0.0, "max_half_mm": float("inf"), "band_points": count}
    proj = rel[band] @ axis
    p5, p95 = float(np.percentile(proj, 5)), float(np.percentile(proj, 95))
    return {"span_mm": p95 - p5, "max_half_mm": max(abs(p5), abs(p95)), "band_points": count}


def to_vertical_executable(data, config, policy=None, frame_id=None, object_height_mm=None,
                           cloud_world_mm=None):
    """第一阶段验证：把 GraspGen 候选投影到竖直顶抓，输出可直接给 grasp_run --align-a7 执行的 JSON。

    做法：
    1. 保留 GraspGen 在 World 系预测的指尖接触点 ``tip_mm``；
    2. 过滤低置信度、大倾角（> max_tilt_deg）、低于桌面安全高度（tip_z < min_tip_z_mm）
       及超出 A7 关节限位的候选；
    3. 将 GraspGen 闭合轴（+X）投影到 World XY 桌面平面，按 180° 并行夹爪对称性选取离
       竖直 SAFE 基础姿态 ``tool_abc_rad`` 最近且满足 A7 限位的 ``delta_yaw_deg``；
    4. 用 ``rotate_abc_world_z`` + ``tcp_from_tip`` 生成精确竖直的 ``T_world_tcp`` 与六步序列，
       并输出与 ``pipeline.py`` 一致的 ``grasp`` / ``plan`` 顶层结构。
    """
    policy = _vertical_policy(policy, config)
    parsed = parse_result(data)
    fid = frame_id or "graspgen-01"

    def blocked(reason, detail):
        return {
            "status": "blocked",
            "reason": reason,
            "detail": detail,
            "source": UPSTREAM_SOURCE,
            "frame_id": fid,
            "grasp": {"status": "blocked", "reason": reason, "detail": detail},
            "graspgen": {"total": len(parsed["grasps_mm"]), "accepted": 0,
                         "gripper": parsed["gripper"], "policy": policy, "candidates": []},
        }

    if config.get("T_world_camera") is None:
        return blocked("no_extrinsics", "先按 D3–D5 冻结 T_world_camera；没有外参不生成目标")
    if config.get("T_grasp_tcp") is None:
        return blocked("tcp_uncalibrated", "先按 KUKA 流程测工具 TCP，填入 T_grasp_tcp")
    tool_abc = config.get("tool_abc_rad")
    if tool_abc is None:
        return blocked("no_tool_abc", "第一阶段竖直顶抓需提供竖直 SAFE 的 tool_abc_rad")
    base_tilt = tilt_from_vertical_deg(tool_abc)
    if base_tilt > policy["max_base_tilt_deg"]:
        return blocked(
            "tool_not_vertical",
            f"基础 tool_abc_rad 倾角 {base_tilt:.1f}° > {policy['max_base_tilt_deg']:g}°，"
            "第一阶段竖直顶抓要求先摆正到竖直 SAFE 构型")

    t_world_camera = world_camera_matrix(config["T_world_camera"], config.get("T_texture_depth"))
    t_grasp_tcp = validate_rigid(config["T_grasp_tcp"], "T_grasp_tcp")
    gripper = parsed["gripper"]
    warnings = []

    measured_mm = float(np.linalg.norm(t_grasp_tcp[:3, 3]))
    if measured_mm < 1.0:
        warnings.append("T_grasp_tcp 平移接近 0，可能仍是法兰中心，先做工具 TCP 标定")
    elif abs(gripper["depth_mm"] - measured_mm) > policy["depth_mismatch_warn_mm"]:
        warnings.append(
            f"GraspGen 夹爪 depth={gripper['depth_mm']:.1f} mm 与实测接触点距离 {measured_mm:.1f} mm "
            f"相差 {gripper['depth_mm'] - measured_mm:+.1f} mm，接触点会整体偏移")

    tip_local = np.array([0.0, 0.0, gripper["depth_mm"], 1.0], dtype=float)
    pts_w = None
    max_raw_tip_z = None
    cloud_max_z = None
    if cloud_world_mm is not None:
        pts_w = np.asarray(cloud_world_mm, dtype=float)
        if pts_w.ndim != 2 or pts_w.shape[1] != 3 or len(pts_w) == 0:
            raise ValueError("cloud_world_mm must have shape (N, 3)")
        cloud_max_z = float(pts_w[:, 2].max())
        if policy["max_tip_z_quantile"] is not None:
            max_raw_tip_z = float(np.quantile(pts_w[:, 2], policy["max_tip_z_quantile"]))

    rejected = {"confidence": 0, "tilt": 0, "table_z": 0, "a7_limit": 0,
                "local_span": 0, "shallow_tip": 0, "max_candidates": 0}
    accepted = []
    total = len(parsed["grasps_mm"])

    for index in range(total):
        confidence = float(parsed["confidences"][index])
        if confidence < policy["min_confidence"]:
            rejected["confidence"] += 1
            continue

        world_p = validate_rigid(t_world_camera @ parsed["grasps_mm"][index], "T_world_base")
        raw_approach = world_p[:3, 2]
        cos_tilt = float(np.clip(raw_approach @ np.array([0.0, 0.0, -1.0]), -1.0, 1.0))
        raw_tilt = math.degrees(math.acos(cos_tilt))
        if raw_tilt > policy["max_tilt_deg"] + 1e-9:
            rejected["tilt"] += 1
            continue

        raw_tip_world = (world_p @ tip_local)[:3]
        if max_raw_tip_z is not None and float(raw_tip_world[2]) > max_raw_tip_z + 1e-9:
            rejected["shallow_tip"] += 1
            continue
        tip_world = raw_tip_world - np.array([0.0, 0.0, policy["tip_depth_offset_mm"]], dtype=float)
        if float(tip_world[2]) < policy["min_tip_z_mm"] - 1e-9:
            rejected["table_z"] += 1
            continue

        closing_world = world_p[:3, 0]
        if math.hypot(float(closing_world[0]), float(closing_world[1])) < 1e-6:
            rejected["tilt"] += 1
            continue
        desired_deg = (math.degrees(math.atan2(float(closing_world[1]), float(closing_world[0])))
                       + policy["yaw_offset_deg"]) % 180.0

        local_span_info = None
        if pts_w is not None and any(
                policy[k] is not None for k in ("min_local_span_mm", "max_local_span_mm", "max_local_half_mm")):
            local_span_info = _local_cloud_span(pts_w, tip_world[:2], float(tip_world[2]), desired_deg)
            if policy["min_local_span_mm"] is not None and local_span_info["span_mm"] < policy["min_local_span_mm"]:
                rejected["local_span"] += 1
                continue
            if policy["max_local_span_mm"] is not None and local_span_info["span_mm"] > policy["max_local_span_mm"]:
                rejected["local_span"] += 1
                continue
            if policy["max_local_half_mm"] is not None and local_span_info["max_half_mm"] > policy["max_local_half_mm"]:
                rejected["local_span"] += 1
                continue

        picked = choose_wrist_yaw_deg(
            desired_deg,
            policy["base_closing_axis_world_deg"],
            period_deg=180.0,
            base_a7_deg=policy["base_a7_deg"],
            max_abs_a7_deg=policy["max_abs_a7_deg"],
            max_delta_deg=policy["max_delta_deg"],
        )
        if picked is None:
            rejected["a7_limit"] += 1
            continue

        delta_deg = picked["delta_yaw_deg"]
        effective_abc = rotate_abc_world_z(tool_abc, delta_deg)
        t_world_tcp = tcp_from_tip(tip_world, effective_abc, t_grasp_tcp)
        t_world_grasp = pose_from_xyz_abc(tip_world, effective_abc)
        item = {
            "grasp_index": index,
            "confidence": confidence,
            "raw_tilt_deg": round(raw_tilt, 2),
            "tilt_deg": round(tilt_from_vertical_deg(effective_abc), 2),
            "snapped_vertical": True,
            "raw_tip_mm": raw_tip_world.tolist(),
            "tip_mm": tip_world.tolist(),
            "tip_depth_offset_mm": policy["tip_depth_offset_mm"],
            "desired_closing_axis_world_deg": round(desired_deg, 2),
            "delta_yaw_deg": round(delta_deg, 2),
            "target_a7_deg": (None if picked["target_a7_deg"] is None
                              else round(picked["target_a7_deg"], 2)),
            "T_world_grasp": t_world_grasp.tolist(),
            "T_world_tcp": t_world_tcp.tolist(),
            "xyz_mm": t_world_tcp[:3, 3].tolist(),
            "xyz_m": (t_world_tcp[:3, 3] / 1000.0).tolist(),
            "abc_rad": euler_zyx(t_world_tcp[:3, :3]),
        }
        if local_span_info is not None:
            item["local_span_mm"] = round(local_span_info["span_mm"], 1)
            item["local_max_half_mm"] = round(local_span_info["max_half_mm"], 1)
        accepted.append(item)

    accepted.sort(key=lambda item: (-item["confidence"], abs(item["delta_yaw_deg"]), item["grasp_index"]))
    if len(accepted) > policy["max_candidates"]:
        rejected["max_candidates"] = len(accepted) - policy["max_candidates"]
        accepted = accepted[:policy["max_candidates"]]

    graspgen_meta = {
        "total": total,
        "accepted": len(accepted),
        "rejected": rejected,
        "gripper": gripper,
        "policy": policy,
        "warnings": list(warnings),
        "candidates": accepted,
    }
    if not accepted:
        return {
            "status": "reject",
            "reason": "filtered_out",
            "source": UPSTREAM_SOURCE,
            "frame_id": fid,
            "grasp": {"status": "blocked", "reason": "filtered_out"},
            "graspgen": graspgen_meta,
        }

    top = accepted[0]
    grasp_warnings = list(warnings)
    if top["raw_tilt_deg"] > 5.0:
        grasp_warnings.append(
            f"最高分候选原始倾角 {top['raw_tilt_deg']:.1f}° 已投影至竖直顶抓（第一阶段验证）")

    place_tcp = None
    place = config.get("place_mm")
    if place is not None:
        if object_height_mm is not None:
            height = float(object_height_mm)
        else:
            height = max(float(top["tip_mm"][2]), 20.0)
            grasp_warnings.append(
                f"未提供 object_height_mm，放件高度按抓点 Z 估算为 {height:.1f} mm；"
                "建议传入 --meta 或 --object-height-mm")
        place_tip = np.asarray(place, dtype=float) + np.array([0.0, 0.0, height])
        place_tcp = tcp_from_tip(place_tip, top["abc_rad"], t_grasp_tcp)[:3, 3].tolist()

    grasp_payload = {
        "status": "ok",
        "T_world_tcp": top["T_world_tcp"],
        "T_world_grasp": top["T_world_grasp"],
        "xyz_mm": top["xyz_mm"],
        "xyz_m": top["xyz_m"],
        "abc_rad": top["abc_rad"],
        "tool_abc_rad": list(top["abc_rad"]),
        "raw_tip_mm": top["raw_tip_mm"],
        "tip_mm": top["tip_mm"],
        "tip_depth_offset_mm": top["tip_depth_offset_mm"],
        "tilt_deg": top["tilt_deg"],
        "raw_tilt_deg": top["raw_tilt_deg"],
        "confidence": top["confidence"],
        "grasp_index": top["grasp_index"],
        "snapped_vertical": True,
        "auto_yaw": {
            "enabled": True,
            "applied": True,
            "mode": "graspgen",
            "base_closing_axis_world_deg": policy["base_closing_axis_world_deg"],
            "desired_closing_axis_world_deg": top["desired_closing_axis_world_deg"],
            "period_deg": 180.0,
            "delta_yaw_deg": top["delta_yaw_deg"],
            "target_a7_deg": top["target_a7_deg"],
            "base_tool_abc_rad": [float(v) for v in tool_abc],
            "effective_tool_abc_rad": list(top["abc_rad"]),
        },
        "warnings": grasp_warnings,
    }
    if place_tcp is not None:
        grasp_payload["place_tcp_mm"] = place_tcp

    plan_cfg = dict(config.get("plan") or {})
    if cloud_max_z is not None and policy["min_pregrasp_clearance_mm"] is not None:
        needed_pre = (cloud_max_z + policy["min_pregrasp_clearance_mm"]) - float(top["tip_mm"][2])
        cur_pre = float(plan_cfg.get("pre_grasp_mm", 80.0))
        if needed_pre > cur_pre:
            plan_cfg["pre_grasp_mm"] = round(needed_pre, 1)
            grasp_warnings.append(
                f"目标最高点 Z={cloud_max_z:.1f} mm，自动将 pre_grasp_mm 由 {cur_pre:g} 抬高至 "
                f"{plan_cfg['pre_grasp_mm']:g} mm 以保证指尖净空 >= {policy['min_pregrasp_clearance_mm']:g} mm")
    step_plan = plan(top["T_world_tcp"], place, plan_cfg or None, place_tcp_mm=place_tcp,
                     a7_align_deg=top["delta_yaw_deg"])
    return {
        "status": "candidate",
        "source": UPSTREAM_SOURCE,
        "frame_id": fid,
        "world_surface_mm": top["tip_mm"],
        "surface_height_mm": None if object_height_mm is None else float(object_height_mm),
        "grasp": grasp_payload,
        "plan": step_plan,
        "graspgen": graspgen_meta,
    }


def demo_data():
    """Synthetic GraspGen export for --demo and tests; not real model output."""
    def pose(rotation, t_m):
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = t_m
        return matrix.tolist()

    return {
        "source": UPSTREAM_SOURCE,
        "frame": REQUIRED_FRAME,
        "unit": "m",
        "_note": "合成候选，仅验证转换/过滤/坐标链，不是 GraspGen 实跑输出",
        "gripper": {"name": "robotiq_2f_140", "depth_m": 0.195, "max_opening_m": 0.136},
        "grasps": [
            pose(np.eye(3), [0.05, 0.02, 0.60]),
            pose(_rot_z(math.radians(90.0)), [0.10, -0.03, 0.58]),
            pose(_rot_x(math.radians(30.0)), [-0.05, 0.04, 0.55]),
            pose(np.eye(3), [0.0, 0.0, 0.50]),
        ],
        "confidences": [0.81, 0.92, 0.88, 0.20],
    }


def _rot_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="GraspGen 候选 JSON → World 系 T_world_tcp（离线，不连机器人）")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="合成候选自检（不连模型）")
    source.add_argument("--input", type=Path, help="GraspGen 候选 JSON（格式见 docs/graspgen.md）")
    parser.add_argument("--config", type=Path,
                        help="JSON：T_world_camera / T_texture_depth / T_grasp_tcp / place_mm / plan")
    parser.add_argument("--out", type=Path, help="把结果写成 JSON")
    parser.add_argument("--max-tilt-deg", type=float, default=DEFAULT_POLICY["max_tilt_deg"])
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_POLICY["min_confidence"])
    parser.add_argument("--max-candidates", type=int, default=DEFAULT_POLICY["max_candidates"])
    parser.add_argument("--yaw-offset-deg", type=float, default=DEFAULT_POLICY["yaw_offset_deg"],
                        help="工具安装绕 Z 的固定偏角（与 yaw_deg 同义，默认 0）")
    parser.add_argument("--with-plan", action="store_true",
                        help="用最高分候选接 grasp.sequence.plan，输出六步序列")
    parser.add_argument("--executable", action="store_true",
                        help="第一阶段竖直顶抓可执行模式：投影至竖直 SAFE + A7 对齐，输出可直接喂 grasp_run --align-a7")
    parser.add_argument("--meta", type=Path,
                        help="可选：点云导出元数据 JSON（自动读取 frame_id 与 surface_height_mm）")
    parser.add_argument("--object-height-mm", type=float, default=None,
                        help="可选：目标高度 mm（用于 --executable 模式下 place_mm 反算）")
    parser.add_argument("--min-tip-z-mm", type=float, default=DEFAULT_VERTICAL_POLICY["min_tip_z_mm"],
                        help="--executable 模式下允许的最低抓点 Z（mm，防撞桌，默认 5）")
    parser.add_argument("--tip-depth-offset-mm", type=float,
                        default=DEFAULT_VERTICAL_POLICY["tip_depth_offset_mm"],
                        help="--executable 模式下沿 World -Z 下压偏置（mm，如 AG-95 指垫中点 17.0）")
    parser.add_argument("--base-closing-axis-deg", type=float, default=None,
                        help="--executable 模式下 SAFE 基础闭合轴在 World XY 的角度（度，默认 0）")
    parser.add_argument("--base-a7-deg", type=float, default=None,
                        help="--executable 模式下 SAFE 起点 A7 角度（度，默认 80.38）")
    parser.add_argument("--max-abs-a7-deg", type=float, default=None,
                        help="--executable 模式下 A7 绝对值上限（度，默认 165）")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            data = demo_data()
            config = dict(DEMO_CONFIG)
            if args.config:
                config.update(json.loads(args.config.read_text("utf-8-sig")))
        else:
            if args.config is None:
                raise ValueError("--input 必须显式给 --config（外参与 TCP 不能从别处猜）")
            data = json.loads(args.input.read_text("utf-8-sig"))
            config = json.loads(args.config.read_text("utf-8-sig"))

        if args.executable:
            meta = {}
            if args.meta is not None:
                meta = json.loads(args.meta.read_text("utf-8-sig"))
            obj_h = (args.object_height_mm if args.object_height_mm is not None
                     else meta.get("surface_height_mm"))
            vpolicy = {
                "max_tilt_deg": args.max_tilt_deg,
                "min_confidence": args.min_confidence,
                "max_candidates": args.max_candidates,
                "yaw_offset_deg": args.yaw_offset_deg,
                "min_tip_z_mm": args.min_tip_z_mm,
                "tip_depth_offset_mm": args.tip_depth_offset_mm,
            }
            if args.base_closing_axis_deg is not None:
                vpolicy["base_closing_axis_world_deg"] = args.base_closing_axis_deg
            if args.base_a7_deg is not None:
                vpolicy["base_a7_deg"] = args.base_a7_deg
            if args.max_abs_a7_deg is not None:
                vpolicy["max_abs_a7_deg"] = args.max_abs_a7_deg
            result = to_vertical_executable(
                data, config, vpolicy,
                frame_id=meta.get("frame_id"),
                object_height_mm=obj_h,
            )
        else:
            policy = {
                "max_tilt_deg": args.max_tilt_deg,
                "min_confidence": args.min_confidence,
                "max_candidates": args.max_candidates,
                "yaw_offset_deg": args.yaw_offset_deg,
            }
            result = to_targets(data, config, policy)
            if args.with_plan and result.get("status") == "ok":
                top = result["candidates"][0]
                result["plan"] = plan(top["T_world_tcp"], config.get("place_mm"), config.get("plan"))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f"Input error: {error}\n")

    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
