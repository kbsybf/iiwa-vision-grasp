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

from grasp.pose import euler_zyx, translate, validate_rigid, world_camera_matrix
from grasp.sequence import plan

DEFAULT_POLICY = {
    "max_tilt_deg": 15.0,
    "min_confidence": 0.5,
    "max_candidates": 20,
    "yaw_offset_deg": 0.0,
    "depth_mismatch_warn_mm": 10.0,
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
