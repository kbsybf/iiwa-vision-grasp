"""Eye-to-Hand extrinsic (AX=XB) solver: board on the gripper, camera fixed in the cell.

Input per pose is the pair the operator actually records on site: the TCP pose the
controller reports (T_world_tcp) and the board pose measured in the camera
(T_camera_target). Output is T_world_camera, i.e. p_world = T_world_camera @ p_camera.

The solver is deliberately not a black box: it reports the per-pose residual, refuses
degenerate sets (translation-only or single-axis motion makes AX=XB underdetermined),
and re-solves after dropping gross errors instead of only deleting rows.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from grasp.pose import validate_rigid

# The board is carried by the gripper, so at least this many poses are needed before
# the problem is even determined. 20-30 is the field target, 6 is the floor.
MIN_POSES = 6
# Below this the residual is numerical noise, not evidence of a gross error.
ABS_FLOOR_MM = 1.0
# A row is only a gross error if it is also this many times the batch median, so a
# noisy-but-consistent set does not get whittled down until it looks good.
REJECT_RATIO = 2.5
# Absolute quality gate: closure residual above this is a data problem, not one bad row.
FIT_LIMIT_MM = 10.0
# Dropping more than this fraction means the set is bad, not that a few rows are bad.
MAX_DROP_FRACTION = 0.2
# Rotation coverage gates: at least one relative rotation this large, and axes that
# span three dimensions instead of lying on one line or one plane.
MIN_RELATIVE_DEG = 20.0
MIN_AXIS_SPAN = 0.15

METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def _inverse(matrix):
    rotation = matrix[:3, :3]
    result = np.eye(4)
    result[:3, :3] = rotation.T
    result[:3, 3] = -rotation.T @ matrix[:3, 3]
    return result


def _pose(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(rotation, dtype=float)
    matrix[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return matrix


def _angle_deg(rotation):
    return math.degrees(float(Rotation.from_matrix(rotation).magnitude()))


def _mean_pose(matrices):
    rotations = Rotation.from_matrix([m[:3, :3] for m in matrices])
    return _pose(rotations.mean().as_matrix(),
                 np.mean([m[:3, 3] for m in matrices], axis=0))


def load_poses(data):
    """Validate the pose list into (id, T_world_tcp, T_camera_target) tuples."""
    poses = data.get("poses")
    if not isinstance(poses, list):
        raise ValueError("poses must be a list")
    if len(poses) < MIN_POSES:
        raise ValueError(f"at least {MIN_POSES} poses required, got {len(poses)}")
    loaded, seen = [], set()
    for index, item in enumerate(poses, 1):
        name = str(item.get("id") or f"p{index:02d}")
        if name in seen:
            raise ValueError(f"duplicate pose id: {name}")
        seen.add(name)
        if "T_world_tcp" not in item or "T_camera_target" not in item:
            raise ValueError(f"pose {name} needs T_world_tcp and T_camera_target")
        loaded.append((name,
                       validate_rigid(item["T_world_tcp"], f"{name}.T_world_tcp"),
                       validate_rigid(item["T_camera_target"], f"{name}.T_camera_target")))
    return loaded


def spread(poses):
    """How much rotation the set actually covers — the AX=XB conditioning gate."""
    angles, axes = [], []
    for i in range(len(poses)):
        for j in range(i + 1, len(poses)):
            relative = poses[i][1][:3, :3].T @ poses[j][1][:3, :3]
            vector = Rotation.from_matrix(relative).as_rotvec()
            angle = float(np.linalg.norm(vector))
            if angle > 1e-6:
                angles.append(math.degrees(angle))
                axes.append(vector / angle)
    result = {"pairs": len(angles),
              "max_relative_deg": round(max(angles), 2) if angles else 0.0,
              "axis_span": 0.0,
              "degenerate": True, "warnings": []}
    if len(axes) >= 3:
        singular = np.linalg.svd(np.asarray(axes), compute_uv=False)
        result["axis_span"] = round(float(singular[2] / singular[0]), 3)
    if not angles:
        result["warnings"].append("所有位姿姿态相同（纯平移），AX=XB 无解")
    elif result["max_relative_deg"] < MIN_RELATIVE_DEG:
        result["warnings"].append(
            f"最大相对转角 {result['max_relative_deg']:g}° < {MIN_RELATIVE_DEG:g}°，"
            "单轴小角度会让外参在其他区域全错")
    if result["axis_span"] < MIN_AXIS_SPAN:
        result["warnings"].append(
            f"旋转轴跨度 {result['axis_span']:g} < {MIN_AXIS_SPAN:g}，"
            "轴共线或共面，需要至少 3 个不平行的旋转轴")
    result["degenerate"] = bool(result["warnings"])
    return result


def solve(poses, method="PARK"):
    """Return (T_world_camera, T_gripper_target) from validated pose tuples."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}")
    # Convention fixed by a synthetic round trip, not by the doc wording: feeding
    # A = T_gripper2base and B = T_camera_target returns X = T_base2camera directly,
    # with Y = T_target2gripper as the constant. The other three combinations are
    # off by hundreds of mm even on noise-free data.
    a = [_inverse(pose[1]) for pose in poses]
    b = [pose[2] for pose in poses]
    try:
        r_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
            [m[:3, :3] for m in a], [m[:3, 3].reshape(3, 1) for m in a],
            [m[:3, :3] for m in b], [m[:3, 3].reshape(3, 1) for m in b],
            method=METHODS[method])
    except cv2.error as error:
        raise ValueError(f"手眼解算失败，位姿集可能仍退化：{error}") from None
    camera = validate_rigid(_pose(r_cam2gripper, t_cam2gripper), "T_world_camera")
    # The board sits rigidly in the gripper, so every pose predicts the same Y.
    board = _mean_pose([m @ camera @ n for m, n in zip(a, b)])
    return camera, board


def residuals(poses, camera, board):
    """Per-pose closure error: how far the implied board pose is from the consensus."""
    table = []
    for name, t_world_tcp, t_camera_target in poses:
        # Every pose implies the same target-to-gripper pose; deviation is the residual.
        implied = _inverse(t_world_tcp) @ camera @ t_camera_target
        delta = _inverse(board) @ implied
        table.append({"id": name,
                      "mm": round(float(np.linalg.norm(delta[:3, 3])), 3),
                      "deg": round(_angle_deg(delta[:3, :3]), 3)})
    return table


def evaluate(data, method="PARK", sigma=3.0):
    """Solve, drop gross errors, solve again, and report what the set can support."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive")
    poses = load_poses(data)
    coverage = spread(poses)
    report = {"source": data.get("source", "physical"), "method": method,
              "poses_total": len(poses), "spread": coverage}
    if coverage["degenerate"]:
        report["status"] = "degenerate"
        report["detail"] = "旋转覆盖不足，先补位姿再解；这一组解出来也是错的"
        return report

    used, dropped = list(poses), []
    budget = max(1, int(len(poses) * MAX_DROP_FRACTION))
    while True:
        camera, board = solve(used, method)
        table = residuals(used, camera, board)
        values = [row["mm"] for row in table]
        middle = float(np.median(values))
        mad = float(np.median([abs(value - middle) for value in values]))
        limit = max(sigma * 1.4826 * mad, REJECT_RATIO * middle, ABS_FLOOR_MM)
        worst = max(table, key=lambda row: row["mm"])
        if worst["mm"] <= limit or len(dropped) >= budget or len(used) <= MIN_POSES:
            break
        used = [pose for pose in used if pose[0] != worst["id"]]
        dropped.append({"id": worst["id"], "mm": worst["mm"],
                        "limit_mm": round(limit, 3),
                        "reason": f"残差 {worst['mm']:g} mm > {sigma:g}σ 阈值 {limit:.2f} mm"})

    values = [row["mm"] for row in table]
    degrees = [row["deg"] for row in table]
    report.update({
        "status": "ok" if worst["mm"] <= FIT_LIMIT_MM else "poor_fit",
        "T_world_camera": camera.tolist(),
        "T_gripper_target": board.tolist(),
        "poses_used": [pose[0] for pose in used],
        "poses_dropped": dropped,
        "residual": {"mean_mm": round(float(np.mean(values)), 3),
                     "max_mm": round(float(max(values)), 3),
                     "mean_deg": round(float(np.mean(degrees)), 3),
                     "max_deg": round(float(max(degrees)), 3),
                     "drop_limit_mm": round(limit, 3),
                     "fit_limit_mm": FIT_LIMIT_MM,
                     "table": table},
    })
    if report["status"] == "poor_fit":
        report["detail"] = ("剔除后闭合残差仍超 " + f"{FIT_LIMIT_MM:g} mm："
                            "更像标定板位姿估计差或深度质量差，不是个别粗差；"
                            "先查板子反光、板子是否夹稳、位姿多样性")
    report["next"] = ("把 T_world_camera 填进 examples/demo_config.json，"
                      "再用 python -m grasp.calibration 拿未参与标定的独立点复核 <20 mm")
    return report


def demo(noise_mm=0.0, noise_deg=0.0, outlier=None, seed=7, count=20):
    """Synthetic set with a known answer, so the solver itself can be checked offline."""
    rng = np.random.default_rng(seed)
    camera = _pose(Rotation.from_euler("ZYX", [15.0, 180.0, 3.0], degrees=True).as_matrix(),
                   [320.0, -180.0, 1180.0])
    board = _pose(Rotation.from_euler("ZYX", [0.0, 0.0, 12.0], degrees=True).as_matrix(),
                  [0.0, 0.0, -95.0])
    poses = []
    for index in range(count):
        # Tilted axes on purpose: a single axis would make AX=XB degenerate.
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        # 20-30 deg per pose, as the calibration playbook requires.
        angle = math.radians(rng.uniform(20.0, 30.0))
        rotation = Rotation.from_rotvec(axis * angle).as_matrix()
        tcp = _pose(rotation, [400.0 + rng.uniform(-120, 120),
                               60.0 + rng.uniform(-120, 120),
                               330.0 + rng.uniform(-60, 60)])
        measured = _inverse(camera) @ tcp @ board
        if noise_mm or noise_deg:
            jitter = _pose(Rotation.from_rotvec(
                rng.normal(size=3) * math.radians(noise_deg)).as_matrix(),
                rng.normal(size=3) * noise_mm)
            measured = measured @ jitter
        if outlier is not None and index == outlier[0]:
            measured = measured @ _pose(np.eye(3), [outlier[1], 0.0, 0.0])
        poses.append({"id": f"p{index + 1:02d}", "T_world_tcp": tcp.tolist(),
                      "T_camera_target": measured.tolist()})
    return {"source": "synthetic", "poses": poses}, camera


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="合成数据自检（已知真值）")
    source.add_argument("--input", type=Path, help="现场记录的位姿 JSON")
    parser.add_argument("--method", default="PARK", choices=sorted(METHODS))
    parser.add_argument("--sigma", type=float, default=3.0, help="粗差剔除阈值（倍 robust σ）")
    parser.add_argument("--noise", action="store_true",
                        help="demo 用：加 1.5 mm/0.3° 噪声并注入一个 60 mm 粗差")
    parser.add_argument("--out", type=Path, help="把报告写成 JSON")
    args = parser.parse_args()

    try:
        if args.demo:
            data, truth = demo(*(1.5, 0.3, (5, 60.0)) if args.noise else ())
            report = evaluate(data, args.method, args.sigma)
            if report.get("T_world_camera"):
                error = _inverse(np.asarray(report["T_world_camera"])) @ truth
                report["truth_check"] = {
                    "translation_mm": round(float(np.linalg.norm(error[:3, 3])), 4),
                    "rotation_deg": round(_angle_deg(error[:3, :3]), 4)}
        else:
            report = evaluate(json.loads(args.input.read_text("utf-8-sig")),
                              args.method, args.sigma)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f"Input error: {error}\n")

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
