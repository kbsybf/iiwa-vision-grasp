"""四点法工具 TCP 解算：示教器位姿读数 → Tcp1 系下的接触点偏移 p 与残差。

只解位置，不解姿态
------------------
四点法是让工具上的同一个物理点依次碰同一个空间固定点 q。第 i 个姿态满足

    R_i · p + t_i = q

其中 (R_i, t_i) 是示教器在「工具 Gripper / TCP Tcp1 / 全局」页显示的实际位置
（当前 Tcp1 与法兰根重合，即法兰系）。p 是接触点在 Tcp1 系下的坐标，q 是固定点
的 World 坐标。未知 6 个、每点 3 个方程，4 点共 12 个方程 → 6 个多余自由度看残差。
KUKA 的 A/B/C 是内禀 ZYX：R = Rz(A)·Ry(B)·Rx(C)，与 grasp/pose.py 同一约定。

四点法**不能**给出工具绕 Z 的安装角（ABC）：绕接触点的任意旋转都满足同一组位置
读数。本模块按仓库约定把抓取系与 Tcp1 取同姿态（R = I），两指张开方向与 Tcp1 的
Y 轴对齐；现场安装若有固定偏角，用配置里的 yaw_deg 吸收。

判据
----
- 设计矩阵秩必须为 6，否则 p 沿不可观方向（例如所有姿态只绕同一轴转）直接拒绝；
- 残差 r_i = |R_i p + t_i - q| 量的是「四点是否真的碰同一个点」，不是机器人精度；
- 留一法（n≥4）看重解后 p 的漂移，是最便宜的粗差检查；
- 筛查阈值 10 mm / 15 mm 只用于把明显有问题的数据标成 check，不是验收口径。
"""
import argparse
import itertools
import json
import math

import numpy as np

from grasp.pose import pose_from_xyz_abc

DEG = math.pi / 180.0
MIN_POINTS = 4
RESIDUAL_SCREEN_MM = 10.0
LOO_SCREEN_MM = 15.0


def parse_point(text):
    """`标签|X,Y,Z|A,B,C` 或 `X,Y,Z|A,B,C`（mm/度）→ (label, xyz, abc)。"""
    parts = [item.strip() for item in str(text).split("|")]
    if len(parts) == 3:
        label, xyz_text, abc_text = parts
    elif len(parts) == 2:
        label, (xyz_text, abc_text) = "point", parts
    else:
        raise ValueError("每个点要写成 标签|X,Y,Z|A,B,C 或 X,Y,Z|A,B,C")
    numbers = []
    for chunk in (xyz_text, abc_text):
        try:
            values = [float(v) for v in chunk.replace(";", ",").split(",")]
        except ValueError:
            raise ValueError(f"「{chunk}」里有不是数字的项")
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"「{chunk}」应为 3 个有限数")
        numbers.append(values)
    return label or "point", numbers[0], numbers[1]


def _fit(poses):
    matrices = [pose_from_xyz_abc(xyz, [value * DEG for value in abc])
                for xyz, abc in poses]
    design = np.vstack([np.hstack([T[:3, :3], -np.eye(3)]) for T in matrices])
    rhs = np.hstack([-T[:3, 3] for T in matrices])
    singular = np.linalg.svd(design, compute_uv=False)
    rank = int(np.linalg.matrix_rank(design))
    if rank < 6:
        raise ValueError(f"姿态变化不足或绕同一轴：设计矩阵秩 {rank}/6，偏移 p 不可观")
    solution = np.linalg.lstsq(design, rhs, rcond=None)[0]
    p, q = solution[:3], solution[3:]
    residuals = [float(np.linalg.norm(T[:3, :3] @ p + T[:3, 3] - q))
                 for T in matrices]
    return {
        "p_mm": p, "q_mm": q, "residuals_mm": residuals, "design": design,
        "singular_values": singular, "matrices": matrices, "rank": rank,
    }


def _relative_angles_deg(matrices):
    angles = []
    for first, second in itertools.combinations(range(len(matrices)), 2):
        relative = matrices[first][:3, :3].T @ matrices[second][:3, :3]
        cosine = max(-1.0, min(1.0, (float(np.trace(relative)) - 1.0) / 2.0))
        angles.append(math.degrees(math.acos(cosine)))
    return angles


def grasp_tcp_matrix(p_mm):
    """由 Tcp1 系下的接触点偏移 p 生成 T_grasp_tcp（R = I，平移 = -p）。"""
    p = np.asarray(p_mm, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("p_mm 应为 3 个有限数")
    matrix = np.eye(4)
    matrix[:3, 3] = -p
    return matrix


def solve(points):
    """points: [(xyz_mm, abc_deg), ...]，至少 4 个 → 结果字典（JSON 可序列化）。"""
    if len(points) < MIN_POINTS:
        raise ValueError(f"四点法至少 {MIN_POINTS} 个姿态，收到 {len(points)} 个")
    fit = _fit(points)
    p, q = fit["p_mm"], fit["q_mm"]
    residuals = np.asarray(fit["residuals_mm"])
    dof = 3 * len(points) - 6
    sigma = math.sqrt(float((residuals ** 2).sum()) / dof)
    covariance = sigma ** 2 * np.linalg.inv(fit["design"].T @ fit["design"])
    p_std = np.sqrt(np.diag(covariance)[:3])

    loo = []
    for index in range(len(points)):
        subset = [point for position, point in enumerate(points) if position != index]
        try:
            sub_fit = _fit(subset)
            delta = float(np.linalg.norm(sub_fit["p_mm"] - p))
            loo.append({"dropped": index, "p_mm": sub_fit["p_mm"].tolist(),
                        "delta_mm": delta, "solvable": True})
        except ValueError as error:
            loo.append({"dropped": index, "p_mm": None, "delta_mm": None,
                        "solvable": False, "detail": str(error)})
    deltas = [item["delta_mm"] for item in loo if item["delta_mm"] is not None]
    loo_max = (max(deltas) if deltas and len(deltas) == len(loo) else None)

    angles = _relative_angles_deg(fit["matrices"])
    rms = float(np.sqrt((residuals ** 2).mean()))
    ok = (rms <= RESIDUAL_SCREEN_MM
          and float(residuals.max()) <= RESIDUAL_SCREEN_MM
          and loo_max is not None and loo_max <= LOO_SCREEN_MM)
    return {
        "p_mm": p.tolist(),
        "p_norm_mm": float(np.linalg.norm(p)),
        "fixed_point_mm": q.tolist(),
        "residuals_mm": residuals.tolist(),
        "rms_mm": rms,
        "max_residual_mm": float(residuals.max()),
        "sigma_point_mm": sigma,
        "p_std_mm": p_std.tolist(),
        "rank": fit["rank"],
        "singular_values": fit["singular_values"].tolist(),
        "orientation_spread_deg": {"min": min(angles), "max": max(angles)},
        "leave_one_out": loo,
        "leave_one_out_max_delta_mm": loo_max,
        "T_grasp_tcp": grasp_tcp_matrix(p).tolist(),
        "verdict": "ok" if ok else "check",
        "note": "四点法只解位置；R = I 表示抓取系与 Tcp1 同姿态，安装偏角由 yaw_deg 吸收",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="四点法工具 TCP：示教器读数 → p 与残差")
    parser.add_argument("--point", action="append", required=True,
                        help="标签|X,Y,Z|A,B,C（mm/度），至少 4 个；标签可省")
    args = parser.parse_args(argv)
    parsed = [parse_point(text) for text in args.point]
    result = solve([(xyz, abc) for _, xyz, abc in parsed])
    result["labels"] = [label for label, _, _ in parsed]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
