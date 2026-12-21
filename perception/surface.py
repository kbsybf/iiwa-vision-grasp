"""Mask-based surface orientation: closing-axis yaw and projected width in camera frame.

思路移植自组内 RobotVison 交接包的 Scripts/plush_geometry.py（掩膜内深度点 PCA），
改为本仓库的毫米制与 [fx, fy, cx, cy] 光线约定，不依赖神经网络或第三方环境。

输入掩膜来自 perception.plush.candidate 已选出的目标连通域；这里只估计：
- 夹爪闭合轴在相机 XY 平面的方向（弧度，周期 π，不直接当 World yaw 使用）
- 沿闭合轴的 5%–95% 投影宽度（mm）
- 长宽比与方向可信度（短长轴比过小说明近似圆形，方向不可靠）

这是表面点方向，不是经验证的 6D 抓取位姿；桌面间隙、手指碰撞与可达性仍未校核。
"""
import numpy as np

MIN_POINTS = 25
RELIABLE_ASPECT = 1.5


def closing_axis(mask, depth_mm, ray):
    """Return closing-axis estimates for one target mask, or None if too few valid points.

    mask: bool HxW; depth_mm: HxW millimetres along optical Z; ray: HxWx3 unit-Z rays
    in the same (possibly ROI-local) pixel grid.
    """
    mask = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth_mm, dtype=float)
    ray = np.asarray(ray, dtype=float)
    if mask.ndim != 2 or depth.shape != mask.shape or ray.shape != mask.shape + (3,):
        raise ValueError("mask, depth_mm and ray shapes do not match")
    valid = mask & np.isfinite(depth) & (depth > 0) & np.isfinite(ray).all(axis=-1)
    if int(valid.sum()) < MIN_POINTS:
        return None
    xyz = ray[valid] * depth[valid, None]
    xy = xyz[:, :2]
    eig, vec = np.linalg.eigh(np.cov(xy.T))
    major = vec[:, -1]
    minor = np.array([-major[1], major[0]])
    yaw = float(np.arctan2(minor[1], minor[0]) % np.pi)
    projection = (xy - np.median(xy, axis=0)) @ minor
    width = float(np.percentile(projection, 95) - np.percentile(projection, 5))
    aspect = float(eig[-1] / max(eig[0], 1e-12))
    return {"closing_axis_yaw_camera_rad": yaw,
            "closing_axis_yaw_period_rad": float(np.pi),
            "closing_axis_width_mm": width,
            "orientation_aspect": aspect,
            "orientation_reliable": bool(aspect >= RELIABLE_ASPECT)}
