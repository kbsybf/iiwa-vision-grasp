"""Mask-based surface orientation: camera-frame PCA and World-plane closing-axis estimation.

思路移植自组内 RobotVison 交接包的 Scripts/plush_geometry.py（掩膜内深度点 PCA），
改为本仓库的毫米制与 [fx, fy, cx, cy] 光线约定，不依赖神经网络或第三方环境。

提供两层接口：
- ``closing_axis(mask, depth_mm, ray)``：相机 XY 平面内 PCA 闭合轴（保留既有口径）。
- ``world_closing_axis(points_world_mm, mode=...)``：把目标顶面 3D 点云投到真实
  World 桌面 XY 平面（消除侧视相机透视拉扁），支持：
  - ``mode="rect"``：最小外接矩形（``cv2.minAreaRect``），适合方块/矩形刚体——
    正方形输出 90° 周期面法向（每次旋转 ≤45°），长方形输出 180° 周期短边闭合轴，
    近似圆形（填充率过低）标为不可靠以回退默认朝向；
  - ``mode="pca"``：2D PCA 短轴（180° 周期），适合毛绒玩偶/长条软体。

输出仍是平面朝向与宽度估计，不包含手指碰撞或桌面间隙校核。
"""
import math

import cv2
import numpy as np

MIN_POINTS = 25
RELIABLE_ASPECT = 1.5
DEFAULT_SQUARE_RATIO = 1.25
DEFAULT_MIN_RECT_FILL = 0.80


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


def shortest_yaw_delta_deg(desired_axis_deg, base_axis_deg, period_deg=180.0):
    """Minimal signed rotation in (-period/2, +period/2] aligning base_axis to desired_axis."""
    for value, name in ((desired_axis_deg, "desired_axis_deg"),
                        (base_axis_deg, "base_axis_deg"),
                        (period_deg, "period_deg")):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if period_deg <= 0:
        raise ValueError("period_deg must be positive")
    half = float(period_deg) / 2.0
    delta = (float(desired_axis_deg) - float(base_axis_deg) + half) % float(period_deg) - half
    if math.isclose(delta, -half, abs_tol=1e-9):
        delta = half
    return float(delta)


def world_closing_axis(points_world_mm, mode="rect", square_ratio=DEFAULT_SQUARE_RATIO,
                       min_rect_fill=DEFAULT_MIN_RECT_FILL, reliable_aspect=RELIABLE_ASPECT):
    """Estimate gripper closing-axis yaw in the World XY table plane.

    ``points_world_mm`` is an (N, 3) or (N, 2) array of target top-surface points in KUKA
    World millimetres. Projecting into World XY before fitting removes side-view perspective
    foreshortening so cubes measure near their true physical side length and edge angles.
    """
    if mode not in ("rect", "pca"):
        raise ValueError("mode must be 'rect' or 'pca'")
    pts = np.asarray(points_world_mm, dtype=float)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError("points_world_mm must have shape (N, 2) or (N, 3)")
    xy = pts[:, :2]
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < MIN_POINTS:
        return None

    if mode == "rect":
        pts32 = xy.astype(np.float32)
        rect = cv2.minAreaRect(pts32)
        box = cv2.boxPoints(rect)
        e0 = box[1] - box[0]
        e1 = box[2] - box[1]
        l0 = float(np.linalg.norm(e0))
        l1 = float(np.linalg.norm(e1))
        if min(l0, l1) < 1e-6:
            return None
        if l0 <= l1:
            short_vec, short_mm, long_mm = e0, l0, l1
        else:
            short_vec, short_mm, long_mm = e1, l1, l0
        hull = cv2.convexHull(pts32)
        hull_area = float(cv2.contourArea(hull))
        fill_ratio = hull_area / max(l0 * l1, 1e-9)
        aspect = long_mm / short_mm
        raw_yaw = float(math.atan2(short_vec[1], short_vec[0]))
        if aspect < float(square_ratio):
            if fill_ratio >= float(min_rect_fill):
                period = math.pi / 2.0
                yaw = raw_yaw % period
                reliable = True
            else:
                period = math.pi
                yaw = raw_yaw % period
                reliable = False
        else:
            period = math.pi
            yaw = raw_yaw % period
            reliable = True
        return {
            "world_orientation_mode": "rect",
            "world_closing_axis_rad": float(yaw),
            "world_closing_axis_deg": float(math.degrees(yaw)),
            "world_closing_period_rad": float(period),
            "world_closing_period_deg": float(math.degrees(period)),
            "world_width_mm": float(short_mm),
            "world_length_mm": float(long_mm),
            "world_aspect": float(aspect),
            "world_rect_fill": float(fill_ratio),
            "world_orientation_reliable": bool(reliable),
            "world_surface_points": int(len(xy)),
        }

    # mode == "pca"
    eig, vec = np.linalg.eigh(np.cov(xy.T))
    major = vec[:, -1]
    minor = np.array([-major[1], major[0]])
    yaw = float(math.atan2(minor[1], minor[0]) % math.pi)
    centered = xy - np.median(xy, axis=0)
    proj_minor = centered @ minor
    proj_major = centered @ major
    short_mm = float(np.percentile(proj_minor, 95) - np.percentile(proj_minor, 5))
    long_mm = float(np.percentile(proj_major, 95) - np.percentile(proj_major, 5))
    aspect = float(eig[-1] / max(eig[0], 1e-12))
    return {
        "world_orientation_mode": "pca",
        "world_closing_axis_rad": float(yaw),
        "world_closing_axis_deg": float(math.degrees(yaw)),
        "world_closing_period_rad": float(math.pi),
        "world_closing_period_deg": 180.0,
        "world_width_mm": float(short_mm),
        "world_length_mm": float(long_mm),
        "world_aspect": float(aspect),
        "world_rect_fill": None,
        "world_orientation_reliable": bool(aspect >= float(reliable_aspect)),
        "world_surface_points": int(len(xy)),
    }
