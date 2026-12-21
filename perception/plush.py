"""Single-target offline depth processing.

相机输出的是"原始码值"，不是毫米。换算只在 candidate() 入口做一次（depth_scale_mm），
从这里往下全链路都是 mm，所以所有阈值不必跟着相机单位改——它们只表达毫米含义。
"""
import cv2
import numpy as np

from perception.surface import closing_axis


def rays(shape, intrinsics):
    fx, fy, cx, cy = np.asarray(intrinsics, dtype=float)
    if not np.all(np.isfinite(intrinsics)) or min(fx, fy) <= 0:
        raise ValueError("invalid camera intrinsics")
    v, u = np.indices(shape)
    return np.stack(((u - cx) / fx, (v - cy) / fy, np.ones(shape)), axis=-1)


def table_plane(points, tolerance):
    """Fit on empty-table points, with the normal pointing toward the camera."""
    rng = np.random.default_rng(41)
    if len(points) > 6000:
        points = points[rng.choice(len(points), 6000, replace=False)]
    if len(points) < 30:
        return None
    best_count, best = 0, None
    for _ in range(100):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        inside = np.abs((points - a) @ (normal / length)) <= tolerance
        if inside.sum() > best_count:
            best_count, best = inside.sum(), inside
    if best_count < 0.6 * len(points):
        return None
    pts = points[best]
    center = pts.mean(axis=0)
    _, singular, axes = np.linalg.svd(pts - center, full_matrices=False)
    if singular[1] < 1e-6:
        return None
    normal = axes[-1]
    if normal @ center > 0:
        normal = -normal
    return normal, -float(normal @ center)


def candidate(background, current, intrinsics, policy, depth_scale_mm=1.0, roi_xywh=None):
    """Locate one target and return its camera-frame point in millimetres.

    depth_scale_mm 是相机原始码值到毫米的乘数（图漾的 DepthScaleUnit）：输出已是毫米
    时填 1.0，0.1 mm 码值时填 0.1。默认 1.0 是为了让合成帧与既有测试不用改，真实
    链路必须由 pipeline 显式传入——缺了就阻断，见 pipeline._missing_input()。

    roi_xywh 是 [x, y, w, h] 像素矩形；给定时先裁切两帧再检测，返回的 uv_px 会加回
    偏移转回全图坐标。用于侧视相机——视野里只有局部是工作台面，整幅图拟合不出桌面。
    """
    scale = float(depth_scale_mm)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid depth_scale_mm")
    bg, z = (np.asarray(a, dtype=float) * scale for a in (background, current))
    if bg.ndim != 2 or z.shape != bg.shape or min(z.shape) < 5:
        raise ValueError("expected two aligned 2D depth frames")

    ox = oy = 0
    if roi_xywh is not None:
        x, y, w, h = (int(v) for v in roi_xywh)
        if x < 0 or y < 0 or w < 5 or h < 5 or x + w > bg.shape[1] or y + h > bg.shape[0]:
            raise ValueError("invalid roi_xywh")
        ox, oy = x, y
        bg, z = bg[y:y+h, x:x+w], z[y:y+h, x:x+w]

    # 裁切后主点要平移到 ROI 局部坐标，否则光线方向整体偏移。
    intrinsic_roi = (intrinsics[0], intrinsics[1],
                     intrinsics[2] - ox, intrinsics[3] - oy)
    ray = rays(z.shape, intrinsic_roi)
    for key in ("plane_tol_mm", "min_height_mm", "min_delta_mm", "max_std_mm",
                "min_clearance_px", "min_area_px"):
        if not np.isfinite(policy[key]) or policy[key] <= 0:
            raise ValueError("invalid threshold: " + key)
    bg_ok = np.isfinite(bg) & (bg > 0)
    plane = table_plane(ray[bg_ok] * bg[bg_ok, None], policy["plane_tol_mm"])
    if plane is None:
        return {"status": "reject", "reason": "table_fit"}
    n, d = plane
    valid = bg_ok & np.isfinite(z) & (z > 0)
    clean = np.where(valid, z, 0)
    height = (ray @ n) * clean + d
    raw = valid & ((bg - clean) > policy["min_delta_mm"]) & (height > policy["min_height_mm"])
    mask = cv2.morphologyEx(raw.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ids = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= policy["min_area_px"]) + 1
    if len(ids) != 1:
        return {"status": "reject", "reason": "empty" if len(ids) == 0 else "multiple_targets"}
    target = labels == ids[0]
    if np.any(target[[0, -1], :]) or np.any(target[:, [0, -1]]):
        return {"status": "reject", "reason": "clipped_target"}
    distance = cv2.distanceTransform(target.astype("uint8"), cv2.DIST_L2, 5)
    # Compare local depth only within the selected component. Require a full 5x5 patch.
    def window_sum(arr):
        return cv2.boxFilter(arr.astype(float), -1, (5, 5), normalize=False)
    local = np.where(target, clean, 0)
    mean = window_sum(local) / 25
    std = np.sqrt(np.maximum(0, window_sum(local ** 2) / 25 - mean ** 2))
    allowed = target & (window_sum(target) == 25) & (std <= policy["max_std_mm"])
    allowed &= distance >= policy["min_clearance_px"]
    if not allowed.any():
        return {"status": "reject", "reason": "no_supported_patch"}
    score = distance / (1 + std / policy["max_std_mm"])
    v, u = np.unravel_index(np.argmax(np.where(allowed, score, -1)), z.shape)
    depth = float(np.median(z[v-2:v+3, u-2:u+3]))
    roi = [int(value) + offset for value, offset in zip(stats[ids[0], :4], (ox, oy, 0, 0))]
    x, y, w, h = [int(value) for value in stats[ids[0], :4]]
    # Holes are invisible to a mask built from valid depth, so measure them in the ROI box.
    background_in_roi = bg_ok[y:y+h, x:x+w]
    depth_in_roi = np.isfinite(z[y:y+h, x:x+w]) & (z[y:y+h, x:x+w] > 0)
    expected = int(background_in_roi.sum())
    invalid_ratio = 1.0 - float((depth_in_roi & background_in_roi).sum()) / expected if expected else 0.0
    orientation = closing_axis(target, z, ray)
    result = {"status": "candidate", "uv_px": [int(u) + ox, int(v) + oy],
              "camera_mm": (ray[v, u] * depth).tolist(),
              "clearance_px": float(distance[v, u]), "depth_std_mm": float(std[v, u]),
              "surface_height_mm": float(np.median(height[target])),
              "mask_px": int(target.sum()), "roi_invalid_depth_ratio": round(invalid_ratio, 4),
              "roi_xywh": roi}
    if orientation is not None:
        result.update(orientation)
    return result

