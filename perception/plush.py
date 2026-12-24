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


DEFAULT_TOP_BAND_MM = 6.0


def _largest_component(mask):
    """Keep the largest 8-connected component of a boolean mask."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if stats.shape[0] <= 1:
        return mask
    best = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    return labels == best


def candidate(background, current, intrinsics, policy, depth_scale_mm=1.0, roi_xywh=None,
              return_surface_points=False, return_target_points=False):
    """Locate one target and return its camera-frame point in millimetres.

    depth_scale_mm 是相机原始码值到毫米的乘数（图漾的 DepthScaleUnit）：输出已是毫米
    时填 1.0，0.1 mm 码值时填 0.1。默认 1.0 是为了让合成帧与既有测试不用改，真实
    链路必须由 pipeline 显式传入——缺了就阻断，见 pipeline._missing_input()。

    roi_xywh 是 [x, y, w, h] 像素矩形；给定时先裁切两帧再检测，返回的 uv_px 会加回
    偏移转回全图坐标。用于侧视相机——视野里只有局部是工作台面，整幅图拟合不出桌面。

    侧视相机下目标连通域同时包含「朝向相机的垂直立面」与「顶面」。如果直接在整个
    连通域上做距离变换，抓取点会被立面面积拉到前缘（实测 50 mm 方块可偏 15–25 mm）。
    默认在连通域内先取顶面高度带（``height >= p95 - top_band_mm``，默认 6 mm）并按
    桌面法向高度的局部方差评判平整度（对顶视相机等价于原深度方差，对侧视相机消除视角
    斜率对顶面的误惩罚）；选点时在满足安全净空与平整度的支撑区内兼顾距支撑区质心距离，
    消除扁矩形距离变换脊线导致的左右随机漂移。若顶面带过窄无法放下完整 5×5 支撑窗
    （如尖顶玩偶），自动回退到完整连通域，并在输出中通过 ``surface_band`` 显式标明。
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
    top_band_mm = policy.get("top_band_mm", DEFAULT_TOP_BAND_MM)
    if top_band_mm is not None and (not np.isfinite(top_band_mm) or top_band_mm <= 0):
        raise ValueError("invalid threshold: top_band_mm")
    max_aspect = policy.get("max_aspect")
    if max_aspect is not None and (not np.isfinite(max_aspect) or max_aspect < 1.0):
        raise ValueError("invalid threshold: max_aspect")

    bg_ok = np.isfinite(bg) & (bg > 0)
    plane = table_plane(ray[bg_ok] * bg[bg_ok, None], policy["plane_tol_mm"])
    if plane is None:
        return {"status": "reject", "reason": "table_fit"}
    n, d = plane
    # 空桌背景图在金属反光/螺孔处可能出现 0 值空洞；若直接用 bg_ok 掩膜会挖掉正好
    # 盖在空洞上的真实物体像素（12-23 实测导致整个木块中部被挖空、选点偏到后缘 ~20 mm）。
    # 既已拟合出桌面平面 n·(ray*z)+d=0，背景空洞处用桌面平面深度 -d/(ray·n) 补齐参照。
    ray_dot_n = ray @ n
    plane_z = np.where(ray_dot_n < -1e-6, -d / np.where(ray_dot_n < -1e-6, ray_dot_n, -1.0), np.nan)
    bg_ref = np.where(bg_ok, bg, plane_z)
    z_ok = np.isfinite(z) & (z > 0)
    valid = z_ok & np.isfinite(bg_ref) & (bg_ref > 0)
    clean = np.where(valid, z, 0)
    height = ray_dot_n * clean + d
    raw = valid & ((bg_ref - clean) > policy["min_delta_mm"]) & (height > policy["min_height_mm"])
    mask = cv2.morphologyEx(raw.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ids = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= policy["min_area_px"]) + 1
    if len(ids) != 1:
        return {"status": "reject", "reason": "empty" if len(ids) == 0 else "multiple_targets"}
    target = labels == ids[0]
    if np.any(target[[0, -1], :]) or np.any(target[:, [0, -1]]):
        return {"status": "reject", "reason": "clipped_target"}

    orientation = closing_axis(target, z, ray)
    if max_aspect is not None and orientation is not None \
            and orientation["orientation_aspect"] > max_aspect:
        return {"status": "reject", "reason": "aspect_out_of_range",
                "orientation_aspect": orientation["orientation_aspect"]}

    # Compare local height stability within the selected region. Require a full 5x5 patch.
    # For a top-down camera height == d - z so std(height) == std(z); for a side-view
    # camera std(height) stays small on flat horizontal top faces and large on vertical walls.
    def window_sum(arr):
        return cv2.boxFilter(arr.astype(float), -1, (5, 5), normalize=False)

    def supported(region):
        dist = cv2.distanceTransform(region.astype("uint8"), cv2.DIST_L2, 5)
        local = np.where(region, height, 0.0)
        mean = window_sum(local) / 25
        local_std = np.sqrt(np.maximum(0.0, window_sum(local ** 2) / 25 - mean ** 2))
        ok = region & (window_sum(region) == 25) & (local_std <= policy["max_std_mm"])
        ok &= dist >= policy["min_clearance_px"]
        return dist, local_std, ok

    if top_band_mm is not None:
        top_height = float(np.percentile(height[target], 95))
        top_region = _largest_component(target & (height >= top_height - float(top_band_mm)))
        distance, std, allowed = supported(top_region)
        if allowed.any():
            support, surface_band = top_region, "top"
        else:
            distance, std, allowed = supported(target)
            support, surface_band = target, "full_fallback"
    else:
        distance, std, allowed = supported(target)
        support, surface_band = target, "full"

    if not allowed.any():
        return {"status": "reject", "reason": "no_supported_patch"}
    # 扁矩形/侧视透视顶面的距离变换中间是一条平脊，单纯 argmax 容易随机落在脊线左右端
    # （引入 ±6–8 mm 横偏）；在安全支撑区内引入到支撑区质心的居中项，兼顾净空、平整度与居中。
    av, au = np.nonzero(allowed)
    cv_center, cu_center = float(av.mean()), float(au.mean())
    gv, gu = np.indices(z.shape)
    radial = np.hypot(gu - cu_center, gv - cv_center)
    scale_px = max(float(distance[allowed].max()), 1.0)
    score = distance / ((1.0 + std / policy["max_std_mm"]) * (1.0 + 0.25 * radial / scale_px))
    v, u = np.unravel_index(np.argmax(np.where(allowed, score, -1)), z.shape)
    depth = float(np.median(z[v-2:v+3, u-2:u+3]))
    roi = [int(value) + offset for value, offset in zip(stats[ids[0], :4], (ox, oy, 0, 0))]
    x, y, w, h = [int(value) for value in stats[ids[0], :4]]
    # Holes are invisible to a mask built from valid depth, so measure them in the ROI box.
    background_in_roi = bg_ok[y:y+h, x:x+w]
    depth_in_roi = np.isfinite(z[y:y+h, x:x+w]) & (z[y:y+h, x:x+w] > 0)
    expected = int(background_in_roi.sum())
    invalid_ratio = 1.0 - float((depth_in_roi & background_in_roi).sum()) / expected if expected else 0.0
    result = {"status": "candidate", "uv_px": [int(u) + ox, int(v) + oy],
              "camera_mm": (ray[v, u] * depth).tolist(),
              "clearance_px": float(distance[v, u]), "depth_std_mm": float(std[v, u]),
              "surface_height_mm": float(np.median(height[support])),
              "surface_band": surface_band, "top_band_px": int(support.sum()),
              "mask_px": int(target.sum()), "roi_invalid_depth_ratio": round(invalid_ratio, 4),
              "roi_xywh": roi}
    if orientation is not None:
        result.update(orientation)
    if return_surface_points:
        # 对支撑顶面做 3x3 开运算去掉边缘孤立 1px 噪点，若剩余点数充足则用清理后的掩膜。
        cleaned = cv2.morphologyEx(support.astype("uint8"), cv2.MORPH_OPEN,
                                   np.ones((3, 3), np.uint8)) > 0
        pts_mask = cleaned if int(cleaned.sum()) >= 25 else support
        pts_valid = pts_mask & np.isfinite(z) & (z > 0)
        result["_surface_points_cam_mm"] = ray[pts_valid] * z[pts_valid, None]
    if return_target_points:
        # 完整前景目标掩膜内的有效深度点（Depth 光学系，mm），供 GraspGen 等 3D 抓取模型使用。
        tgt_valid = target & np.isfinite(z) & (z > 0)
        result["_target_points_cam_mm"] = ray[tgt_valid] * z[tgt_valid, None]
    return result


def extract_target_cloud(background, current, intrinsics, policy, depth_scale_mm=1.0,
                         roi_xywh=None, max_points=4096, seed=42, group_close_px=0):
    """提取单个目标在 Depth 光学系下的原始米制点云 (N, 3) float32，不做质心平移。

    默认复用 ``candidate()`` 的全部闸门（桌面拟合、单目标、防截断、支撑窗），把完整目标
    掩膜内的 3D 点换算为米（mm / 1000）并按需确定性下采样，直接满足 GraspGen 输入约定。

    当 ``group_close_px > 0``（如毛绒玩偶存在深色毛缝/眼睛空洞导致单目标被拆成多块时），
    先在前景掩膜上做 ``group_close_px`` 椭圆闭运算聚类连通域（只用于分组，不引入假深度点），
    若聚类后唯一或取最大主目标，则保留该组内全部真实有效前景点。
    """
    if max_points is not None and (type(max_points) is not int or max_points <= 0):
        raise ValueError("max_points must be a positive integer or None")
    if type(group_close_px) is not int or group_close_px < 0:
        raise ValueError("group_close_px must be a non-negative integer")

    res = candidate(background, current, intrinsics, policy,
                    depth_scale_mm=depth_scale_mm, roi_xywh=roi_xywh,
                    return_target_points=True)
    pts_mm = res.pop("_target_points_cam_mm", None)
    if res.get("status") != "candidate" and group_close_px > 0 and res.get("reason") == "multiple_targets":
        # 毛绒玩偶深色毛缝常在深度图产生 5-15 px 空洞把单目标拆碎；仅在分组阶段闭运算合并。
        scale = float(depth_scale_mm)
        bg, z = (np.asarray(a, dtype=float) * scale for a in (background, current))
        ox = oy = 0
        if roi_xywh is not None:
            x, y, w, h = (int(v) for v in roi_xywh)
            ox, oy = x, y
            bg, z = bg[y:y+h, x:x+w], z[y:y+h, x:x+w]
        intrinsic_roi = (intrinsics[0], intrinsics[1], intrinsics[2] - ox, intrinsics[3] - oy)
        ray = rays(z.shape, intrinsic_roi)
        bg_ok = np.isfinite(bg) & (bg > 0)
        plane = table_plane(ray[bg_ok] * bg[bg_ok, None], policy["plane_tol_mm"])
        if plane is None:
            return {"status": "reject", "reason": "table_fit", "candidate": res}
        n, d = plane
        rdn = ray @ n
        plane_z = np.where(rdn < -1e-6, -d / np.where(rdn < -1e-6, rdn, -1.0), np.nan)
        bg_ref = np.where(bg_ok, bg, plane_z)
        z_ok = np.isfinite(z) & (z > 0)
        valid = z_ok & np.isfinite(bg_ref) & (bg_ref > 0)
        clean = np.where(valid, z, 0.0)
        height = rdn * clean + d
        raw = valid & ((bg_ref - clean) > policy["min_delta_mm"]) & (height > policy["min_height_mm"])
        mask = cv2.morphologyEx(raw.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ksize = group_close_px | 1
        grouped = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
        ids = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= policy["min_area_px"]) + 1
        if len(ids) != 1:
            return {"status": "reject", "reason": "empty" if len(ids) == 0 else "multiple_targets",
                    "candidate": res}
        target = (labels == ids[0]) & (mask > 0)
        if np.any(target[[0, -1], :]) or np.any(target[:, [0, -1]]):
            return {"status": "reject", "reason": "clipped_target", "candidate": res}
        pts_mm = ray[target] * z[target, None]
        roi = [int(value) + offset for value, offset in zip(stats[ids[0], :4], (ox, oy, 0, 0))]
        res = {
            "status": "candidate",
            "surface_height_mm": float(np.percentile(height[target], 95)),
            "camera_mm": np.median(pts_mm, axis=0).tolist(),
            "roi_xywh": roi,
            "grouped_fragments": True,
            "mask_px": int(target.sum()),
        }
    elif res.get("status") != "candidate":
        return {"status": "reject", "reason": res.get("reason", "no_candidate"),
                "candidate": res}
    if pts_mm is None or len(pts_mm) == 0:
        return {"status": "reject", "reason": "empty_cloud", "candidate": res}
    pts_m = (np.asarray(pts_mm, dtype=np.float64) / 1000.0).astype(np.float32)
    raw_count = int(len(pts_m))
    if max_points is not None and raw_count > max_points:
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(raw_count, size=max_points, replace=False)
        idx.sort()
        pts_m = pts_m[idx]
    return {
        "status": "ok",
        "points_m": pts_m,
        "num_points_raw": raw_count,
        "num_points": int(len(pts_m)),
        "camera_centroid_m": pts_m.mean(axis=0).astype(float).tolist(),
        "surface_height_mm": res["surface_height_mm"],
        "camera_mm": res["camera_mm"],
        "roi_xywh": res["roi_xywh"],
        "grouped_fragments": bool(res.get("grouped_fragments", False)),
        "candidate": res,
    }

