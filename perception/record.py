"""相机原始 npz → 可回放的 record（frames.npz + JSON）。离线，不连相机。

为什么单独一层：SDK 落盘的是 `depth_raw`(uint16) + `metadata_json`，pipeline 要的是
`background_mm` / `current_mm` 两个同形数组加一份 JSON。中间差三件事——单位、无效值、
以及**裁 ROI 之后主点必须跟着平移**。主点漏平移不会报错，只会让整幅点云绕错误的光轴
偏，人看到的现象是"手眼标定不准"，于是去重标一遍，问题还在。

`depth_summary()` 存在的理由是为了在回放之前先回答一个更基本的问题：**画面里到底有
没有那张工作台**。有效深度全在 2 m 以外时，回放停在 `table_fit` 不是参数问题，是相机
没对着桌面，此时调阈值纯属浪费。
"""
import argparse
import json
from pathlib import Path

import numpy as np

# README「深度帧记录格式」里那组示例值。真机整定前先用它，但不要当"已整定"引用。
DEFAULT_THRESHOLDS = {
    "plane_tol_mm": 3, "min_height_mm": 12, "min_delta_mm": 10,
    "max_std_mm": 5, "min_clearance_px": 4, "min_area_px": 80,
}


def load_depth(path):
    """读一帧 SDK 落盘的深度图，返回 (depth_mm_float32, metadata dict)。"""
    with np.load(path, allow_pickle=False) as data:
        if "depth_raw" not in data:
            raise ValueError(f"{path} 里没有 depth_raw，这个文件不是相机原始帧")
        depth = data["depth_raw"].astype(np.float32)
        metadata = json.loads(str(data["metadata_json"])) if "metadata_json" in data else {}
    if depth.ndim != 2:
        raise ValueError(f"depth_raw 必须是二维，实际 {depth.shape}")
    return depth, metadata


def scale_to_mm(depth, metadata, depth_scale=None):
    """按 DepthScaleUnit 换算到毫米。系数来源必须明确，缺了就停。"""
    scale = depth_scale if depth_scale is not None else metadata.get("depth_scale_mm")
    if scale is None:
        raise ValueError("缺 depth_scale_mm：SDK 已输出毫米请显式传 1.0，0.1 mm 码值传 0.1")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"depth_scale 非法：{scale}")
    return depth * float(scale), float(scale)


def crop_window(depth, roi):
    """裁剪 ROI，越界直接报错——不许静默截断，裁剪边界错了没人看得出来。"""
    if roi is None:
        return depth, 0, 0
    if len(roi) != 4:
        raise ValueError("roi 必须是 x y w h 四个整数")
    x0, y0, width, height = (int(v) for v in roi)
    rows, cols = depth.shape
    if width <= 0 or height <= 0:
        raise ValueError(f"roi 宽高必须为正：{width}×{height}")
    if x0 < 0 or y0 < 0 or x0 + width > cols or y0 + height > rows:
        raise ValueError(
            f"roi {roi} 超出图像 {cols}×{rows}；越界裁剪会悄悄改变主点，直接拒绝")
    return depth[y0:y0 + height, x0:x0 + width], x0, y0


def intrinsics_for(metadata, x0, y0):
    """出厂内参 + ROI 平移。主点减裁剪偏移，焦距不变。"""
    matrix = metadata.get("sdk_intrinsic_matrix")
    if matrix is None:
        raise ValueError("metadata 里没有 sdk_intrinsic_matrix，请显式给 --intrinsics")
    fx, fy, cx, cy = float(matrix[0][0]), float(matrix[1][1]), float(matrix[0][2]), float(matrix[1][2])
    if fx <= 0 or fy <= 0:
        raise ValueError(f"内参焦距非法：fx={fx}, fy={fy}")
    return [fx, fy, cx - x0, cy - y0]


def depth_summary(depth, blocks=(8, 12), near_mm=1200.0):
    """先回答"画面里有没有工作台"：有效占比、最近距离、近处占比、块状中值。

    near_ratio 是判据的核心——桌面抓取的工作距离在 700–1000 mm 量级，若近处占比为 0，
    回放停在 table_fit 是相机没对着桌面，不是阈值问题。
    """
    valid = depth > 0
    values = depth[valid]
    rows, cols = blocks
    h, w = depth.shape
    grid = []
    for r in range(rows):
        line = []
        for c in range(cols):
            block = depth[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols]
            good = block[block > 0]
            # 不足三成有效就判"无深度"，避免用 1 个像素代表一整块
            line.append(float(np.median(good)) if good.size > block.size * 0.3 else None)
        grid.append(line)
    return {
        "valid_ratio": float(valid.mean()),
        "near_mm": float(near_mm),
        "near_ratio": float((values < near_mm).mean()) if values.size else 0.0,
        "nearest_mm": float(values.min()) if values.size else None,
        "median_mm": float(np.median(values)) if values.size else None,
        "farthest_mm": float(values.max()) if values.size else None,
        "blocks": grid,
    }


def build_record(background_path, current_path, out_dir, roi=None, thresholds=None,
                 frame_id=None, depth_scale=None):
    """写 frames.npz 与 record JSON，返回 record dict。shape 不一致直接拒绝。"""
    background, bg_meta = load_depth(background_path)
    current, cur_meta = load_depth(current_path)
    if background.shape != current.shape:
        raise ValueError(f"背景 {background.shape} 与当前帧 {current.shape} 形状不一致")
    if bg_meta.get("serial") and cur_meta.get("serial") and bg_meta["serial"] != cur_meta["serial"]:
        raise ValueError(f"两帧不是同一台相机：{bg_meta['serial']} vs {cur_meta['serial']}")

    background, actual_scale = scale_to_mm(background, bg_meta, depth_scale)
    current, _ = scale_to_mm(current, cur_meta, depth_scale)
    background, x0, y0 = crop_window(background, roi)
    current, _, _ = crop_window(current, roi)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_name = f"{frame_id or 'frame'}.npz"
    np.savez_compressed(out_dir / frames_name,
                        background_mm=background.astype(np.float32),
                        current_mm=current.astype(np.float32))

    # frames_npz 里存的已经是毫米，pipeline 的 depth_scale_mm 必须为 1.0；写原始换算系数
    # 会让 candidate() 再乘一次（0.1 mm 码值时全图缩 10 倍，阈值却还是毫米字面值）。
    record = {
        "source": "recorded",
        "frame_id": frame_id or Path(current_path).stem,
        "frames_npz": frames_name,
        "intrinsics": intrinsics_for(bg_meta, x0, y0),
        "depth_scale_mm": 1.0,
        "thresholds": dict(thresholds or DEFAULT_THRESHOLDS),
        "_camera": {"model": bg_meta.get("camera"), "serial": bg_meta.get("serial"),
                    "raw_size": [cur_meta.get("width"), cur_meta.get("height")],
                    "roi": list(roi) if roi else None,
                    "crop_offset_px": [x0, y0],
                    "source_depth_scale_mm": actual_scale},
        "_thresholds_note": "示例值，未按本场景整定；roi 裁剪后主点已减去 [x0, y0]；frames_npz 已换算为毫米，depth_scale_mm=1.0",
    }
    (out_dir / f"{record['frame_id']}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", type=Path, required=True, help="空桌原始 npz")
    parser.add_argument("--current", type=Path, required=True, help="当前帧原始 npz")
    parser.add_argument("--out", type=Path, default=Path("records"), help="输出目录")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--frame-id")
    parser.add_argument("--depth-scale", type=float,
                        help="默认取 metadata.depth_scale_mm")
    parser.add_argument("--summary", action="store_true", help="先打深度分布，判桌面在不在画面里")
    parser.add_argument("--replay", action="store_true", help="写完立刻跑一遍 pipeline.replay")
    args = parser.parse_args()

    if args.summary:
        depth, metadata = load_depth(args.current)
        depth, _ = scale_to_mm(depth, metadata, args.depth_scale)
        info = depth_summary(depth)
        print(f"有效 {info['valid_ratio'] * 100:.1f}%  "
              f"最近 {info['nearest_mm']}  中值 {info['median_mm']}  最远 {info['farthest_mm']} mm")
        print(f"近于 {info['near_mm']:.0f} mm 的像素占比 {info['near_ratio'] * 100:.2f}%"
              + ("   ← 画面里没有工作台，先摆相机" if info["near_ratio"] < 0.01 else ""))
        for line in info["blocks"]:
            print(" ".join("    -" if v is None else f"{v:5.0f}" for v in line))
        if not args.replay:
            return

    record = build_record(args.background, args.current, args.out, args.roi,
                          frame_id=args.frame_id, depth_scale=args.depth_scale)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.replay:
        from pipeline import replay
        with np.load(args.out / record["frames_npz"]) as frames:
            result = replay(frames["background_mm"], frames["current_mm"], record)
        print(json.dumps({k: result.get(k) for k in ("status", "reason", "source", "frame_id")},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
