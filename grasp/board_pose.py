"""Chessboard pose in the fixed camera frame — the T_camera_target half of hand-eye collection.

Why this exists: `grasp.handeye` already solves AX=XB, but it needs one rigid pose per
robot pose. On site the robot pose (T_world_tcp) comes from `read_iiwa.py`; the board pose
has to be measured from a camera frame. This module does exactly that with the factory
depth intrinsics and refuses anything it cannot vouch for:

- image resolution must equal the resolution declared next to the intrinsics;
- fewer than cols*rows corners (or any failure to detect) is an error, not a fallback;
- solved board centre behind the camera is rejected;
- reprojection RMS above the gate is rejected instead of silently returning a pose.

Board frame convention: origin at inner corner (0, 0), X along the columns, Y along the
rows, Z = X x Y (pointing away from the camera). OpenCV returns the corners in reverse
order relative to that layout (a fixed 180 deg turn about the board centre); that is
harmless because the frame is rigidly attached to the board and T_gripper_target absorbs
any fixed convention. What matters is that the ordering stays the same across the whole
session: keep the board facing the camera the same way up (do not turn it upside down),
otherwise one pose gets ordered from the opposite corner and looks like an outlier.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from grasp.pose import validate_rigid

CAMERA_FILE = Path(__file__).resolve().parent.parent / "examples" / "camera_fm851_e2.json"
DEFAULT_MAX_REPROJ_PX = 2.0


def load_camera(path=CAMERA_FILE):
    """Read the frozen factory camera description (model, resolution, intrinsics)."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    resolution = data.get("resolution")
    intrinsics = data.get("intrinsics")
    if not isinstance(resolution, list) or len(resolution) != 2:
        raise ValueError("camera file needs resolution [width, height]")
    width, height = (int(v) for v in resolution)
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid camera resolution: {resolution}")
    intrinsics = [float(v) for v in intrinsics] if isinstance(intrinsics, list) else []
    if len(intrinsics) != 4 or not all(np.isfinite(intrinsics)):
        raise ValueError("camera file needs intrinsics [fx, fy, cx, cy]")
    if intrinsics[0] <= 0 or intrinsics[1] <= 0:
        raise ValueError(f"invalid intrinsics focal lengths: {intrinsics[:2]}")
    distortion = data.get("distortion", [0.0, 0.0, 0.0, 0.0, 0.0])
    distortion = [float(v) for v in distortion]
    if not distortion or not all(np.isfinite(distortion)):
        raise ValueError("camera distortion must be finite numbers")
    return {"model": data.get("model"), "serial": data.get("serial"),
            "resolution": [width, height], "intrinsics": intrinsics,
            "distortion": distortion, "depth_scale_mm": data.get("depth_scale_mm")}


def intrinsics_matrix(intrinsics):
    if not isinstance(intrinsics, (list, tuple, np.ndarray)) or len(intrinsics) != 4:
        raise ValueError("intrinsics must be [fx, fy, cx, cy]")
    values = [float(v) for v in intrinsics]
    if not all(np.isfinite(values)) or values[0] <= 0 or values[1] <= 0:
        raise ValueError(f"invalid intrinsics: {intrinsics}")
    fx, fy, cx, cy = values
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)


def object_points(cols, rows, square_mm):
    """Inner-corner coordinates in the board frame, row-major (i fast along X)."""
    for name, value in (("cols", cols), ("rows", rows)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 2:
            raise ValueError(f"{name} must be an integer >= 2")
    if not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("square_mm must be positive")
    return np.array([[i * square_mm, j * square_mm, 0.0]
                     for j in range(rows) for i in range(cols)], dtype=np.float64)


def detect_corners(image, cols, rows):
    """Return (corners (N,1,2) float32, detector name) or raise ValueError."""
    if image is None:
        raise ValueError("image is missing or unreadable")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
    detector = "SB"
    if not ok:
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows))
        detector = "classic"
        if ok:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    if not ok or corners is None:
        raise ValueError(f"棋盘格 {cols}×{rows} 内角点未检测到（图里没有完整棋盘或被遮挡）")
    corners = corners.astype(np.float32)
    if corners.shape[0] != cols * rows:
        raise ValueError(f"内角点数 {corners.shape[0]} != {cols}×{rows}")
    return corners, detector


def solve_pose(corners, intrinsics, cols, rows, square_mm, distortion=None):
    """Solve T_camera_target from detected corners; returns (4x4 matrix, stats dict)."""
    if distortion is None:
        dist = np.zeros(5, dtype=float)
    else:
        dist = np.asarray(distortion, dtype=float).reshape(-1)
        if dist.size not in (4, 5, 8, 12, 14) or not np.isfinite(dist).all():
            raise ValueError("distortion must be 4/5/8/12/14 finite numbers")
    matrix = intrinsics_matrix(intrinsics)
    obj = object_points(cols, rows, square_mm)
    image_points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if image_points.shape[0] != obj.shape[0]:
        raise ValueError("corner count does not match board layout")
    ok, rvec, tvec = cv2.solvePnP(obj, image_points, matrix, dist,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("solvePnP 失败：棋盘格位姿无解")
    rvec, tvec = cv2.solvePnPRefineLM(obj, image_points, matrix, dist, rvec, tvec)
    rotation, _ = cv2.Rodrigues(rvec)
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = np.asarray(tvec, dtype=float).reshape(3)
    if pose[2, 3] <= 0:
        raise ValueError(f"解出的棋盘格在相机后方（t_z={pose[2, 3]:.2f} mm），检查角点顺序/内参")
    validate_rigid(pose, "T_camera_target")
    projected = cv2.projectPoints(obj, rvec, tvec, matrix, dist)[0].reshape(-1, 2)
    errors = np.linalg.norm(projected - image_points, axis=1)
    stats = {"reprojection_rms_px": round(float(np.sqrt(np.mean(errors ** 2))), 4),
             "reprojection_max_px": round(float(errors.max()), 4)}
    return pose, stats


def pose_from_image(image, intrinsics, cols, rows, square_mm, distortion=None,
                    resolution=None, max_reproj_px=DEFAULT_MAX_REPROJ_PX):
    """Full pipeline: resolution check -> corner detection -> PnP -> report dict."""
    if resolution is not None:
        height, width = image.shape[:2]
        if [width, height] != [int(resolution[0]), int(resolution[1])]:
            raise ValueError(
                f"图像尺寸 {width}×{height} 与内参分辨率 {resolution[0]}×{resolution[1]} 不一致；"
                "切分辨率必须换对应内参，不能沿用同一套")
    corners, detector = detect_corners(image, cols, rows)
    pose, stats = solve_pose(corners, intrinsics, cols, rows, square_mm, distortion)
    if stats["reprojection_rms_px"] > max_reproj_px:
        raise ValueError(
            f"重投影 RMS {stats['reprojection_rms_px']} px > {max_reproj_px} px，"
            "位姿不可信（查内参/畸变/棋盘是否弯折）")
    return {"ok": True, "corners_detected": int(cols * rows), "detector": detector,
            "T_camera_target": pose.tolist(),
            "reprojection_rms_px": stats["reprojection_rms_px"],
            "reprojection_max_px": stats["reprojection_max_px"],
            "board": {"cols": cols, "rows": rows, "square_mm": float(square_mm)},
            "intrinsics": [float(v) for v in intrinsics]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="1280×960 彩色/灰度图（png/jpg）")
    parser.add_argument("--cols", type=int, required=True, help="棋盘内角点列数（横向格数-1）")
    parser.add_argument("--rows", type=int, required=True, help="棋盘内角点行数（纵向格数-1）")
    parser.add_argument("--square-mm", type=float, required=True, help="方格边长 mm（实测，不是标称）")
    parser.add_argument("--camera", type=Path, default=CAMERA_FILE, help="冻结内参文件")
    parser.add_argument("--intrinsics", help="覆盖为 fx,fy,cx,cy（仍以 --camera 的 resolution 校验尺寸）")
    parser.add_argument("--distortion", help="覆盖畸变系数 k1,k2,p1,p2,k3")
    parser.add_argument("--out", type=Path, help="把结果写成 JSON")
    args = parser.parse_args(argv)

    camera = load_camera(args.camera)
    intrinsics = ([float(v) for v in args.intrinsics.split(",")]
                  if args.intrinsics else camera["intrinsics"])
    distortion = ([float(v) for v in args.distortion.split(",")]
                  if args.distortion else camera["distortion"])
    image = cv2.imread(str(args.image), cv2.IMREAD_UNCHANGED)
    if image is None:
        parser.exit(2, f"Input error: 图像读不出来：{args.image}\n")
    try:
        result = pose_from_image(image, intrinsics, args.cols, args.rows, args.square_mm,
                                 distortion=distortion, resolution=camera["resolution"])
    except ValueError as error:
        parser.exit(2, f"Input error: {error}\n")
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
