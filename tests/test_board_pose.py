"""棋盘格位姿测量（T_camera_target）的测试。

覆盖：合成渲染棋盘→检测→PnP 还原真值；完美角点精确还原；分辨率不一致拒绝；
空白图拒绝；棋盘规格/内参非法拒绝；冻结相机文件内容与坏文件拒绝。
"""
import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from grasp import board_pose as bp
from grasp.pose import pose_from_xyz_abc

COLS, ROWS, SQUARE_MM = 9, 6, 20.0
INTRINSICS = [1101.37, 1101.37, 640.51, 485.0]
RESOLUTION = [1280, 960]


def render_board(pose, cols=COLS, rows=ROWS, square_mm=SQUARE_MM,
                 cell=40, margin=3, size=(1280, 960)):
    """把一块带白边的棋盘格按给定位姿投影渲染到 1280×960 灰度图。"""
    width, height = (cols + 1) * cell, (rows + 1) * cell
    texture = np.full((height + 2 * margin * cell, width + 2 * margin * cell), 255, np.uint8)
    for j in range(rows + 1):
        for i in range(cols + 1):
            if (i + j) % 2 == 0:
                x0, y0 = margin * cell + i * cell, margin * cell + j * cell
                texture[y0:y0 + cell, x0:x0 + cell] = 0
    matrix = bp.intrinsics_matrix(INTRINSICS)

    def project(point):
        q = matrix @ (pose[:3, :3] @ np.asarray(point, float) + pose[:3, 3])
        return q[:2] / q[2]

    # 图案含 cols+1 个方格，外加每侧 margin 个方格；内角点 (0,0) 距图案左/上边 1 格。
    # 纹理整幅在棋盘坐标下是 [-(margin+1)*sq, (cols+margin)*sq] × [-(margin+1)*sq, (rows+margin)*sq]。
    x0 = -(margin + 1) * square_mm
    y0 = -(margin + 1) * square_mm
    x1 = (cols + margin) * square_mm
    y1 = (rows + margin) * square_mm
    board_corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    dst = np.array([project([x, y, 0.0]) for x, y in board_corners], np.float32)
    texture_h, texture_w = texture.shape[:2]
    src = np.array([[0, 0], [texture_w, 0], [texture_w, texture_h], [0, texture_h]], np.float32)
    homography = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(texture, homography, size, borderValue=180)


class BoardPoseTests(unittest.TestCase):
    def test_recovers_known_pose_from_rendered_board(self):
        # 板面正对相机、图内不倒置：角点顺序与对象点一致（倒置 180° 会被检测器从另一角起排）
        truth = pose_from_xyz_abc([40.0, -30.0, 760.0],
                                  [math.radians(8.0), math.radians(12.0), math.radians(-10.0)])
        image = render_board(truth)
        result = bp.pose_from_image(image, INTRINSICS, COLS, ROWS, SQUARE_MM,
                                    resolution=RESOLUTION)
        self.assertTrue(result["ok"])
        self.assertEqual(result["corners_detected"], COLS * ROWS)
        solved = np.asarray(result["T_camera_target"])
        # OpenCV 检测器返回的角点序相对 object_points 整体倒序 180°（固定约定）：
        # 解出的板坐标系与真值差一个常量变换，手眼由 T_gripper_target 吸收，只要全会话一致。
        convention = np.eye(4)
        convention[:3, :3] = np.diag([-1.0, -1.0, 1.0])
        convention[:3, 3] = [(COLS - 1) * SQUARE_MM, (ROWS - 1) * SQUARE_MM, 0.0]
        expected = truth @ convention
        self.assertLess(float(np.linalg.norm(solved[:3, 3] - expected[:3, 3])), 1.0)
        relative = solved[:3, :3].T @ expected[:3, :3]
        angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(relative) - 1) / 2))))
        self.assertLess(angle, 0.5)
        self.assertLess(result["reprojection_rms_px"], 1.0)
        self.assertEqual(result["board"], {"cols": COLS, "rows": ROWS, "square_mm": SQUARE_MM})

    def test_perfect_corners_recover_pose_exactly(self):
        truth = pose_from_xyz_abc([12.0, 34.0, 700.0],
                                  [math.radians(170.0), math.radians(-8.0), math.radians(25.0)])
        obj = bp.object_points(COLS, ROWS, SQUARE_MM)
        rvec, _ = cv2.Rodrigues(truth[:3, :3])
        tvec = truth[:3, 3].reshape(3, 1)
        corners = cv2.projectPoints(obj, rvec, tvec, bp.intrinsics_matrix(INTRINSICS),
                                    np.zeros(5))[0].astype(np.float32)
        pose, stats = bp.solve_pose(corners, INTRINSICS, COLS, ROWS, SQUARE_MM)
        np.testing.assert_allclose(pose, truth, atol=1e-3)
        self.assertLess(stats["reprojection_rms_px"], 1e-3)

    def test_wrong_resolution_is_rejected(self):
        truth = pose_from_xyz_abc([0.0, 0.0, 760.0], [math.pi, 0.0, 0.0])
        image_640 = render_board(truth, size=(640, 480))
        with self.assertRaisesRegex(ValueError, "分辨率"):
            bp.pose_from_image(image_640, INTRINSICS, COLS, ROWS, SQUARE_MM,
                               resolution=RESOLUTION)

    def test_blank_image_is_rejected_not_guessed(self):
        blank = np.full((960, 1280), 200, np.uint8)
        with self.assertRaisesRegex(ValueError, "未检测到"):
            bp.pose_from_image(blank, INTRINSICS, COLS, ROWS, SQUARE_MM, resolution=RESOLUTION)

    def test_invalid_board_spec_and_intrinsics_are_rejected(self):
        for cols, rows, square in ((1, 6, 20.0), (9, 1, 20.0), (9, 6, 0.0), (9, 6, -5.0),
                                   (9, 6, float("nan"))):
            with self.assertRaises(ValueError):
                bp.object_points(cols, rows, square)
        for bad in ([0, 1101.0, 640.0, 485.0], [1101.0, -1.0, 640.0, 485.0],
                    [1101.0, 1101.0, 640.0], [1101.0, 1101.0, float("nan"), 485.0]):
            with self.assertRaises(ValueError):
                bp.intrinsics_matrix(bad)

    def test_frozen_camera_file_holds_factory_intrinsics(self):
        camera = bp.load_camera()
        self.assertEqual(camera["model"], "FM851-E2")
        self.assertEqual(camera["resolution"], RESOLUTION)
        self.assertEqual(camera["intrinsics"], INTRINSICS)
        self.assertEqual(camera["depth_scale_mm"], 1.0)
        self.assertEqual(len(camera["distortion"]), 5)

    def test_bad_camera_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "camera.json"
            bad.write_text(json.dumps({"resolution": [1280, 960]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                bp.load_camera(bad)
            bad.write_text(json.dumps({"resolution": [1280, 0],
                                       "intrinsics": INTRINSICS}), encoding="utf-8")
            with self.assertRaises(ValueError):
                bp.load_camera(bad)


if __name__ == "__main__":
    unittest.main()
