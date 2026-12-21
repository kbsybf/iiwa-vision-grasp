"""四点法工具 TCP 解算的判据测试。

解算本身是线性最小二乘；真正会出错的地方是：姿态共轴时仍给出一个"看起来收敛"的 p、
残差与粗差没人看、以及 T_grasp_tcp 的符号（p 是"接触点在 Tcp1 系"，配置要的是
"Tcp1 在抓取系"→ 平移取 -p）。每条都有对应测试。
"""
import io
import json
import math
import unittest
from contextlib import redirect_stdout

import numpy as np

from grasp import tcp_four_point as tcp
from grasp.pose import pose_from_xyz_abc, tool_rotation

# 2026-12-15 smartPAD 实拍读数（工具 Gripper / TCP Tcp1 / 参考基线坐标系 全局）
REAL_POINTS = [
    ((-477.40, 322.78, 563.36), (-114.93, 12.45, 152.05)),
    ((-539.07, 357.95, 583.37), (-112.80, 10.39, 173.86)),
    ((-411.34, 284.19, 475.06), (12.29, 51.73, -133.16)),
    ((-507.94, 238.56, 508.76), (-2.54, 21.45, -128.08)),
]
SYNTHETIC_ABC = [(-110.0, 10.0, 150.0), (10.0, 50.0, -130.0),
                 (0.0, 20.0, -125.0), (90.0, -30.0, 30.0)]


def synthetic_probe(p_true, q_true, xyz_abc=SYNTHETIC_ABC):
    """给定真实偏移 p 与固定点 q，反算出四点法应有的示教器读数。"""
    p_true = np.asarray(p_true, dtype=float)
    q_true = np.asarray(q_true, dtype=float)
    poses = []
    for abc in xyz_abc:
        rotation = pose_from_xyz_abc([0, 0, 0], [math.radians(v) for v in abc])[:3, :3]
        position = q_true - rotation @ p_true
        poses.append((position.tolist(), list(abc)))
    return poses


class SolveTests(unittest.TestCase):
    def test_exact_poses_recover_offset_and_fixed_point(self):
        p_true = [3.0, -2.0, 85.0]
        q_true = [-300.0, 200.0, 400.0]
        result = tcp.solve(synthetic_probe(p_true, q_true))
        np.testing.assert_allclose(result["p_mm"], p_true, atol=1e-6)
        np.testing.assert_allclose(result["fixed_point_mm"], q_true, atol=1e-6)
        self.assertLess(result["max_residual_mm"], 1e-6)
        self.assertEqual(result["rank"], 6)
        np.testing.assert_allclose(np.asarray(result["T_grasp_tcp"])[:3, 3],
                                   [-p_true[0], -p_true[1], -p_true[2]], atol=1e-6)
        self.assertEqual(result["verdict"], "ok")

    def test_three_points_refused(self):
        with self.assertRaisesRegex(ValueError, "至少 4"):
            tcp.solve(REAL_POINTS[:3])

    def test_rotations_about_single_axis_are_unobservable(self):
        p_true = np.array([5.0, 0.0, 90.0])
        q_true = np.array([-300.0, 200.0, 400.0])
        # 只绕 Z 转（B=C=0）：p 沿 Z 的分量与 q 的 Z 无法区分，必须拒绝而不是猜一个
        poses = []
        for a in (-120.0, -40.0, 40.0, 120.0):
            rotation = pose_from_xyz_abc([0, 0, 0], [math.radians(a), 0.0, 0.0])[:3, :3]
            poses.append(((q_true - rotation @ p_true).tolist(), [a, 0.0, 0.0]))
        with self.assertRaisesRegex(ValueError, "不可观"):
            tcp.solve(poses)

    def test_real_pendant_readings_2026_12_15(self):
        result = tcp.solve(REAL_POINTS)
        self.assertEqual(result["rank"], 6)
        self.assertEqual(result["verdict"], "ok")
        np.testing.assert_allclose(result["p_mm"], [-0.5765, 2.9987, 200.4494], atol=0.01)
        np.testing.assert_allclose(result["residuals_mm"], [2.125, 3.028, 2.686, 3.408],
                                   atol=0.01)
        self.assertAlmostEqual(result["rms_mm"], 2.851, places=2)
        self.assertAlmostEqual(result["orientation_spread_deg"]["min"], 21.59, places=1)
        self.assertEqual([item["solvable"] for item in result["leave_one_out"]],
                         [True, True, True, True])
        self.assertLess(result["leave_one_out_max_delta_mm"], 10.0)
        np.testing.assert_allclose(np.asarray(result["T_grasp_tcp"])[:3, 3],
                                   [0.5765, -2.9987, -200.4494], atol=0.01)

    def test_grasp_tcp_puts_tip_back_on_fixed_point(self):
        """符号验证：按 Tcp1=法兰、T_grasp_tcp 平移=-p 下发，接触点必须回到固定点。"""
        result = tcp.solve(REAL_POINTS)
        p = np.asarray(result["p_mm"])
        q = np.asarray(result["fixed_point_mm"])
        t_grasp_tcp = np.asarray(result["T_grasp_tcp"])
        for yaw in (0.0, 30.0, -110.0):
            rotation = tool_rotation(yaw)
            t_world_grasp = np.eye(4)
            t_world_grasp[:3, :3] = rotation
            t_world_grasp[:3, 3] = q
            t_world_tcp = t_world_grasp @ t_grasp_tcp
            tip = t_world_tcp[:3, :3] @ p + t_world_tcp[:3, 3]
            np.testing.assert_allclose(tip, q, atol=1e-9)

    def test_one_bad_point_is_flagged_for_review(self):
        bad = [list(point) for point in REAL_POINTS]
        xyz, abc = bad[0]
        bad[0] = ((xyz[0] + 20.0, xyz[1], xyz[2]), abc)
        result = tcp.solve([(point[0], point[1]) for point in bad])
        self.assertEqual(result["verdict"], "check")


class ParseTests(unittest.TestCase):
    def test_parse_labeled_and_bare(self):
        label, xyz, abc = tcp.parse_point("P1 | -477.40, 322.78, 563.36 | -114.93, 12.45, 152.05")
        self.assertEqual(label, "P1")
        self.assertEqual(xyz, [-477.40, 322.78, 563.36])
        self.assertEqual(abc, [-114.93, 12.45, 152.05])
        label, xyz, abc = tcp.parse_point("1,2,3|4,5,6")
        self.assertEqual(label, "point")
        self.assertEqual(xyz, [1.0, 2.0, 3.0])
        self.assertEqual(abc, [4.0, 5.0, 6.0])

    def test_parse_rejects_bad_shapes_and_non_numbers(self):
        for text in ("1,2,3", "a,b,c|1,2,3", "1,2|3,4,5", "1,2,3|4,5,nan"):
            with self.assertRaises(ValueError):
                tcp.parse_point(text)

    def test_cli_prints_json(self):
        args = []
        for index, (xyz, abc) in enumerate(REAL_POINTS, start=1):
            args += ["--point", f"P{index}|{xyz[0]},{xyz[1]},{xyz[2]}|{abc[0]},{abc[1]},{abc[2]}"]
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            tcp.main(args)
        data = json.loads(buffer.getvalue())
        self.assertEqual(data["labels"], ["P1", "P2", "P3", "P4"])
        self.assertEqual(data["verdict"], "ok")
        self.assertEqual(len(data["T_grasp_tcp"]), 4)


if __name__ == "__main__":
    unittest.main()
