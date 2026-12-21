"""姿态补偿几何回归：tcp_from_tip / tip_from_tcp（现场倾斜工具的姿态补偿）。

12-16 真机在 tilt≈27° 下靠 try_grasp_once.py 的内联公式完成首次抓取；
2026-12-17 把公式收进 grasp.pose 并补测试，防止再次出现 6ada0d3 那种杆长叠加两遍
（TCP 悬高约 200mm）的错误，也防止脚本与仓库公式各写一份后走样。
"""
import json
import unittest
from pathlib import Path

import numpy as np

from grasp.pose import (euler_zyx, pose_from_xyz_abc, tcp_from_tip, tcp_target,
                        tip_from_tcp, tool_rotation)


def tilted_orientation(z_axis, spin_rad=0.0):
    """Orthonormal rotation whose Z column is z_axis; spin turns about Z."""
    z = np.asarray(z_axis, dtype=float)
    z = z / np.linalg.norm(z)
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(helper, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(spin_rad), np.sin(spin_rad)
    r = np.column_stack([c * x + s * y, -s * x + c * y, z])
    matrix = np.eye(4)
    matrix[:3, :3] = r
    return matrix, euler_zyx(r)


class TcpFromTipTests(unittest.TestCase):
    def test_top_down_equals_tcp_target(self):
        t_grasp_tcp = np.eye(4)
        t_grasp_tcp[:3, 3] = [0.58, -3.0, -200.45]
        for yaw_deg in (-90.0, 0.0, 35.0, 120.0):
            ref = tcp_target([100.0, 200.0, 300.0], yaw_deg, t_grasp_tcp)
            got = tcp_from_tip([100.0, 200.0, 300.0], [np.radians(yaw_deg), 0.0, np.pi],
                               t_grasp_tcp)
            np.testing.assert_allclose(got, ref["T_world_tcp"], atol=1e-9)

    def test_grasp_depth_matches_tcp_target(self):
        t_grasp_tcp = np.eye(4)
        t_grasp_tcp[:3, 3] = [0.0, 0.0, -200.0]
        surface = np.array([-294.9, 454.4, 49.8])
        r_down = tool_rotation(20.0)
        tip = surface + r_down[:, 2] * 12.0
        got = tcp_from_tip(tip, euler_zyx(r_down), t_grasp_tcp)
        ref = tcp_target(surface, 20.0, t_grasp_tcp, 12.0)
        np.testing.assert_allclose(got, ref["T_world_tcp"], atol=1e-9)

    def test_tilted_tip_round_trip(self):
        t_grasp_tcp = np.eye(4)
        t_grasp_tcp[:3, 3] = [0.5765, -2.9987, -200.4494]
        r, abc = tilted_orientation([0.323, 0.321, -0.89], spin_rad=0.4)
        tip = np.array([-291.7, 457.6, 40.9])
        t_world_tcp = tcp_from_tip(tip, abc, t_grasp_tcp)
        np.testing.assert_allclose(t_world_tcp[:3, :3], r[:3, :3], atol=1e-9)
        np.testing.assert_allclose(tip_from_tcp(t_world_tcp, t_grasp_tcp), tip, atol=1e-9)
        # 杆长只计一次：TCP 与尖端距离恒等于 T_grasp_tcp 平移范数
        dist = np.linalg.norm(t_world_tcp[:3, 3] - tip)
        self.assertAlmostEqual(dist, np.linalg.norm(t_grasp_tcp[:3, 3]), places=6)

    def test_no_double_rod_length(self):
        # 6ada0d3 的回归：TCP 目标必须与尖端相距约 200mm，而不是 400mm / 0mm
        t_grasp_tcp = np.eye(4)
        t_grasp_tcp[:3, 3] = [0.0, 0.0, -200.4494]
        r, abc = tilted_orientation([0.323, 0.321, -0.89])
        tip = np.array([-291.7, 457.6, 40.9])
        t_world_tcp = tcp_from_tip(tip, abc, t_grasp_tcp)
        z_unit = np.array([0.323, 0.321, -0.89])
        z_unit = z_unit / np.linalg.norm(z_unit)
        self.assertAlmostEqual(t_world_tcp[2, 3],
                               tip[2] + (-z_unit[2]) * 200.4494, places=6)

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            tcp_from_tip([0.0, 0.0], [0.0, 0.0, np.pi], np.eye(4))
        with self.assertRaises(ValueError):
            tcp_from_tip([0.0, 0.0, 0.0], [0.0, np.nan, np.pi], np.eye(4))
        with self.assertRaises(ValueError):
            tcp_from_tip([0.0, 0.0, 0.0], [0.0, 0.0, np.pi], None)
        with self.assertRaises(ValueError):
            tip_from_tcp(np.eye(4) * 2, np.eye(4))


class FieldLogReplayTests(unittest.TestCase):
    """12-16 try_grasp_once.log 数值回放（合成/现场回放级，不是新实测）。"""

    def test_grasp_point_from_logged_tool_z(self):
        cfg = json.loads((Path(r"d:\iiwa-vision-grasp") / "examples" / "demo_config.json")
                         .read_text(encoding="utf-8"))
        t_grasp_tcp = np.asarray(cfg["T_grasp_tcp"], dtype=float)
        depth = 10.0
        surface = np.array([-294.9, 454.4, 49.8])
        z_log = np.array([0.323, 0.321, -0.89])
        z_log = z_log / np.linalg.norm(z_log)
        r, abc = tilted_orientation(z_log, spin_rad=0.0)
        tip = surface + r[:3, 2] * depth
        np.testing.assert_allclose(tip, [-291.67, 457.61, 40.9], atol=0.15)
        t_world_tcp = tcp_from_tip(tip, abc, t_grasp_tcp)
        # 杆长（约 200.45mm）沿 -Z 向上抬起 TCP，与日志 TCP Z≈219.2 同向
        self.assertAlmostEqual(np.linalg.norm(t_world_tcp[:3, 3] - tip), 200.47, delta=0.05)
        np.testing.assert_allclose(tip_from_tcp(t_world_tcp, t_grasp_tcp), tip, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
