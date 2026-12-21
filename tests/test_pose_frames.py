"""相机系对齐回归：手眼(Texture系)外参 + 出厂 Texture->Depth 外参。

现场误差 60-80mm 的根因是把 Depth 系点云直接套进 Texture 系手眼矩阵。
这些测试锁定修正链路的方向与数值，防止回退到相机系混用。
"""
import json
import unittest
from pathlib import Path

import numpy as np

from grasp.pose import world_camera_matrix

ROOT = Path(r"d:\iiwa-vision-grasp")


def pose(R, t):
    m = np.eye(4)
    m[:3, :3] = np.asarray(R, dtype=float)
    m[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return m


class WorldCameraMatrixTests(unittest.TestCase):
    def test_no_baseline_keeps_handeye_matrix(self):
        t_wt = pose(np.eye(3), [100.0, 200.0, 300.0])
        np.testing.assert_allclose(world_camera_matrix(t_wt), t_wt)

    def test_depth_point_maps_through_texture_via_inverse_baseline(self):
        # Texture->Depth: 绕 Y 约 2.8deg + 平移 24mm，构造已知真值
        ang = np.deg2rad(2.8)
        R_td = np.array([[np.cos(ang), 0.0, np.sin(ang)],
                         [0.0, 1.0, 0.0],
                         [-np.sin(ang), 0.0, np.cos(ang)]])
        t_td = pose(R_td, [24.0, 0.0, 0.0])
        # 手眼: Texture -> World (纯平移，便于核对)
        t_wt = pose(np.eye(3), [1000.0, 2000.0, 3000.0])

        p_texture = np.array([10.0, 20.0, 1246.0, 1.0])
        p_depth = t_td @ p_texture                      # 点云实际在 Depth 系
        expected = (t_wt @ p_texture)[:3]               # 正确世界点

        eff = world_camera_matrix(t_wt, t_td)
        got = (eff @ p_depth)[:3]
        np.testing.assert_allclose(got, expected, atol=1e-6)

        # 若误把 Depth 点直接套 Texture 外参，误差应达几十毫米
        wrong = (t_wt @ p_depth)[:3]
        self.assertGreater(np.linalg.norm(wrong - expected), 50.0)

    def test_real_factory_extrinsic_shift_is_large(self):
        # 出厂基线：确认修正带来约 85mm 位移（防止字段被误删后静默回退）
        cfg = json.loads((ROOT / "examples" / "demo_config.json").read_text(encoding="utf-8"))
        t_wt = np.asarray(cfg["T_world_camera"], float)
        t_td = np.asarray(cfg["T_texture_depth"], float)
        p_depth = np.array([-155.5675749294061, -391.4361204681443, 1246.0, 1.0])
        eff = world_camera_matrix(t_wt, t_td)
        corrected = (eff @ p_depth)[:3]
        wrong = (t_wt @ p_depth)[:3]
        self.assertGreater(np.linalg.norm(corrected - wrong), 60.0)

    def test_bad_extrinsic_rejected(self):
        bad = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]
        with self.assertRaises(ValueError):
            world_camera_matrix(np.eye(4), bad)


if __name__ == "__main__":
    unittest.main()
