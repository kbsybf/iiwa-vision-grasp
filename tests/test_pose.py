import unittest

import numpy as np

from grasp.pose import (approach_from_abc, euler_zyx, nearest_vertical_abc,
                        pose_from_xyz_abc, tcp_from_surface, tcp_target,
                        tilt_from_vertical_deg, tip_from_tcp, tool_rotation,
                        translate, validate_rigid)


def grasp_frame(distance_mm=50.0):
    """Flange is distance_mm above the fingertips, so the tool offset is -Z in the grasp frame."""
    return translate([0.0, 0.0, -distance_mm])


class PoseTests(unittest.TestCase):
    def test_tool_axis_points_down(self):
        self.assertTrue(np.allclose(tool_rotation(0)[:, 2], [0, 0, -1]))
        self.assertTrue(np.allclose(tool_rotation(35)[:, 2], [0, 0, -1]))
        # A 180 deg roll about the tool X axis, so yaw lands in A and C stays at pi.
        np.testing.assert_allclose(euler_zyx(tool_rotation(0)), [0, 0, np.pi], atol=1e-9)
        np.testing.assert_allclose(euler_zyx(tool_rotation(35))[0], np.radians(35), atol=1e-9)

    def test_tcp_sits_above_surface_when_tool_is_on_flange(self):
        pose = tcp_target([100, 200, 300], 0.0, grasp_frame(50))
        np.testing.assert_allclose(pose["xyz_mm"], [100, 200, 350], atol=1e-9)
        np.testing.assert_allclose(pose["xyz_m"], [0.1, 0.2, 0.35], atol=1e-12)

    def test_grasp_depth_goes_into_the_toy(self):
        pose = tcp_target([100, 200, 300], 0.0, np.eye(4), grasp_depth_mm=12)
        np.testing.assert_allclose(pose["xyz_mm"], [100, 200, 288], atol=1e-9)

    def test_yaw_turns_fingers_about_world_z(self):
        pose = tcp_target([0, 0, 600], 90.0, np.eye(4))
        t = pose["T_world_tcp"]
        x_axis = np.asarray(t)[:3, 0]
        np.testing.assert_allclose(x_axis, [0, 1, 0], atol=1e-9)
        self.assertAlmostEqual(pose["abc_rad"][0], np.pi / 2, places=9)

    def test_unmeasured_tcp_is_rejected(self):
        with self.assertRaises(ValueError):
            tcp_target([0, 0, 500], 0.0, None)
        with self.assertRaises(ValueError):
            tcp_target([0, 0, 500], 0.0, np.diag([-1, 1, 1, 1]))

    def test_zero_offset_is_flagged(self):
        self.assertIn("warning", tcp_target([0, 0, 500], 0.0, np.eye(4)))

    def test_euler_round_trip(self):
        for angles in ([0, np.pi, 0], (0.3, -0.7, 1.1), (-2.5, 0.4, 3.0), (1.0, np.pi / 2, 0.2)):
            matrix = pose_from_xyz_abc([1, 2, 3], angles)
            rebuilt = pose_from_xyz_abc([1, 2, 3], euler_zyx(matrix[:3, :3]))
            np.testing.assert_allclose(rebuilt, matrix, atol=1e-9)

    def test_validate_rejects_non_rigid(self):
        with self.assertRaises(ValueError):
            validate_rigid(np.eye(4) * 2, "T")
        with self.assertRaises(ValueError):
            validate_rigid(np.zeros((4, 4)), "T")
        with self.assertRaises(ValueError):
            validate_rigid(None, "T")

    def test_measured_top_down_matches_tcp_target(self):
        tool = grasp_frame(50)
        abc = euler_zyx(tool_rotation(35))
        got = tcp_from_surface([100, 200, 300], abc, tool, 12.0)
        ref = tcp_target([100, 200, 300], 35.0, tool, 12.0)
        np.testing.assert_allclose(got["T_world_tcp"], ref["T_world_tcp"], atol=1e-9)
        np.testing.assert_allclose(got["abc_rad"], ref["abc_rad"], atol=1e-9)

    def test_measured_depth_follows_tool_axis(self):
        tool = grasp_frame(50)
        abc = np.array([-2.278, 0.471, -3.105])
        surface = np.array([-237.2, 374.9, 32.9])
        got = tcp_from_surface(surface, abc, tool, 10.0)
        tip = surface + approach_from_abc(abc) * 10.0
        np.testing.assert_allclose(got["tip_mm"], tip, atol=1e-9)
        np.testing.assert_allclose(tip_from_tcp(got["T_world_tcp"], tool), tip, atol=1e-9)
        np.testing.assert_allclose(got["tool_abc_rad"], abc, atol=1e-12)
        measured = pose_from_xyz_abc([0, 0, 0], abc)
        rebuilt = pose_from_xyz_abc([0, 0, 0], got["abc_rad"])
        np.testing.assert_allclose(rebuilt[:3, :3], measured[:3, :3], atol=1e-9)

    def test_measured_pose_rejects_bad_inputs(self):
        tool = grasp_frame(50)
        with self.assertRaises(ValueError):
            tcp_from_surface([0, 0], [0, 0, np.pi], tool)
        with self.assertRaises(ValueError):
            tcp_from_surface([0, 0, 0], [0, np.nan, np.pi], tool)
        with self.assertRaises(ValueError):
            tcp_from_surface([0, 0, 0], [0, 0, np.pi], None)
        with self.assertRaises(ValueError):
            tcp_from_surface([0, 0, 0], [0, 0, np.pi], tool, float("nan"))
        with self.assertRaises(ValueError):
            approach_from_abc([0, 0])

    def test_tilt_and_nearest_vertical_orientation(self):
        abc_27 = [-2.278, 0.471, -3.105]
        tilt = tilt_from_vertical_deg(abc_27)
        self.assertAlmostEqual(tilt, 27.06, delta=0.1)
        self.assertAlmostEqual(tilt_from_vertical_deg([0.5, 0.0, np.pi]), 0.0, places=6)

        nearest = nearest_vertical_abc(abc_27)
        self.assertAlmostEqual(nearest["rotation_deg"], tilt, delta=0.05)
        self.assertAlmostEqual(tilt_from_vertical_deg(nearest["abc_rad"]), 0.0, places=6)
        np.testing.assert_allclose(approach_from_abc(nearest["abc_rad"]), [0.0, 0.0, -1.0], atol=1e-9)

    def test_vertical_depth_removes_tilted_lateral_drift(self):
        tool = grasp_frame(200.0)
        abc_27 = [-2.278, 0.471, -3.105]
        surface = [100.0, 200.0, 50.0]
        along = tcp_from_surface(surface, abc_27, tool, grasp_depth_mm=20.0, vertical_depth=False)
        vert = tcp_from_surface(surface, abc_27, tool, grasp_depth_mm=20.0, vertical_depth=True)
        # 沿 27° 工具轴下压 20 mm 会横偏 ~9.1 mm；vertical_depth=True 保持 XY 零横偏
        self.assertGreater(np.hypot(along["tip_mm"][0] - 100.0, along["tip_mm"][1] - 200.0), 8.0)
        np.testing.assert_allclose(vert["tip_mm"], [100.0, 200.0, 30.0], atol=1e-9)
        self.assertAlmostEqual(vert["tilt_deg"], 27.06, delta=0.1)
        self.assertTrue(any("倾斜" in w for w in along.get("warnings", [])))
        self.assertTrue(any("倾斜" in w for w in vert.get("warnings", [])))

        # 竖直顶抓时两种模式完全等价且无倾斜告警
        abc_v = [0.4, 0.0, np.pi]
        a_v = tcp_from_surface(surface, abc_v, tool, grasp_depth_mm=20.0, vertical_depth=False)
        v_v = tcp_from_surface(surface, abc_v, tool, grasp_depth_mm=20.0, vertical_depth=True)
        np.testing.assert_allclose(a_v["xyz_mm"], v_v["xyz_mm"], atol=1e-9)
        self.assertNotIn("warnings", v_v)


if __name__ == "__main__":
    unittest.main()
