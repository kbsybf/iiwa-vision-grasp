import unittest

import numpy as np

from grasp.pose import euler_zyx, pose_from_xyz_abc, tcp_target, tool_rotation, translate, validate_rigid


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


if __name__ == "__main__":
    unittest.main()
