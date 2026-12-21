import unittest
import math
import numpy as np
from perception.plush import rays
from perception.surface import closing_axis
from pipeline import DEMO_CONFIG, demo, replay


def scene(width, height, fx=500.0, cx=50, cy=50, depth=500.0):
    shape = (100, 100)
    ray = rays(shape, (fx, fx, float(cx), float(cy)))
    mask = np.zeros(shape, bool)
    mask[cy - height // 2:cy + (height + 1) // 2, cx - width // 2:cx + (width + 1) // 2] = True
    return mask, np.where(mask, depth, 0.0), ray


class ClosingAxisTests(unittest.TestCase):
    def test_long_along_x_closes_along_y(self):
        mask, z, ray = scene(50, 20)
        r = closing_axis(mask, z, ray)
        self.assertTrue(r["orientation_reliable"])
        self.assertAlmostEqual(r["closing_axis_yaw_camera_rad"], math.pi / 2, places=6)
        self.assertGreater(r["closing_axis_width_mm"], 15)
        self.assertLess(r["closing_axis_width_mm"], 21)

    def test_long_along_y_closes_along_x(self):
        mask, z, ray = scene(20, 50)
        r = closing_axis(mask, z, ray)
        self.assertTrue(r["orientation_reliable"])
        self.assertAlmostEqual(r["closing_axis_yaw_camera_rad"], 0.0, places=6)
        self.assertGreater(r["closing_axis_width_mm"], 15)
        self.assertLess(r["closing_axis_width_mm"], 21)

    def test_yaw_is_period_pi(self):
        mask, z, ray = scene(20, 50)
        r = closing_axis(mask, z, ray)
        self.assertAlmostEqual(r["closing_axis_yaw_period_rad"], math.pi)

    def test_square_orientation_not_reliable(self):
        mask, z, ray = scene(30, 30)
        self.assertFalse(closing_axis(mask, z, ray)["orientation_reliable"])

    def test_too_few_valid_points_returns_none(self):
        mask, z, ray = scene(4, 4)
        self.assertIsNone(closing_axis(mask, z, ray))
        mask, z, ray = scene(20, 50)
        z[~mask] = 0
        z[mask] = 0
        self.assertIsNone(closing_axis(mask, z, ray))

    def test_shape_mismatch_rejected(self):
        mask, z, ray = scene(20, 50)
        with self.assertRaises(ValueError):
            closing_axis(mask, z[:-1], ray)

    def test_candidate_reports_orientation_without_changing_status(self):
        bg, z = demo()
        r = replay(bg, z, DEMO_CONFIG)
        self.assertEqual(r["status"], "candidate")
        for key in ("closing_axis_yaw_camera_rad", "closing_axis_width_mm", "orientation_reliable"):
            self.assertIn(key, r)


if __name__ == "__main__":
    unittest.main()
