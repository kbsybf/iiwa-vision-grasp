import unittest
from grasp.vision import foreground_center
from grasp.calibration import DEMO, evaluate


class ReplayTests(unittest.TestCase):
    def test_zero_depth_and_threshold_boundary(self):
        self.assertEqual(foreground_center([[500, 500]], [[0, 485]], 15),
                         {"foreground_pixels": 0, "center_uv_px": None})

    def test_centroid_is_column_then_row(self):
        result = foreground_center([[500, 500, 500]], [[500, 470, 470]], 15)
        self.assertEqual(result["center_uv_px"], [1.5, 0])

    def test_calibration_fixture(self):
        self.assertEqual(evaluate(DEMO)["max_mm"], 5)
