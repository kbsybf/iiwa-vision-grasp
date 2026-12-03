import unittest

from grasp.calibration import DEMO, evaluate


class CalibrationTests(unittest.TestCase):
    def test_demo_points(self):
        report = evaluate(DEMO)
        self.assertEqual(report["max_mm"], 5)
        self.assertAlmostEqual(report["mean_mm"], 2.5)

    def test_verdict_against_limits(self):
        report = evaluate(DEMO)
        self.assertTrue(report["verdict"]["pass"])
        self.assertEqual(report["limits"], {"mean_mm": 20.0, "max_mm": 25.0})
        bad = {"source": "synthetic", "T_world_camera": DEMO["T_world_camera"],
               "points": [{"id": "A", "camera_mm": [0, 0, 300],
                           "reference_world_mm": [40, 0, 350]}]}
        self.assertFalse(evaluate(bad)["verdict"]["pass"])

    def test_reprojection_is_reported_when_present(self):
        self.assertNotIn("reprojection_px", evaluate(DEMO))
        report = evaluate(dict(DEMO, reprojection_residual_px=[0.4, 0.8, 1.2]))
        self.assertEqual(report["reprojection_px"], {"mean": 0.8, "max": 1.2, "samples": 3})
        with self.assertRaises(ValueError):
            evaluate(dict(DEMO, reprojection_residual_px=[]))

    def test_bad_input_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(dict(DEMO, source="guess"))
        with self.assertRaises(ValueError):
            evaluate(dict(DEMO, T_world_camera=[[1, 0, 0, 0], [0, 1, 0, 0],
                                                [0, 0, 2, 0], [0, 0, 0, 1]]))
        with self.assertRaises(ValueError):
            evaluate(dict(DEMO, points=DEMO["points"] + [DEMO["points"][0]]))


if __name__ == "__main__":
    unittest.main()
