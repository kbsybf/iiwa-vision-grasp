import unittest

import numpy as np

from grasp.pose import tool_rotation, translate
from grasp.sequence import plan

GRASP = np.eye(4)
GRASP[:3, :3] = tool_rotation(0)
GRASP[:3, 3] = [300, 100, 650]


class SequenceTests(unittest.TestCase):
    def test_partial_plan_stops_after_lift(self):
        result = plan(GRASP)
        self.assertEqual([step["name"] for step in result["steps"]],
                         ["pre_grasp", "descend", "close", "lift"])
        self.assertFalse(result["complete"])
        self.assertFalse(any(step["motion"] == "gripper" and step["name"] == "open"
                             for step in result["steps"]))

    def test_clearance_and_speed(self):
        result = plan(GRASP, params={"pre_grasp_mm": 120})
        pre, descend, close, lift = result["steps"]
        self.assertAlmostEqual(pre["target_mm"][2] - descend["target_mm"][2], 120)
        self.assertAlmostEqual(lift["target_mm"][2] - descend["target_mm"][2], 60)
        self.assertLess(descend["speed_mm_s"], pre["speed_mm_s"])
        self.assertEqual(close["gripper_percent"], 0)

    def test_full_plan_with_place(self):
        result = plan(GRASP, place_mm=[400, -200, 700])
        names = [step["name"] for step in result["steps"]]
        self.assertEqual(names[-2:], ["transfer", "open"])
        transfer = result["steps"][-2]
        np.testing.assert_allclose(transfer["target_mm"], [400, -200, 700])
        # Orientation is kept from the grasp pose; only the translation changes.
        np.testing.assert_allclose(transfer["abc_rad"], result["steps"][1]["abc_rad"])
        self.assertTrue(result["complete"])

    def test_cycle_estimate_is_reported(self):
        result = plan(GRASP, place_mm=[400, -200, 700])
        self.assertGreater(result["estimated_s"], 0)
        self.assertEqual(result["cycle_target_s"], 30)
        self.assertIsInstance(result["within_cycle_target"], bool)

    def test_clearance_outside_band_warns(self):
        self.assertTrue(plan(GRASP, params={"pre_grasp_mm": 200})["warnings"])
        self.assertFalse(plan(GRASP, params={"pre_grasp_mm": 100})["warnings"])

    def test_ptp_transfer_warns(self):
        result = plan(GRASP, place_mm=[0, 0, 700], params={"transfer_motion": "ptp"})
        self.assertEqual(result["steps"][-2]["motion"], "ptp")
        self.assertTrue(any("PTP" in warning for warning in result["warnings"]))

    def test_bad_params_rejected(self):
        for params in ({"descend_mm_s": 0}, {"close_percent": 120},
                       {"transfer_motion": "spline"}, {"lift_mm": -1}):
            with self.assertRaises(ValueError):
                plan(GRASP, params=params)
        with self.assertRaises(ValueError):
            plan(np.diag([-1.0, 1, 1, 1]))

    def test_pre_grasp_uses_tool_axis(self):
        yawed = GRASP @ translate([0, 0, 0])
        yawed[:3, :3] = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])  # tool Z along World -X
        result = plan(yawed, params={"pre_grasp_mm": 100})
        pre = np.asarray(result["steps"][0]["target_mm"])
        np.testing.assert_allclose(pre - [300, 100, 650], [100, 0, 0], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
