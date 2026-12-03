import unittest
import numpy as np
from pipeline import DEMO_CONFIG, demo, replay


class PlushReplayTests(unittest.TestCase):
    def test_candidate_world_and_units(self):
        t = np.eye(4)
        t[:3, 3] = [10, -5, 20]
        r = replay(*demo(), dict(DEMO_CONFIG, T_world_camera=t))
        self.assertEqual(r["status"], "candidate")
        self.assertEqual(r["camera_mm"][2], 650)
        np.testing.assert_allclose(np.subtract(r["world_surface_mm"], r["camera_mm"]), [10,-5,20])

    def test_empty_and_missing(self):
        bg, _ = demo()
        self.assertEqual(replay(bg, bg, DEMO_CONFIG)["reason"], "empty")
        self.assertEqual(replay(bg*0, bg, DEMO_CONFIG)["reason"], "table_fit")

    def test_multiple_and_hole(self):
        bg, z = demo()
        z[4:14, 4:14] = 650
        self.assertEqual(replay(bg, z, DEMO_CONFIG)["reason"], "multiple_targets")
        bg, z = demo()
        z[30:35, 38:43] = 0
        r = replay(bg, z, DEMO_CONFIG)
        u, v = r["uv_px"]
        self.assertTrue(np.all(z[v-2:v+3, u-2:u+3] > 0))

    def test_reject_reflection(self):
        with self.assertRaises(ValueError):
            replay(*demo(), dict(DEMO_CONFIG, T_world_camera=np.diag([-1,1,1,1])))

    def test_reports_holes_and_height(self):
        bg, z = demo()
        r = replay(bg, z, DEMO_CONFIG)
        self.assertAlmostEqual(r["surface_height_mm"], 50.0, places=6)
        self.assertEqual(r["roi_invalid_depth_ratio"], 0.0)
        bg, z = demo()
        z[30:35, 38:43] = 0
        self.assertGreater(replay(bg, z, DEMO_CONFIG)["roi_invalid_depth_ratio"], 0)

    def test_grasp_needs_extrinsics_and_tcp(self):
        bg, z = demo()
        self.assertEqual(replay(bg, z, DEMO_CONFIG)["grasp"]["reason"], "no_extrinsics")
        t = np.eye(4)
        t[:3, 3] = [0, 0, 0]
        r = replay(bg, z, dict(DEMO_CONFIG, T_world_camera=t))
        self.assertEqual(r["grasp"]["reason"], "tcp_uncalibrated")

    def test_reject_blocks_grasp(self):
        bg, _ = demo()
        r = replay(bg, bg, DEMO_CONFIG)
        self.assertEqual(r["grasp"]["status"], "blocked")
        self.assertEqual(r["grasp"]["reason"], "no_candidate")
        self.assertEqual(r["grasp"]["detail"], "empty")
        self.assertNotIn("plan", r)

    def test_full_chain_with_measured_tool(self):
        bg, z = demo()
        tool = np.eye(4)
        tool[:3, 3] = [0, 0, -50]
        config = dict(DEMO_CONFIG, T_world_camera=np.eye(4), T_grasp_tcp=tool,
                      place_mm=[100, 100, 800])
        r = replay(bg, z, config)
        self.assertEqual(r["grasp"]["status"], "ok")
        self.assertAlmostEqual(r["grasp"]["xyz_mm"][2], 700.0)
        self.assertEqual([s["name"] for s in r["plan"]["steps"]],
                         ["pre_grasp", "descend", "close", "lift", "transfer", "open"])

    def test_gripper_steps_have_no_target(self):
        bg, z = demo()
        config = dict(DEMO_CONFIG, T_world_camera=np.eye(4), T_grasp_tcp=np.eye(4))
        r = replay(bg, z, config)
        for step in r["plan"]["steps"]:
            if step["motion"] == "gripper":
                self.assertNotIn("target_mm", step)
            else:
                self.assertIn("abc_rad", step)


if __name__ == "__main__":
    unittest.main()
