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


class DepthScaleTests(unittest.TestCase):
    """深度单位必须是显式输入：系数错 k 倍，坐标就整体放大 k 倍，而检测照样通过。"""

    def test_scale_is_applied_exactly_once(self):
        # 同一场景，一份以毫米给、一份以 0.1 mm 码值给，配对应系数后结果必须一致。
        bg, z = demo()
        mm = replay(bg, z, DEMO_CONFIG)
        coded = replay(bg / 0.1, z / 0.1, dict(DEMO_CONFIG, depth_scale_mm=0.1))
        self.assertEqual(coded["status"], "candidate")
        self.assertEqual(coded["uv_px"], mm["uv_px"])
        np.testing.assert_allclose(coded["camera_mm"], mm["camera_mm"], atol=1e-6)
        self.assertAlmostEqual(coded["surface_height_mm"], mm["surface_height_mm"], places=6)
        self.assertEqual(coded["mask_px"], mm["mask_px"])

    def test_missing_scale_blocks_before_any_geometry(self):
        # 传进去的是 None 帧：闸门若真在 candidate() 之前，就不会抛 TypeError。
        config = {k: v for k, v in DEMO_CONFIG.items() if k != "depth_scale_mm"}
        r = replay(None, None, config)
        self.assertEqual(r["status"], "reject")
        self.assertEqual(r["reason"], "no_depth_scale")
        self.assertEqual(r["grasp"]["status"], "blocked")
        self.assertEqual(r["grasp"]["reason"], "no_depth_scale")
        self.assertNotIn("camera_mm", r)

    def test_non_positive_or_nan_scale_is_a_config_error(self):
        bg, z = demo()
        for bad in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                replay(bg, z, dict(DEMO_CONFIG, depth_scale_mm=bad))

    def test_wrong_scale_is_silent_hence_the_gate(self):
        # 这条不是期望行为，是记录失效方式：系数错 10 倍，检测仍然 candidate，
        # 只有坐标值暴露问题。所以不能靠"能不能检测到"来判断单位对不对。
        bg, z = demo()
        r = replay(bg, z, dict(DEMO_CONFIG, depth_scale_mm=10.0))
        self.assertEqual(r["status"], "candidate")
        self.assertAlmostEqual(r["camera_mm"][2], 6500.0, places=6)


if __name__ == "__main__":
    unittest.main()
