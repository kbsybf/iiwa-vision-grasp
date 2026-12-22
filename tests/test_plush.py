import unittest
import numpy as np
from grasp.pose import pose_from_xyz_abc, tcp_from_tip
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

    def test_measured_orientation_mode_uses_real_abc_and_place_tcp(self):
        bg, z = demo()
        tool = np.eye(4)
        tool[:3, 3] = [0.5765, -2.9987, -200.4494]
        abc = np.array([-2.278, 0.471, -3.105])
        config = dict(DEMO_CONFIG, T_world_camera=np.eye(4), T_grasp_tcp=tool,
                      tool_abc_rad=abc, grasp_depth_mm=10.0,
                      place_mm=[100.0, 100.0, 20.0])
        r = replay(bg, z, config)
        self.assertEqual(r["grasp"]["status"], "ok")
        np.testing.assert_allclose(r["grasp"]["tool_abc_rad"], abc)
        plan_abc = r["plan"]["steps"][0]["abc_rad"]
        expected_rot = pose_from_xyz_abc([0, 0, 0], abc)[:3, :3]
        got_rot = pose_from_xyz_abc([0, 0, 0], plan_abc)[:3, :3]
        np.testing.assert_allclose(got_rot, expected_rot, atol=1e-8)
        tip = np.array(config["place_mm"]) + np.array([0.0, 0.0, r["surface_height_mm"]])
        expected_tcp = tcp_from_tip(tip, abc, tool)[:3, 3]
        transfer = next(s for s in r["plan"]["steps"] if s["name"] == "transfer")
        np.testing.assert_allclose(transfer["target_mm"], expected_tcp, atol=1e-8)
        self.assertGreater(np.linalg.norm(np.asarray(transfer["target_mm"])
                                          - np.asarray(config["place_mm"])), 50.0)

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


class RoiTests(unittest.TestCase):
    """侧视相机只在局部有工作台面：ROI 裁切后光线、坐标、检测必须一致。"""

    def test_roi_shifts_uv_back_to_full_image(self):
        bg, z = demo()
        no_roi = replay(bg, z, DEMO_CONFIG)
        with_roi = replay(bg, z, dict(DEMO_CONFIG, roi_xywh=[0, 0, bg.shape[1], bg.shape[0]]))
        self.assertEqual(with_roi["status"], "candidate")
        self.assertEqual(with_roi["uv_px"], no_roi["uv_px"])
        np.testing.assert_allclose(with_roi["camera_mm"], no_roi["camera_mm"])

    def test_roi_with_offset_finds_shifted_target(self):
        bg, z = demo()
        # 把目标平移到 (20, 10)，ROI 也跟着平移，结果应与全图检测一致（坐标加回偏移）。
        bg2 = np.full((85, 101), 700.0)
        z2 = bg2.copy()
        body = ((np.indices(z2.shape)[1] - 60) / 13) ** 2 + ((np.indices(z2.shape)[0] - 42) / 16) ** 2 <= 1
        z2[body] = 650
        full = replay(bg2, z2, dict(DEMO_CONFIG, intrinsics=[150, 150, 40, 32]))
        cropped = replay(bg2, z2, dict(DEMO_CONFIG, intrinsics=[150, 150, 40, 32],
                                       roi_xywh=[20, 10, 81, 65]))
        self.assertEqual(cropped["status"], "candidate")
        self.assertEqual(cropped["uv_px"], full["uv_px"])
        np.testing.assert_allclose(cropped["camera_mm"], full["camera_mm"])

    def test_roi_excludes_irrelevant_background(self):
        # 全图因背景太乱拟合不出桌面，但 ROI 里的局部桌面可以。
        bg = np.full((100, 120), 700.0)
        bg[:60, :] = np.linspace(3000, 7000, 120)  # 上半部是机械臂/墙，深度乱
        z = bg.copy()
        z[75:85, 75:95] = 650.0  # 目标够大，满足 min_area_px
        result = replay(bg, z, DEMO_CONFIG)
        self.assertEqual(result["reason"], "table_fit")
        roi = replay(bg, z, dict(DEMO_CONFIG, roi_xywh=[60, 65, 50, 30]))
        self.assertEqual(roi["status"], "candidate")

    def test_invalid_roi_is_rejected(self):
        bg, z = demo()
        for bad in ([0, 0, 4, 50], [-1, 0, 50, 50], [0, 0, 1000, 1000], [0, 0, 50, -10]):
            with self.assertRaises(ValueError):
                replay(bg, z, dict(DEMO_CONFIG, roi_xywh=bad))


if __name__ == "__main__":
    unittest.main()
