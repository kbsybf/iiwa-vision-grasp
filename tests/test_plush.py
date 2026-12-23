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


class SideViewTopBandTests(unittest.TestCase):
    """侧视相机下立面+顶面混合掩膜会把抓取点拉向朝相机的前立面；验证顶面高度带选点。"""

    @staticmethod
    def _render_side_view_cube(cube_center=(0.0, 0.0), half_xy=25.0, height_mm=50.0):
        # 相机位于 World (0, 1000, 700)，看向桌面原点 (0, 0, 0)，离竖直约 55°
        cam_pos = np.array([0.0, 1000.0, 700.0])
        z_axis = (np.array([0.0, 0.0, 0.0]) - cam_pos)
        z_axis = z_axis / np.linalg.norm(z_axis)
        x_axis = np.array([1.0, 0.0, 0.0])
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)
        twc = np.eye(4)
        twc[:3, :3] = np.column_stack([x_axis, y_axis, z_axis])
        twc[:3, 3] = cam_pos

        intr = [1100.0, 1100.0, 100.0, 100.0]
        v, u = np.indices((200, 200))
        ray_c = np.stack(((u - intr[2]) / intr[0], (v - intr[3]) / intr[1], np.ones((200, 200))), axis=-1)
        dirs = ray_c @ twc[:3, :3].T
        t_table = -cam_pos[2] / dirs[:, :, 2]
        bg = t_table.copy()

        cx, cy = cube_center
        bmin = np.array([cx - half_xy, cy - half_xy, 0.0])
        bmax = np.array([cx + half_xy, cy + half_xy, height_mm])
        safe_d = np.where(np.abs(dirs) < 1e-9, 1e-9, dirs)
        t0, t1 = (bmin - cam_pos) / safe_d, (bmax - cam_pos) / safe_d
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin < t_table)
        cur = np.where(hit, tmin, bg)
        return bg, cur, intr, twc

    def test_side_view_cube_locks_onto_top_face_instead_of_front_wall(self):
        bg, cur, intr, twc = self._render_side_view_cube()
        true_top = np.array([0.0, 0.0, 50.0])
        base_thr = {"plane_tol_mm": 2, "min_height_mm": 10, "min_delta_mm": 8,
                    "max_std_mm": 4, "min_clearance_px": 3, "min_area_px": 200}
        cfg_old = {"source": "synthetic", "frame_id": "sv-old", "intrinsics": intr,
                   "depth_scale_mm": 1.0, "T_world_camera": twc,
                   "thresholds": dict(base_thr, top_band_mm=None)}
        cfg_new = {"source": "synthetic", "frame_id": "sv-new", "intrinsics": intr,
                   "depth_scale_mm": 1.0, "T_world_camera": twc,
                   "thresholds": base_thr}

        r_old = replay(bg, cur, cfg_old)
        r_new = replay(bg, cur, cfg_new)
        self.assertEqual(r_old["status"], "candidate")
        self.assertEqual(r_new["status"], "candidate")
        self.assertEqual(r_old["surface_band"], "full")
        self.assertEqual(r_new["surface_band"], "top")

        err_old = float(np.linalg.norm(np.asarray(r_old["world_surface_mm"]) - true_top))
        err_new = float(np.linalg.norm(np.asarray(r_new["world_surface_mm"]) - true_top))
        # 旧逻辑受朝相机立面拖累偏 >15 mm；顶面带选点把误差压到 <6 mm 且块高准确
        self.assertGreater(err_old, 15.0)
        self.assertLess(err_new, 6.0)
        self.assertAlmostEqual(r_new["surface_height_mm"], 50.0, delta=1.0)

    def test_narrow_peaked_object_falls_back_to_full_mask(self):
        v, u = np.indices((65, 81))
        bg = np.full((65, 81), 700.0)
        z = bg.copy()
        # 宽体目标（高 30 mm）顶部带一条仅 3 px 宽、20 px 长的细脊（高 50 mm，占 >5% 面积使
        # p95=50 mm，但宽仅 3 px 放不下完整 5×5 支撑窗），应回退到整块连通域而不是误拒抓。
        body = ((u - 40) / 14) ** 2 + ((v - 32) / 14) ** 2 <= 1
        z[body] = 670.0
        z[31:34, 30:50] = 650.0
        thr = dict(DEMO_CONFIG["thresholds"], top_band_mm=6.0)
        r = replay(bg, z, dict(DEMO_CONFIG, thresholds=thr))
        self.assertEqual(r["status"], "candidate")
        self.assertEqual(r["surface_band"], "full_fallback")

    def test_max_aspect_rejects_thin_strip_false_positive(self):
        bg = np.full((80, 120), 700.0)
        z = bg.copy()
        z[35:45, 20:100] = 650.0  # 80×10 细长条，aspect 远大于 4
        r_no_limit = replay(bg, z, DEMO_CONFIG)
        self.assertEqual(r_no_limit["status"], "candidate")
        thr = dict(DEMO_CONFIG["thresholds"], max_aspect=4.0)
        r_limited = replay(bg, z, dict(DEMO_CONFIG, thresholds=thr))
        self.assertEqual(r_limited["status"], "reject")
        self.assertEqual(r_limited["reason"], "aspect_out_of_range")

    def test_invalid_top_band_or_max_aspect_raises(self):
        bg, z = demo()
        for bad in (0.0, -5.0, float("nan")):
            with self.assertRaises(ValueError):
                replay(bg, z, dict(DEMO_CONFIG, thresholds=dict(DEMO_CONFIG["thresholds"], top_band_mm=bad)))
        for bad in (0.5, 0.0, float("nan")):
            with self.assertRaises(ValueError):
                replay(bg, z, dict(DEMO_CONFIG, thresholds=dict(DEMO_CONFIG["thresholds"], max_aspect=bad)))

    def test_pipeline_vertical_depth_mode_avoids_tilted_xy_shift(self):
        bg, z = demo()
        tool = np.eye(4)
        tool[:3, 3] = [0.5765, -2.9987, -200.4494]
        abc = [-2.278, 0.471, -3.105]
        base = dict(DEMO_CONFIG, T_world_camera=np.eye(4), T_grasp_tcp=tool,
                    tool_abc_rad=abc, grasp_depth_mm=20.0)
        r_vert = replay(bg, z, dict(base, grasp_depth_mode="vertical"))
        self.assertEqual(r_vert["grasp"]["status"], "ok")
        np.testing.assert_allclose(r_vert["grasp"]["tip_mm"][:2], r_vert["world_surface_mm"][:2], atol=1e-8)
        self.assertAlmostEqual(r_vert["grasp"]["tip_mm"][2], r_vert["world_surface_mm"][2] - 20.0, places=6)
        with self.assertRaises(ValueError):
            replay(bg, z, dict(base, grasp_depth_mode="sideways"))

    def test_background_hole_under_object_does_not_carve_or_shift_target(self):
        # 复现 12-23 现场：金属桌面反光/螺孔在空桌背景 bg 中留下一条 0 值空洞，
        # 当前帧 z 在该区域有完整物体深度时，应用已拟合桌面平面深度补齐参照，
        # 不得把物体中心挖空导致选点偏到边缘。
        bg, z = demo()
        ref = replay(bg, z, DEMO_CONFIG)
        bg_with_hole = bg.copy()
        bg_with_hole[25:40, 30:50] = 0.0  # 直接挖空目标中心下方一大块背景
        got = replay(bg_with_hole, z, DEMO_CONFIG)
        self.assertEqual(got["status"], "candidate")
        self.assertEqual(got["mask_px"], ref["mask_px"])
        np.testing.assert_allclose(got["camera_mm"], ref["camera_mm"], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
