"""GraspGen 候选接入离线测试：合成候选验证坐标基准、过滤与闸门；不连模型与机器人。"""
import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from grasp.graspgen import (DEMO_CONFIG, demo_data, main, parse_result,
                            to_targets, to_vertical_executable)
from grasp.pose import euler_zyx, translate, validate_rigid, world_camera_matrix
from perception.plush import extract_target_cloud
from pipeline import DEMO_CONFIG as PIPELINE_DEMO_CONFIG, demo as pipeline_demo


class ParseResultTests(unittest.TestCase):
    def test_demo_export_parses_and_converts_metres_to_mm(self):
        parsed = parse_result(demo_data())
        self.assertEqual(parsed["grasps_mm"].shape, (4, 4, 4))
        np.testing.assert_allclose(parsed["confidences"], [0.81, 0.92, 0.88, 0.20])
        self.assertEqual(parsed["gripper"]["name"], "robotiq_2f_140")
        self.assertAlmostEqual(parsed["gripper"]["depth_mm"], 195.0)
        self.assertAlmostEqual(parsed["gripper"]["max_opening_mm"], 136.0)
        np.testing.assert_allclose(parsed["grasps_mm"][0][:3, 3], [50.0, 20.0, 600.0])

    def test_rejects_other_source_wrong_unit_and_wrong_frame(self):
        for key, value, message in (("source", "graspnet", "source"),
                                    ("unit", "mm", "unit"),
                                    ("frame", "camera_optical", "frame")):
            data = demo_data()
            data[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                parse_result(data)

    def test_rejects_length_mismatch_and_out_of_range_confidence(self):
        data = demo_data()
        data["confidences"].pop()
        with self.assertRaisesRegex(ValueError, "equal length"):
            parse_result(data)
        data = demo_data()
        data["confidences"][0] = 1.2
        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            parse_result(data)

    def test_rejects_non_rigid_grasp(self):
        data = demo_data()
        data["grasps"][0][0][0] += 0.1
        with self.assertRaisesRegex(ValueError, r"grasps\[0\]"):
            parse_result(data)

    def test_requires_positive_gripper_depth(self):
        data = demo_data()
        data["gripper"]["depth_m"] = 0.0
        with self.assertRaisesRegex(ValueError, "depth_m"):
            parse_result(data)


class ToTargetsTests(unittest.TestCase):
    def test_top_down_candidate_maps_closing_axis_to_tool_y(self):
        result = to_targets(demo_data(), DEMO_CONFIG)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["accepted"], 2)
        self.assertEqual(result["rejected"], {"confidence": 1, "tilt": 1, "max_candidates": 0})
        self.assertEqual(result["warnings"], [])
        # 按置信度降序：index 1 (0.92) 在 index 0 (0.81) 前面。
        self.assertEqual([c["grasp_index"] for c in result["candidates"]], [1, 0])

        candidate = next(c for c in result["candidates"] if c["grasp_index"] == 0)
        grasp = np.asarray(candidate["T_world_grasp"])
        tcp = np.asarray(candidate["T_world_tcp"])
        np.testing.assert_allclose(grasp[:3, 3], [50.0, -20.0, 105.0], atol=1e-9)
        np.testing.assert_allclose(grasp[:3, 2], [0.0, 0.0, -1.0], atol=1e-12)
        # GraspGen 的 +X（闭合方向）落在本仓库抓取系的 Y 轴上，yaw_offset=0 时指向 World X。
        np.testing.assert_allclose(grasp[:3, 1], [1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(tcp[:3, 3], [47.0013, -19.4235, 305.4494], atol=1e-6)
        self.assertAlmostEqual(candidate["tilt_deg"], 0.0, places=9)
        np.testing.assert_allclose(candidate["xyz_m"], tcp[:3, 3] / 1000.0)
        np.testing.assert_allclose(candidate["abc_rad"], euler_zyx(tcp[:3, :3]), atol=1e-12)
        validate_rigid(candidate["T_world_tcp"], "T_world_tcp")

    def test_rotated_grasp_stays_top_down_and_turns_fingers(self):
        result = to_targets(demo_data(), DEMO_CONFIG)
        candidate = next(c for c in result["candidates"] if c["grasp_index"] == 1)
        grasp = np.asarray(candidate["T_world_grasp"])
        np.testing.assert_allclose(grasp[:3, 2], [0.0, 0.0, -1.0], atol=1e-12)
        # 相机系里闭合轴绕接近轴转 90°，World 里两指张开方向从 +X 转到 -Y。
        np.testing.assert_allclose(grasp[:3, 1], [0.0, -1.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(candidate["tilt_deg"], 0.0, places=9)

    def test_tilted_and_low_confidence_candidates_removed(self):
        result = to_targets(demo_data(), DEMO_CONFIG)
        kept = {c["grasp_index"] for c in result["candidates"]}
        self.assertEqual(kept, {0, 1})
        tilted = to_targets(demo_data(), DEMO_CONFIG, {"min_confidence": 0.0})
        self.assertEqual(tilted["accepted"], 3)
        self.assertEqual(tilted["rejected"]["tilt"], 1)

    def test_yaw_offset_rotates_about_approach_only(self):
        base = to_targets(demo_data(), DEMO_CONFIG)["candidates"][0]
        rolled = to_targets(demo_data(), DEMO_CONFIG, {"yaw_offset_deg": 90.0})["candidates"][0]
        g0 = np.asarray(base["T_world_grasp"])
        g1 = np.asarray(rolled["T_world_grasp"])
        np.testing.assert_allclose(g1[:3, 3], g0[:3, 3], atol=1e-9)
        self.assertAlmostEqual(rolled["tilt_deg"], 0.0, places=9)
        rz90 = np.eye(4)
        rz90[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        np.testing.assert_allclose(g1[:3, :3], (g0 @ rz90)[:3, :3], atol=1e-12)

    def test_max_candidates_truncates_by_confidence(self):
        result = to_targets(demo_data(), DEMO_CONFIG, {"max_candidates": 1})
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(result["rejected"]["max_candidates"], 1)
        self.assertEqual(result["candidates"][0]["grasp_index"], 1)

    def test_missing_extrinsics_and_tcp_blocked(self):
        config = dict(DEMO_CONFIG)
        config.pop("T_world_camera")
        blocked = to_targets(demo_data(), config)
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(blocked["reason"], "no_extrinsics")
        self.assertEqual(blocked["candidates"], [])
        config = dict(DEMO_CONFIG)
        config.pop("T_grasp_tcp")
        blocked = to_targets(demo_data(), config)
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(blocked["reason"], "tcp_uncalibrated")

    def test_texture_depth_is_folded_like_world_camera_matrix(self):
        angle = 0.05
        t_texture_depth = translate([24.0, 0.0, -0.3])
        t_texture_depth[:3, :3] = [[math.cos(angle), -math.sin(angle), 0.0],
                                   [math.sin(angle), math.cos(angle), 0.0],
                                   [0.0, 0.0, 1.0]]
        t_world_texture = np.asarray(DEMO_CONFIG["T_world_camera"], dtype=float)
        with_depth = {"T_world_camera": t_world_texture.tolist(),
                      "T_texture_depth": t_texture_depth.tolist(),
                      "T_grasp_tcp": DEMO_CONFIG["T_grasp_tcp"]}
        depth_aligned = {"T_world_camera": (t_world_texture @ np.linalg.inv(t_texture_depth)).tolist(),
                         "T_grasp_tcp": DEMO_CONFIG["T_grasp_tcp"]}
        first = to_targets(demo_data(), with_depth)["candidates"]
        second = to_targets(demo_data(), depth_aligned)["candidates"]
        self.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            np.testing.assert_allclose(a["T_world_tcp"], b["T_world_tcp"], atol=1e-6)

    def test_prefolded_depth_matrix_with_baseline_double_folds(self):
        # 配置 T_world_camera 是 Texture 系手眼外参；把已折好的 Depth→World 再配
        # T_texture_depth 会把基线逆变换乘两次。锁定这个坑的后果，防止有人“好心”
        # 让 to_targets 自动识别/兼容预折叠矩阵而引入 20-85 mm 系统偏移。
        angle = 0.05
        t_texture_depth = translate([24.0, 0.0, -0.3])
        t_texture_depth[:3, :3] = [[math.cos(angle), -math.sin(angle), 0.0],
                                   [math.sin(angle), math.cos(angle), 0.0],
                                   [0.0, 0.0, 1.0]]
        t_world_texture = np.asarray(DEMO_CONFIG["T_world_camera"], dtype=float)
        t_world_depth = world_camera_matrix(t_world_texture, t_texture_depth)
        base = {"T_texture_depth": t_texture_depth.tolist(),
                "T_grasp_tcp": DEMO_CONFIG["T_grasp_tcp"]}
        correct = to_targets(demo_data(), dict(base, T_world_camera=t_world_texture.tolist()))
        double_folded = to_targets(demo_data(), dict(base, T_world_camera=t_world_depth.tolist()))
        shifts = [np.linalg.norm(np.asarray(a["xyz_mm"]) - np.asarray(b["xyz_mm"]))
                  for a, b in zip(correct["candidates"], double_folded["candidates"])]
        self.assertEqual(len(shifts), 2)
        self.assertGreater(min(shifts), 20.0)

    def test_depth_mismatch_warns_about_contact_offset(self):
        data = demo_data()
        data["gripper"]["depth_m"] = 0.105
        result = to_targets(data, DEMO_CONFIG)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["warnings"]), 1)
        self.assertIn("105.0", result["warnings"][0])
        self.assertIn("实测接触点距离", result["warnings"][0])

    def test_zero_translation_tcp_is_flagged(self):
        result = to_targets(demo_data(), {"T_world_camera": DEMO_CONFIG["T_world_camera"],
                                          "T_grasp_tcp": np.eye(4).tolist()})
        self.assertEqual(result["status"], "ok")
        self.assertIn("法兰中心", result["warnings"][0])

    def test_policy_rejects_unknown_keys_and_bad_values(self):
        for bad in ({"max_tilt": 10.0}, {"max_tilt_deg": -1.0}, {"min_confidence": 2.0},
                    {"max_candidates": 0}, {"max_candidates": True},
                    {"yaw_offset_deg": float("nan")}, {"depth_mismatch_warn_mm": -1.0}):
            with self.subTest(policy=bad), self.assertRaises(ValueError):
                to_targets(demo_data(), DEMO_CONFIG, bad)

    def test_input_data_not_mutated(self):
        data = demo_data()
        snapshot = copy.deepcopy(data)
        to_targets(data, DEMO_CONFIG)
        self.assertEqual(data, snapshot)


class CliTests(unittest.TestCase):
    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        code = 0
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(argv)
        except SystemExit as exit_error:
            code = exit_error.code
        return code, out.getvalue(), err.getvalue()

    def test_cli_demo_outputs_json_and_plan(self):
        code, out, _ = self.run_main(["--demo", "--with-plan"])
        self.assertEqual(code, 0)
        result = json.loads(out)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["accepted"], 2)
        names = [step["name"] for step in result["plan"]["steps"]]
        self.assertEqual(names, ["pre_grasp", "descend", "close", "lift"])
        self.assertFalse(result["plan"]["complete"])

    def test_cli_input_with_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            result_file = Path(tmp) / "graspgen_result.json"
            config_file = Path(tmp) / "config.json"
            result_file.write_text(json.dumps(demo_data()), encoding="utf-8")
            config_file.write_text(json.dumps(DEMO_CONFIG), encoding="utf-8")
            code, out, _ = self.run_main(["--input", str(result_file), "--config", str(config_file)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["accepted"], 2)

    def test_cli_input_requires_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            result_file = Path(tmp) / "graspgen_result.json"
            result_file.write_text(json.dumps(demo_data()), encoding="utf-8")
            code, _, err = self.run_main(["--input", str(result_file)])
        self.assertEqual(code, 2)
        self.assertIn("--config", err)

    def test_cli_rejects_millimetre_unit(self):
        data = demo_data()
        data["unit"] = "mm"
        with tempfile.TemporaryDirectory() as tmp:
            result_file = Path(tmp) / "graspgen_result.json"
            config_file = Path(tmp) / "config.json"
            result_file.write_text(json.dumps(data), encoding="utf-8")
            config_file.write_text(json.dumps(DEMO_CONFIG), encoding="utf-8")
            code, _, err = self.run_main(["--input", str(result_file), "--config", str(config_file)])
        self.assertEqual(code, 2)
        self.assertIn("unit must be 'm'", err)


class VerticalExecutableTests(unittest.TestCase):
    def _real_cell_config(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "examples" / "demo_config.json")
                         .read_text("utf-8-sig"))
        return cfg

    def _make_world_grasp_in_cam(self, cfg, tip_world_mm, closing_yaw_deg,
                                 tilt_deg=0.0, depth_m=0.195):
        t_wc = world_camera_matrix(cfg["T_world_camera"], cfg.get("T_texture_depth"))
        t_cw = np.linalg.inv(t_wc)
        c, s = math.cos(math.radians(closing_yaw_deg)), math.sin(math.radians(closing_yaw_deg))
        r_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        r_top = r_yaw @ np.diag([1.0, -1.0, -1.0])
        if tilt_deg:
            ct, st = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
            r_w = r_top @ np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]])
        else:
            r_w = r_top
        base_w = np.asarray(tip_world_mm, dtype=float) - r_w[:, 2] * (depth_m * 1000.0)
        t_w = np.eye(4)
        t_w[:3, :3] = r_w
        t_w[:3, 3] = base_w
        p_cam = t_cw @ t_w
        p_cam[:3, 3] /= 1000.0
        return p_cam.tolist()

    def test_vertical_executable_preserves_tip_and_aligns_a7(self):
        cfg = self._real_cell_config()
        tip = [-280.0, 410.0, 30.0]
        data = {
            "source": "graspgen",
            "frame": "camera_depth_optical",
            "unit": "m",
            "gripper": {"name": "robotiq_2f_140", "depth_m": 0.195, "max_opening_m": 0.136},
            "grasps": [
                self._make_world_grasp_in_cam(cfg, tip, closing_yaw_deg=35.0, tilt_deg=6.0),
                self._make_world_grasp_in_cam(cfg, [-280.0, 410.0, 2.0], closing_yaw_deg=10.0),
                self._make_world_grasp_in_cam(cfg, tip, closing_yaw_deg=10.0, tilt_deg=25.0),
            ],
            "confidences": [0.91, 0.99, 0.95],
        }
        res = to_vertical_executable(data, cfg, frame_id="gg-test-01", object_height_mm=50.0)
        self.assertEqual(res["status"], "candidate")
        self.assertEqual(res["frame_id"], "gg-test-01")
        self.assertEqual(res["graspgen"]["accepted"], 1)
        self.assertEqual(res["graspgen"]["rejected"]["table_z"], 1)
        self.assertEqual(res["graspgen"]["rejected"]["tilt"], 1)

        g = res["grasp"]
        self.assertEqual(g["status"], "ok")
        self.assertTrue(g["snapped_vertical"])
        self.assertAlmostEqual(g["raw_tilt_deg"], 6.0, delta=0.1)
        self.assertLessEqual(g["tilt_deg"], 0.1)
        np.testing.assert_allclose(g["tip_mm"], tip, atol=1e-4)
        self.assertAlmostEqual(g["auto_yaw"]["delta_yaw_deg"], 35.0, delta=0.1)
        self.assertAlmostEqual(g["auto_yaw"]["target_a7_deg"], 80.38 - 35.0, delta=0.1)
        self.assertEqual([s["name"] for s in res["plan"]["steps"]],
                         ["pre_grasp", "descend", "close", "lift", "transfer", "open"])
        self.assertIn("place_tcp_mm", g)
        # 35° 的 A7 对齐是执行前必做相位，节拍预算必须显式挂待实测缺口
        budget = res["plan"]["budget"]
        self.assertAlmostEqual(budget["a7_align_deg"], 35.0, delta=0.1)
        self.assertIn("align_a7", budget["gaps"])
        self.assertIsNone([p for p in budget["phases"] if p["name"] == "align_a7"][0]["s"])

        # 输出可直接通过 grasp_run.plan_a7_alignment 与 5° 起点闸门（转完 A7 后）
        import sys
        libiiwa_dir = str(Path(__file__).resolve().parents[1] / "Code" / "robot" / "libiiwa")
        if libiiwa_dir not in sys.path:
            sys.path.insert(0, libiiwa_dir)
        import grasp_run
        from libiiwa import Error
        state = {
            "joint_position": np.radians([125.38, 16.67, 0.0, -82.68, 0.0, 80.64, 80.38]),
            "cartesian_position": np.array([-0.298, 0.420, 0.571]),
            "cartesian_orientation": np.array(cfg["tool_abc_rad"]),
            "is_ready_to_move": True,
            "has_active_motion": False,
            "has_fired_condition": False,
            "last_error": Error.NO_ERROR,
        }
        align = grasp_run.plan_a7_alignment(state, res["plan"]["steps"][0]["abc_rad"])
        self.assertAlmostEqual(align["delta_yaw_deg"], 35.0, delta=0.2)
        self.assertAlmostEqual(align["target_a7_deg"], 45.38, delta=0.2)

    def test_vertical_executable_blocks_when_base_tool_tilted(self):
        cfg = self._real_cell_config()
        cfg["tool_abc_rad"] = [-2.278, 0.471, -3.105]
        res = to_vertical_executable(demo_data(), cfg)
        self.assertEqual(res["status"], "blocked")
        self.assertEqual(res["reason"], "tool_not_vertical")
        self.assertEqual(res["grasp"]["status"], "blocked")

    def test_tip_depth_offset_shifts_z_and_enforces_table_clearance(self):
        cfg = self._real_cell_config()
        data = {
            "source": "graspgen",
            "frame": "camera_depth_optical",
            "unit": "m",
            "gripper": {"name": "robotiq_2f_140", "depth_m": 0.195, "max_opening_m": 0.136},
            "grasps": [
                self._make_world_grasp_in_cam(cfg, [-280.0, 410.0, 51.0], closing_yaw_deg=125.0, tilt_deg=6.0),
                self._make_world_grasp_in_cam(cfg, [-280.0, 410.0, 20.0], closing_yaw_deg=125.0, tilt_deg=2.0),
            ],
            "confidences": [0.75, 0.95],
        }
        res = to_vertical_executable(
            data, cfg,
            policy={"tip_depth_offset_mm": 17.0, "min_tip_z_mm": 5.0},
            object_height_mm=51.0,
        )
        self.assertEqual(res["status"], "candidate")
        # 20.0 - 17.0 = 3.0 < 5.0 -> 第二个候选虽高分但偏置后会撞桌，必须被拦掉
        self.assertEqual(res["graspgen"]["accepted"], 1)
        self.assertEqual(res["graspgen"]["rejected"]["table_z"], 1)
        g = res["grasp"]
        self.assertAlmostEqual(g["raw_tip_mm"][2], 51.0, delta=1e-4)
        self.assertAlmostEqual(g["tip_mm"][2], 34.0, delta=1e-4)
        self.assertAlmostEqual(g["tip_depth_offset_mm"], 17.0, delta=1e-6)

    def test_plush_local_span_rejects_shallow_crest_and_raises_pregrasp(self):
        cfg = self._real_cell_config()
        # 合成一只高 140 mm 的玩偶：底座躯干宽 55 mm（Z=40..100），顶上有一条 12 mm 薄边（Z=100..140）。
        rng = np.random.default_rng(7)
        body = np.column_stack([
            rng.uniform(-380.0, -325.0, 800),   # X 宽 55 mm
            rng.uniform(565.0, 625.0, 800),     # Y 宽 60 mm
            rng.uniform(40.0, 100.0, 800),
        ])
        crest = np.column_stack([
            rng.uniform(-358.0, -346.0, 120),   # 仅 12 mm 薄脊
            rng.uniform(580.0, 610.0, 120),
            rng.uniform(100.0, 140.0, 120),
        ])
        pts_w = np.vstack([body, crest])
        data = {
            "source": "graspgen",
            "frame": "camera_depth_optical",
            "unit": "m",
            "gripper": {"name": "robotiq_2f_140", "depth_m": 0.195, "max_opening_m": 0.136},
            "grasps": [
                # 候选 0：高分但在顶边 Z=125（> p90），应被 shallow_tip 拦掉
                self._make_world_grasp_in_cam(cfg, [-352.0, 595.0, 125.0], closing_yaw_deg=0.0, tilt_deg=5.0),
                # 候选 1：躯干中段 Z=80，下压 20 mm -> Z=60，宽 55 mm 命中实心段
                self._make_world_grasp_in_cam(cfg, [-352.0, 595.0, 80.0], closing_yaw_deg=0.0, tilt_deg=20.0),
            ],
            "confidences": [0.95, 0.80],
        }
        res = to_vertical_executable(
            data, cfg,
            policy={
                "max_tilt_deg": 40.0,
                "tip_depth_offset_mm": 20.0,
                "min_local_span_mm": 30.0,
                "max_local_span_mm": 85.0,
                "max_local_half_mm": 45.0,
                "max_tip_z_quantile": 0.90,
                "min_pregrasp_clearance_mm": 20.0,
            },
            object_height_mm=128.0,
            cloud_world_mm=pts_w,
        )
        self.assertEqual(res["status"], "candidate")
        self.assertEqual(res["graspgen"]["rejected"]["shallow_tip"], 1)
        self.assertEqual(res["grasp"]["grasp_index"], 1)
        self.assertGreaterEqual(res["graspgen"]["candidates"][0]["local_span_mm"], 30.0)
        # 玩偶最高 ~140 mm，抓点 Z=60 mm，预抓需 >= 140 + 20 - 60 = 100 mm（高于默认 80 mm）
        self.assertGreaterEqual(res["plan"]["params"]["pre_grasp_mm"], 99.0)


class TargetCloudAndBridgeTests(unittest.TestCase):
    def test_extract_target_cloud_groups_fragmented_plush_mask(self):
        bg, cur = pipeline_demo()
        # 在目标中部人为挖出一条 4 px 深色毛缝空洞，将其拆成两块连通域
        cur_split = cur.copy()
        cur_split[30:34, :] = bg[30:34, :]
        rej = extract_target_cloud(
            bg, cur_split, PIPELINE_DEMO_CONFIG["intrinsics"],
            PIPELINE_DEMO_CONFIG["thresholds"], depth_scale_mm=1.0)
        self.assertEqual(rej["status"], "reject")
        self.assertEqual(rej["reason"], "multiple_targets")

        ok = extract_target_cloud(
            bg, cur_split, PIPELINE_DEMO_CONFIG["intrinsics"],
            PIPELINE_DEMO_CONFIG["thresholds"], depth_scale_mm=1.0, group_close_px=11)
        self.assertEqual(ok["status"], "ok")
        self.assertTrue(ok["grouped_fragments"])
        self.assertGreater(ok["num_points"], 100)
    def test_extract_target_cloud_returns_raw_metres_without_centering(self):
        bg, cur = pipeline_demo()
        cloud = extract_target_cloud(
            bg, cur, PIPELINE_DEMO_CONFIG["intrinsics"],
            PIPELINE_DEMO_CONFIG["thresholds"], depth_scale_mm=1.0, max_points=200)
        self.assertEqual(cloud["status"], "ok")
        pts = cloud["points_m"]
        self.assertEqual(pts.dtype, np.float32)
        self.assertEqual(pts.shape, (200, 3))
        self.assertGreater(cloud["num_points_raw"], 200)
        # Depth=650 mm -> Z ≈ 0.65 m，未做质心平移归零。
        self.assertAlmostEqual(float(pts[:, 2].mean()), 0.65, delta=0.01)

    def test_bridge_mock_mode_end_to_end(self):
        import sys
        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import graspgen_bridge

        cfg = json.loads((Path(__file__).resolve().parents[1] / "examples" / "demo_config.json")
                         .read_text("utf-8-sig"))
        bg, cur = pipeline_demo()
        rec = dict(PIPELINE_DEMO_CONFIG)
        rec.update({
            "T_world_camera": cfg["T_world_camera"],
            "T_texture_depth": cfg["T_texture_depth"],
            "T_grasp_tcp": cfg["T_grasp_tcp"],
            "tool_abc_rad": cfg["tool_abc_rad"],
            "place_mm": cfg["place_mm"],
            "plan": cfg["plan"],
            "frames_npz": "frames.npz",
            "frame_id": "bridge-mock-01",
        })
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            np.savez_compressed(tmp_path / "frames.npz", background_mm=bg, current_mm=cur)
            rec_path = tmp_path / "record.json"
            out_path = tmp_path / "target_gg.json"
            cloud_path = tmp_path / "points_m.npy"
            rec_path.write_text(json.dumps(rec), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = graspgen_bridge.main([
                    "--record", str(rec_path), "--mode", "mock",
                    "--save-cloud", str(cloud_path),
                    "--out", str(out_path), "--mock-yaw-deg", "25",
                ])
            self.assertEqual(code, 0)
            self.assertTrue(cloud_path.exists())
            saved = json.loads(out_path.read_text("utf-8"))
            self.assertEqual(saved["status"], "candidate")
            self.assertTrue(saved["_mock"])
            self.assertEqual(saved["grasp"]["status"], "ok")
            self.assertAlmostEqual(saved["grasp"]["auto_yaw"]["delta_yaw_deg"], 25.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
