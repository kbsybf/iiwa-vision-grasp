import io
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIBIIWA_DIR = ROOT / "Code" / "robot" / "libiiwa"
if str(LIBIIWA_DIR) not in sys.path:
    sys.path.insert(0, str(LIBIIWA_DIR))

import grasp_run  # noqa: E402
from libiiwa import Error  # noqa: E402
from grasp.pose import (choose_wrist_yaw_deg, euler_zyx, pose_from_xyz_abc,  # noqa: E402
                        rotate_abc_world_z, tilt_from_vertical_deg,
                        tool_rotation)
from perception.surface import shortest_yaw_delta_deg, world_closing_axis  # noqa: E402
from pipeline import replay  # noqa: E402


def _make_rect_points(width_mm, length_mm, angle_deg, n_side=25, center=(0.0, 0.0)):
    """Dense 3D grid on a horizontal Z=50 mm rectangle rotated by angle_deg CCW in World XY.

    width_mm lies along local +X (short side when width <= length), length_mm along local +Y.
    So the closing axis (across width_mm) points along angle_deg in World XY.
    """
    xs = np.linspace(-width_mm / 2.0, width_mm / 2.0, n_side)
    ys = np.linspace(-length_mm / 2.0, length_mm / 2.0, n_side)
    gx, gy = np.meshgrid(xs, ys)
    local = np.column_stack([gx.ravel(), gy.ravel()])
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    rot = np.array([[c, -s], [s, c]])
    xy = local @ rot.T + np.asarray(center, dtype=float)
    return np.column_stack([xy, np.full(len(xy), 50.0)])


def _make_disk_points(radius_mm=30.0, n_grid=41):
    xs = np.linspace(-radius_mm, radius_mm, n_grid)
    gx, gy = np.meshgrid(xs, xs)
    inside = (gx ** 2 + gy ** 2) <= radius_mm ** 2
    return np.column_stack([gx[inside], gy[inside], np.full(int(inside.sum()), 50.0)])


def _render_oblique_block_scene(width_mm, length_mm, height_mm, angle_deg,
                                center_xy=(-350.0, 480.0)):
    """Synthesize a 45-deg side-view depth frame pair (bg, cur) matching the real cell camera."""
    demo_cfg = json.loads((ROOT / "examples" / "demo_config.json").read_text("utf-8-sig"))
    cam_cfg = json.loads((ROOT / "examples" / "camera_fm851_e2.json").read_text("utf-8-sig"))
    # Use a 0.5x scaled sensor (640x480) for fast, low-quantization deterministic unit tests.
    scale = 0.5
    fx = cam_cfg["intrinsics"][0] * scale
    fy = cam_cfg["intrinsics"][1] * scale
    cx = cam_cfg["intrinsics"][2] * scale
    cy = cam_cfg["intrinsics"][3] * scale
    h, w = int(960 * scale), int(1280 * scale)

    t_wc = np.asarray(demo_cfg["T_world_camera"], dtype=float)
    cam_o = t_wc[:3, 3]
    r_wc = t_wc[:3, :3]

    v, u = np.indices((h, w))
    ray_cam = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones((h, w))), axis=-1)
    ray_w = np.einsum("ij,hwj->hwi", r_wc, ray_cam)

    # Empty table at World Z = 0
    z_bg = -cam_o[2] / np.where(ray_w[..., 2] < -1e-6, ray_w[..., 2], -1.0)
    z_bg = np.where((ray_w[..., 2] < -1e-6) & (z_bg > 200) & (z_bg < 2500), z_bg, 0.0)

    # Top face at World Z = height_mm inside rotated rectangle around center_xy
    z_top = (height_mm - cam_o[2]) / np.where(ray_w[..., 2] < -1e-6, ray_w[..., 2], -1.0)
    p_top = cam_o + ray_w * z_top[..., None]
    dx = p_top[..., 0] - center_xy[0]
    dy = p_top[..., 1] - center_xy[1]
    c, s = math.cos(math.radians(-angle_deg)), math.sin(math.radians(-angle_deg))
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    on_top = (np.abs(lx) <= width_mm / 2.0) & (np.abs(ly) <= length_mm / 2.0) & (z_top > 200)
    z_cur = np.where(on_top, z_top, z_bg)

    config = {
        "source": "synthetic",
        "frame_id": f"oblique-{width_mm}x{length_mm}-{angle_deg}deg",
        "intrinsics": [fx, fy, cx, cy],
        "depth_scale_mm": 1.0,
        "T_world_camera": demo_cfg["T_world_camera"],
        "T_grasp_tcp": demo_cfg["T_grasp_tcp"],
        "tool_abc_rad": demo_cfg["tool_abc_rad"],
        "grasp_depth_mm": 20.0,
        "place_mm": demo_cfg["place_mm"],
        "plan": demo_cfg["plan"],
        "thresholds": {
            "plane_tol_mm": 2.0,
            "min_height_mm": 20.0,
            "min_delta_mm": 8.0,
            "max_std_mm": 4.0,
            "min_clearance_px": 2.0,
            "min_area_px": 40,
            "top_band_mm": 8.0,
        },
    }
    return z_bg, z_cur, config


class WorldClosingAxisTests(unittest.TestCase):
    def test_square_rect_mode_recovers_angle_with_90deg_period(self):
        pts = _make_rect_points(50.0, 50.0, 30.0)
        r = world_closing_axis(pts, mode="rect")
        self.assertTrue(r["world_orientation_reliable"])
        self.assertAlmostEqual(r["world_closing_period_deg"], 90.0, places=5)
        self.assertAlmostEqual(r["world_width_mm"], 50.0, delta=0.5)
        self.assertAlmostEqual(r["world_length_mm"], 50.0, delta=0.5)
        delta = shortest_yaw_delta_deg(r["world_closing_axis_deg"], 0.0, r["world_closing_period_deg"])
        self.assertAlmostEqual(delta, 30.0, delta=0.5)

    def test_square_rotated_60deg_takes_shortest_minus_30deg_turn(self):
        pts = _make_rect_points(50.0, 50.0, 60.0)
        r = world_closing_axis(pts, mode="rect")
        delta = shortest_yaw_delta_deg(r["world_closing_axis_deg"], 0.0, r["world_closing_period_deg"])
        self.assertAlmostEqual(delta, -30.0, delta=0.5)

    def test_rectangle_closes_across_short_side_with_180deg_period(self):
        pts = _make_rect_points(40.0, 90.0, 35.0)
        r = world_closing_axis(pts, mode="rect")
        self.assertTrue(r["world_orientation_reliable"])
        self.assertAlmostEqual(r["world_closing_period_deg"], 180.0, places=5)
        self.assertAlmostEqual(r["world_width_mm"], 40.0, delta=0.5)
        self.assertAlmostEqual(r["world_length_mm"], 90.0, delta=0.5)
        delta = shortest_yaw_delta_deg(r["world_closing_axis_deg"], 0.0, r["world_closing_period_deg"])
        self.assertAlmostEqual(delta, 35.0, delta=0.5)

    def test_round_disk_marked_unreliable_in_rect_mode(self):
        pts = _make_disk_points(30.0)
        r = world_closing_axis(pts, mode="rect")
        self.assertFalse(r["world_orientation_reliable"])
        self.assertLess(r["world_rect_fill"], 0.80)

    def test_pca_mode_for_elongated_vs_round(self):
        elongated = _make_rect_points(40.0, 100.0, 25.0)
        r = world_closing_axis(elongated, mode="pca")
        self.assertTrue(r["world_orientation_reliable"])
        self.assertAlmostEqual(r["world_closing_period_deg"], 180.0)
        delta = shortest_yaw_delta_deg(r["world_closing_axis_deg"], 0.0, 180.0)
        self.assertAlmostEqual(delta, 25.0, delta=0.5)

        disk = _make_disk_points(30.0)
        self.assertFalse(world_closing_axis(disk, mode="pca")["world_orientation_reliable"])


class PoseYawHelpersTests(unittest.TestCase):
    def test_rotate_abc_world_z_preserves_vertical_and_shifts_a(self):
        base = [-2.356194490192345, 0.0, math.pi]  # -135 deg
        rotated = rotate_abc_world_z(base, 30.0)
        self.assertAlmostEqual(math.degrees(rotated[0]), -105.0, delta=1e-4)
        self.assertAlmostEqual(tilt_from_vertical_deg(rotated), 0.0, delta=1e-4)

    def test_choose_wrist_yaw_flips_180_to_respect_a7_limit(self):
        # base_a7 = 80.38; delta = -88 -> A7 = 168.38 > 165 -> must flip to +92 (A7 = -11.62)
        picked = choose_wrist_yaw_deg(
            desired_axis_deg=-88.0, base_axis_deg=0.0, period_deg=180.0,
            base_a7_deg=80.38, max_abs_a7_deg=165.0)
        self.assertIsNotNone(picked)
        self.assertAlmostEqual(picked["delta_yaw_deg"], 92.0, delta=1e-6)
        self.assertAlmostEqual(picked["target_a7_deg"], -11.62, delta=1e-6)


class PipelineAutoYawTests(unittest.TestCase):
    def test_oblique_camera_cube_30deg_recovers_world_yaw_and_plans_consistently(self):
        bg, cur, cfg = _render_oblique_block_scene(50.0, 50.0, 50.0, angle_deg=30.0)
        cfg["auto_yaw"] = {
            "enabled": True,
            "mode": "rect",
            "base_closing_axis_world_deg": 0.0,
            "base_a7_deg": 80.38,
            "max_abs_a7_deg": 165.0,
        }
        res = replay(bg, cur, cfg)
        self.assertEqual(res["status"], "candidate")
        self.assertEqual(res["grasp"]["status"], "ok")
        self.assertNotIn("_surface_points_cam_mm", res)
        # JSON serializable check
        json.dumps(res)

        ay = res["grasp"]["auto_yaw"]
        self.assertTrue(ay["applied"])
        self.assertAlmostEqual(ay["delta_yaw_deg"], 30.0, delta=1.5)
        self.assertAlmostEqual(ay["target_a7_deg"], 50.38, delta=1.5)
        # 自动转腕必须在节拍预算里显式记为待实测缺口，不能静默漏项
        budget = res["plan"]["budget"]
        align_phases = [p for p in budget["phases"] if p["name"] == "align_a7"]
        self.assertEqual(len(align_phases), 1)
        self.assertIsNone(align_phases[0]["s"])
        self.assertIn("align_a7", budget["gaps"])
        self.assertAlmostEqual(budget["a7_align_deg"], ay["delta_yaw_deg"], delta=1e-6)
        self.assertNotEqual(res["plan"]["cycle_decision"], "fits")
        # All motion steps in plan must carry the exact same rotated abc_rad
        motion_steps = [s for s in res["plan"]["steps"] if s["motion"] != "gripper"]
        for step in motion_steps:
            self.assertTrue(np.allclose(step["abc_rad"], res["grasp"]["abc_rad"], atol=1e-6))
        self.assertAlmostEqual(math.degrees(res["grasp"]["abc_rad"][0]), -105.0, delta=1.5)

    def test_auto_yaw_disabled_by_default_keeps_fixed_orientation(self):
        bg, cur, cfg = _render_oblique_block_scene(50.0, 50.0, 50.0, angle_deg=30.0)
        res = replay(bg, cur, cfg)
        self.assertNotIn("auto_yaw", res["grasp"])
        self.assertNotIn("world_orientation", res)
        self.assertAlmostEqual(math.degrees(res["grasp"]["abc_rad"][0]), -135.0, delta=0.1)
        self.assertNotIn("align_a7", [p["name"] for p in res["plan"]["budget"]["phases"]])
        self.assertIsNone(res["plan"]["budget"]["a7_align_deg"])

    def test_auto_yaw_skips_when_tool_is_tilted(self):
        bg, cur, cfg = _render_oblique_block_scene(50.0, 50.0, 50.0, angle_deg=30.0)
        cfg["tool_abc_rad"] = [-2.278, 0.471, -3.105]  # old 27 deg tilt
        cfg["auto_yaw"] = True
        res = replay(bg, cur, cfg)
        ay = res["grasp"]["auto_yaw"]
        self.assertFalse(ay["applied"])
        self.assertEqual(ay["reason"], "tool_not_vertical")
        self.assertTrue(any("auto_yaw" in w for w in res["grasp"].get("warnings", [])))


class GraspRunAlignA7Tests(unittest.TestCase):
    def _vertical_state(self, a7_deg=80.38, z_m=0.571):
        # Exact iiwa SAFE vertical kinematics: A_world = wrap_180(A1 + 180 - A7)
        a1_deg = 125.38
        a_world_rad = math.radians(((a1_deg + 180.0 - a7_deg + 180.0) % 360.0) - 180.0)
        return {
            "joint_position": np.radians([a1_deg, 16.67, 0.0, -82.68, 0.0, 80.64, a7_deg]),
            "cartesian_position": np.array([-0.298, 0.420, z_m]),
            "cartesian_orientation": np.array([a_world_rad, 0.0, math.pi]),
            "is_ready_to_move": True,
            "has_active_motion": False,
            "has_fired_condition": False,
            "last_error": Error.NO_ERROR,
        }

    def test_plan_a7_alignment_exact_sign(self):
        state = self._vertical_state(a7_deg=80.38)
        target_abc = rotate_abc_world_z(state["cartesian_orientation"], 30.0)
        info = grasp_run.plan_a7_alignment(state, target_abc)
        self.assertAlmostEqual(info["delta_yaw_deg"], 30.0, delta=1e-4)
        self.assertAlmostEqual(info["target_a7_deg"], 50.38, delta=1e-4)
        # A1..A6 unchanged
        self.assertTrue(np.allclose(info["target_joints_deg"][:6],
                                    [125.38, 16.67, 0.0, -82.68, 0.0, 80.64], atol=1e-6))

    def test_plan_a7_alignment_rejects_tilted_pose(self):
        state = self._vertical_state()
        state["cartesian_orientation"] = np.array([-2.278, 0.471, -3.105])
        with self.assertRaises(ValueError):
            grasp_run.plan_a7_alignment(state, [-2.3562, 0.0, math.pi])

    def test_execute_plan_with_align_a7_passes_5deg_gate_after_wrist_turn(self):
        base_state = self._vertical_state(a7_deg=80.38, z_m=0.571)
        target_abc = rotate_abc_world_z(base_state["cartesian_orientation"], 32.0)

        class FakeRobot:
            def __init__(self, st):
                self.st = dict(st)
                self.joint_cmds = []
                self.cart_cmds = []

            def get_state(self, refresh=True):
                return dict(self.st)

            def set_tool(self, idx): return True
            def set_control_interface(self, x): return True
            def set_control_mode(self, x): return True
            def set_execution_type(self, x): return True
            def set_motion_type(self, x): return True
            def set_desired_joint_velocity_rel(self, v): return True
            def set_desired_cartesian_velocity(self, v): return True
            def command_stop(self): return True

            def command_joint_position(self, q):
                self.joint_cmds.append(np.degrees(q).tolist())
                self.st["joint_position"] = np.asarray(q, dtype=float)
                a1, a7 = math.degrees(q[0]), math.degrees(q[6])
                a_w = math.radians(((a1 + 180.0 - a7 + 180.0) % 360.0) - 180.0)
                self.st["cartesian_orientation"] = np.array([a_w, 0.0, math.pi])
                return True

            def command_cartesian_pose(self, xyz, abc):
                self.cart_cmds.append((list(xyz), list(abc)))
                self.st["cartesian_position"] = np.asarray(xyz, dtype=float)
                self.st["cartesian_orientation"] = np.asarray(abc, dtype=float)
                return True

        robot = FakeRobot(base_state)
        steps = [
            {"name": "pre_grasp", "motion": "lin", "target_mm": [-300.0, 420.0, 320.0],
             "abc_rad": target_abc, "speed_mm_s": 80.0},
            {"name": "descend", "motion": "lin", "target_mm": [-300.0, 420.0, 230.0],
             "abc_rad": target_abc, "speed_mm_s": 20.0},
        ]
        with mock.patch("builtins.input", return_value="RUN"), \
             mock.patch.object(grasp_run, "sleep", return_value=None), \
             mock.patch.object(grasp_run, "opening_percent", return_value=100):
            ok, _ = grasp_run.execute_plan(robot, steps, execute=True, align_a7=True)
        self.assertTrue(ok)
        self.assertGreaterEqual(len(robot.joint_cmds), 4)  # 32 deg stepped <= 10 deg/step
        self.assertAlmostEqual(robot.joint_cmds[-1][6], 48.38, delta=1e-4)
        self.assertEqual(len(robot.cart_cmds), 2)

    def test_execute_plan_align_a7_rejects_start_below_grasp_z(self):
        low_state = self._vertical_state(a7_deg=80.38, z_m=0.200)
        target_abc = rotate_abc_world_z(low_state["cartesian_orientation"], 25.0)

        class FakeRobot:
            def get_state(self, refresh=True): return dict(low_state)
            def set_tool(self, idx): return True
            def set_control_interface(self, x): return True
            def set_control_mode(self, x): return True
            def set_execution_type(self, x): return True

        steps = [
            {"name": "pre_grasp", "motion": "lin", "target_mm": [-300.0, 420.0, 320.0],
             "abc_rad": target_abc, "speed_mm_s": 80.0},
            {"name": "descend", "motion": "lin", "target_mm": [-300.0, 420.0, 230.0],
             "abc_rad": target_abc, "speed_mm_s": 20.0},
        ]
        with mock.patch("builtins.input", return_value="RUN"):
            with self.assertRaisesRegex(RuntimeError, "低于抓取点"):
                grasp_run.execute_plan(FakeRobot(), steps, execute=True, align_a7=True)

    def test_cli_help_includes_align_a7(self):
        proc = subprocess.run(
            [sys.executable, str(LIBIIWA_DIR / "grasp_run.py"), "--help"],
            capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--align-a7", proc.stdout)


if __name__ == "__main__":
    unittest.main()
