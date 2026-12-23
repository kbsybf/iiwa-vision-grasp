"""高空分步摆正脚本（align_vertical.py）的离线安全与数学测试。"""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))

import align_vertical  # noqa: E402
from grasp.pose import approach_from_abc, tilt_from_vertical_deg  # noqa: E402
from libiiwa import Error  # noqa: E402

SAFE_JOINTS_DEG = [125.91, 16.28, 7.48, -85.36, 150.25, -79.18, -90.0]
TILTED_ABC = [-2.278, 0.471, -3.105]


def make_state(xyz_mm=(-298.2, 420.1, 571.3), abc_rad=TILTED_ABC, joints_deg=SAFE_JOINTS_DEG):
    return {
        "joint_position": np.radians(joints_deg).tolist(),
        "cartesian_position": [v / 1000.0 for v in xyz_mm],
        "cartesian_orientation": list(abc_rad),
        "last_error": Error.NO_ERROR,
        "has_fired_condition": False,
        "has_active_motion": False,
        "is_ready_to_move": True,
    }


class FakeAlignRobot:
    def __init__(self, state, hit_limit_on_step=None):
        self.state = state
        self.commands = []
        self.poses = []
        self.hit_limit_on_step = hit_limit_on_step

    def get_state(self, refresh=False):
        return self.state

    def set_tool(self, index):
        self.commands.append("set_tool")
        return True

    def set_control_interface(self, value):
        return True

    def set_control_mode(self, value):
        return True

    def set_execution_type(self, value):
        return True

    def set_motion_type(self, value):
        return True

    def set_desired_cartesian_velocity(self, value):
        return True

    def command_cartesian_pose(self, xyz, abc):
        self.commands.append("move")
        self.poses.append((list(xyz), list(abc)))
        self.state["cartesian_position"] = [float(v) for v in xyz]
        self.state["cartesian_orientation"] = [float(v) for v in abc]
        if self.hit_limit_on_step is not None and len(self.poses) == self.hit_limit_on_step:
            bad = list(SAFE_JOINTS_DEG)
            bad[3] = -115.0  # A4 余量仅 5° < 10°
            self.state["joint_position"] = np.radians(bad).tolist()
        return True

    def command_stop(self):
        self.commands.append("stop")
        return True


class AlignVerticalTests(unittest.TestCase):
    def test_27_deg_pose_plans_6_slerp_steps_ending_vertical(self):
        plan_info = align_vertical.plan_vertical_steps(make_state(), max_step_deg=5.0)
        self.assertFalse(plan_info["already_vertical"])
        self.assertAlmostEqual(plan_info["start_tilt_deg"], 27.06, delta=0.1)
        self.assertAlmostEqual(plan_info["rotation_deg"], 27.06, delta=0.1)
        self.assertEqual(len(plan_info["steps"]), 6)
        # 倾角单调下降直至 0°
        tilts = [s["tilt_deg"] for s in plan_info["steps"]]
        self.assertEqual(tilts, sorted(tilts, reverse=True))
        self.assertLess(tilts[-1], 0.05)
        np.testing.assert_allclose(
            approach_from_abc(plan_info["steps"][-1]["abc_rad"]), [0.0, 0.0, -1.0], atol=1e-6)

    def test_low_flange_height_is_rejected_before_any_command(self):
        robot = FakeAlignRobot(make_state(xyz_mm=(-298.2, 420.1, 220.0)))
        with self.assertRaises(RuntimeError) as caught:
            align_vertical.execute_alignment(robot, execute=True)
        self.assertIn("安全旋转高度", str(caught.exception))
        self.assertEqual(robot.commands, [])

    def test_preview_sends_nothing(self):
        robot = FakeAlignRobot(make_state())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = align_vertical.execute_alignment(robot, execute=False)
        self.assertIsNone(result)
        self.assertEqual(robot.commands, [])
        self.assertIn("预览结束", buf.getvalue())

    def test_execute_rotates_in_place_to_vertical(self):
        robot = FakeAlignRobot(make_state())
        buf = io.StringIO()
        with mock.patch("builtins.input", return_value="RUN"), \
                contextlib.redirect_stdout(buf):
            final = align_vertical.execute_alignment(robot, execute=True)
        self.assertEqual(len(robot.poses), 6)
        self.assertLess(tilt_from_vertical_deg(final["cartesian_orientation"]), 0.05)
        # 全程 XYZ 保持不变
        for xyz, _ in robot.poses:
            np.testing.assert_allclose(xyz, [-0.2982, 0.4201, 0.5713], atol=1e-6)
        self.assertIn("--home-joints", buf.getvalue())

    def test_joint_margin_violation_mid_align_aborts_and_stops(self):
        robot = FakeAlignRobot(make_state(), hit_limit_on_step=2)
        with mock.patch("builtins.input", return_value="RUN"), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError) as caught:
                align_vertical.execute_alignment(robot, execute=True)
        self.assertIn("关节余量", str(caught.exception))
        self.assertEqual(len(robot.poses), 2)
        self.assertIn("stop", robot.commands)

    def test_already_vertical_sends_no_motion(self):
        robot = FakeAlignRobot(make_state(abc_rad=[-2.2868, 0.0, np.pi]))
        with contextlib.redirect_stdout(io.StringIO()):
            final = align_vertical.execute_alignment(robot, execute=True)
        self.assertIsNotNone(final)
        self.assertEqual(robot.commands, [])

    def test_cli_help_renders_cleanly(self):
        saved = sys.argv
        buf = io.StringIO()
        try:
            sys.argv = ["align_vertical.py", "--help"]
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as caught:
                    align_vertical.main()
        finally:
            sys.argv = saved
        self.assertEqual(caught.exception.code, 0)
        self.assertIn("--max-step-deg", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
