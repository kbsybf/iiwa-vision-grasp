"""抬升中检测到滑脱的处置测试。

为什么单独一个文件：`execute_plan` 在抬升后发现开度变化 > 5% 只打印警告，然后照常
把 `completed=True` 交回 `main()`，`log_attempt` 于是写一行 `result=成功 / failure=无`，
只在 note 里留一句"抬升中开度变化>5%"。试次统计按 result 计成功率，这一行会被算成成功，
"掉落放置"类别也永远不会被这条代码路径写到。检测到了异常却记账成功，属于静默假成功。

这里的判据：开度变化超过容差即中止后续转移，抛出带类别的 `FailureAbort`，台账记
`失败 / 掉落放置`，并保留已测到的开度与 TCP 回读用于事后归因。
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))

import grasp_run  # noqa: E402
from grasp.pose import euler_zyx, tool_rotation  # noqa: E402
from grasp.sequence import plan  # noqa: E402
from libiiwa import Error  # noqa: E402
from trials import read_attempts  # noqa: E402

GRASP = np.eye(4)
GRASP[:3, :3] = tool_rotation(0)
GRASP[:3, 3] = [300, 100, 650]
PLAN_ABC = euler_zyx(GRASP[:3, :3])
STEPS = plan(GRASP)["steps"]
GRASP_Z_MM = 650.0


def state_at():
    return {
        "joint_position": [0.0, -0.30, 0.0, -1.90, 0.0, 1.50, 0.0],
        "cartesian_position": [300 / 1000, 100 / 1000, 800 / 1000],
        "cartesian_orientation": list(PLAN_ABC),
        "last_error": Error.NO_ERROR,
        "has_fired_condition": False,
        "has_active_motion": False,
        "is_ready_to_move": True,
    }


class FakeRobot:
    """走完整条序列：命令下发即视为到位，状态回读为一致的真实量级数值。"""

    def __init__(self):
        self.state = state_at()

    def get_state(self, refresh=False):
        return self.state

    def set_tool(self, index):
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
        self.state["cartesian_position"] = [float(v) for v in xyz]
        self.state["cartesian_orientation"] = [float(v) for v in abc]
        return True

    def command_stop(self):
        return True


class SlipAbortTests(unittest.TestCase):
    def run_plan(self, held, after_lift):
        readback = {}
        robot = FakeRobot()
        buffer = io.StringIO()
        with mock.patch.object(grasp_run, "move_gripper", return_value=held), \
                mock.patch.object(grasp_run, "opening_percent", return_value=after_lift), \
                mock.patch("builtins.input", return_value="RUN"), \
                contextlib.redirect_stdout(buffer):
            return grasp_run.execute_plan(robot, STEPS, True, readback=readback), readback, buffer.getvalue()

    def test_slip_aborts_and_is_not_reported_as_complete(self):
        with self.assertRaises(grasp_run.FailureAbort) as caught:
            self.run_plan(held=42, after_lift=10)
        self.assertEqual(caught.exception.failure_class, "掉落放置")
        self.assertIn("42%", str(caught.exception))
        self.assertIn("10%", str(caught.exception))
        self.assertIn("滑脱", str(caught.exception))

    def test_slip_keeps_measurements_for_attribution(self):
        robot = FakeRobot()
        readback = {}
        with mock.patch.object(grasp_run, "move_gripper", return_value=42), \
                mock.patch.object(grasp_run, "opening_percent", return_value=10), \
                mock.patch("builtins.input", return_value="RUN"), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(grasp_run.FailureAbort):
                grasp_run.execute_plan(robot, STEPS, True, readback=readback)
        self.assertTrue(readback["slip"])
        self.assertEqual(readback["opening_after_close"], 42)
        self.assertEqual(readback["opening_after_lift"], 10)
        self.assertIn("tcp_grasp_mm", readback)

    def test_small_opening_change_is_still_complete(self):
        # 5% 容差本身未变：变化不超过容差仍按正常完成返回，不误报滑脱。
        (completed, note), readback, _ = self.run_plan(held=42, after_lift=45)
        self.assertTrue(completed)
        self.assertNotIn("slip", readback)
        self.assertIn("抬升后开度=45%", note)


class FailureClassTests(unittest.TestCase):
    def test_explicit_class_wins(self):
        error = grasp_run.FailureAbort("抬升后开度变化", "掉落放置")
        self.assertEqual(grasp_run.failure_class(error), "掉落放置")

    def test_gripper_error_stays_gripper(self):
        self.assertEqual(grasp_run.failure_class(RuntimeError("夹爪 6 秒内未稳定")), "夹持")

    def test_other_execution_error_defaults_to_motion(self):
        self.assertEqual(grasp_run.failure_class(RuntimeError("45 秒内未确认到位")), "运动")


class MainLoggingTests(unittest.TestCase):
    def test_aborted_slip_is_logged_as_dropped_placement_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "target.json"
            log = Path(tmp) / "trials.csv"
            target.write_text(json.dumps({
                "frame_id": "slip-test",
                "grasp": {"status": "ok", "xyz_mm": [300.0, 100.0, 650.0]},
                "plan": {"steps": STEPS, "warnings": []},
            }), encoding="utf-8")

            class FakeLibIiwa:
                def __init__(self, **kwargs):
                    self._communication = mock.Mock()

                def shutdown(self):
                    pass

            def fake_execute(robot, steps, execute, tool, readback):
                readback.update({"tcp_grasp_mm": [300.0, 100.0, 650.0],
                                 "opening_after_close": 42, "opening_after_lift": 10,
                                 "slip": True})
                raise grasp_run.FailureAbort("抬升后开度由 42% 变为 10%，判定滑脱", "掉落放置")

            saved_argv = sys.argv
            with mock.patch.object(grasp_run, "LibIiwa", FakeLibIiwa), \
                    mock.patch.object(grasp_run, "execute_plan", fake_execute), \
                    contextlib.redirect_stdout(io.StringIO()):
                sys.argv = ["grasp_run.py", "--target", str(target),
                            "--log", str(log), "--group", "固定"]
                try:
                    with self.assertRaises(grasp_run.FailureAbort):
                        grasp_run.main()
                finally:
                    sys.argv = saved_argv

            rows = read_attempts(log)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["result"], "失败")
            self.assertEqual(rows[0]["failure"], "掉落放置")
            self.assertIn("抬升中开度变化>5%", rows[0]["note"])
            self.assertEqual(float(rows[0]["opening_percent"]), 42.0)


if __name__ == "__main__":
    unittest.main()
