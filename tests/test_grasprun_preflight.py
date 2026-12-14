"""起点校验闸门的判据测试。

为什么单独一个文件：`grasp_run.py` 是唯一会真的驱动机械臂的下发入口，而它原来
在第一条 `command_cartesian_pose` 之前只看两件事——有没有在运动、七个步骤的
姿态是否互相一致。起点本身是什么姿态、起点在哪个高度，一概不看。于是"起点
姿态离 plan 差 90°"这种现场最常见的情况，会被控制柜当成一次"平移 + 转身"的
LIN 插补跑出去：路径没人预演，而超时只按平移距离算。

这里的用例分两层：纯函数判据（快、不碰机器人）和行为判据（注入假机器人，
真跑 `execute_plan`，断言"一条运动指令都没发出去"）。后者是必要的——把
`if problems:` 改成 `if False:` 之后，判据函数本身的测试仍然全绿。
"""
import contextlib
import io
import sys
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

GRASP = np.eye(4)
GRASP[:3, :3] = tool_rotation(0)
GRASP[:3, 3] = [300, 100, 650]
PLAN_ABC = euler_zyx(GRASP[:3, :3])
STEPS = plan(GRASP)["steps"]          # pre_grasp / descend / close / lift
GRASP_Z_MM = 650.0                    # descend 的落点


def state_at(xyz_mm=(300.0, 100.0, 800.0), abc_rad=None, **overrides):
    state = {
        "joint_position": [0.0, -0.30, 0.0, -1.90, 0.0, 1.50, 0.0],
        "cartesian_position": [value / 1000.0 for value in xyz_mm],
        "cartesian_orientation": list(PLAN_ABC if abc_rad is None else abc_rad),
        "last_error": Error.NO_ERROR,
        "has_fired_condition": False,
        "has_active_motion": False,
        "is_ready_to_move": True,
    }
    state.update(overrides)
    return state


class OrientationGateTests(unittest.TestCase):
    def test_plan_orientation_passes(self):
        self.assertEqual(grasp_run.start_pose_problems(state_at(), STEPS), [])

    def test_small_deviation_passes(self):
        # 闸门是 5°，4° 不算违规：读数本身是 float32，且预抓取净空还会吸收一部分。
        self.assertEqual(
            grasp_run.start_pose_problems(state_at(abc_rad=[np.radians(4), 0.0, np.pi]), STEPS), [])

    def test_large_deviation_is_refused_and_names_the_angle(self):
        found = grasp_run.start_pose_problems(
            state_at(abc_rad=[np.radians(30), 0.0, np.pi]), STEPS)
        self.assertEqual(len(found), 1)
        self.assertIn("30.0°", found[0])
        self.assertIn("姿态", found[0])

    def test_deviation_is_measured_about_any_axis(self):
        # 只查 A 轴是不够的：B 轴偏 20° 同样是"没摆到 plan 姿态"。
        found = grasp_run.start_pose_problems(state_at(abc_rad=[0.0, np.radians(20), np.pi]), STEPS)
        self.assertEqual(len(found), 1)
        self.assertIn("姿态", found[0])


class HeightGateTests(unittest.TestCase):
    def test_start_below_grasp_point_is_refused(self):
        found = grasp_run.start_pose_problems(state_at(xyz_mm=(300.0, 100.0, GRASP_Z_MM - 20)), STEPS)
        self.assertEqual(len(found), 1)
        self.assertIn("低于抓取点", found[0])

    def test_start_level_with_grasp_point_passes(self):
        # 0 mm 是地板值：与抓取点同高仍合法，只是没有余量。
        self.assertEqual(
            grasp_run.start_pose_problems(state_at(xyz_mm=(300.0, 100.0, GRASP_Z_MM)), STEPS), [])


class GarbageStateTests(unittest.TestCase):
    def test_double_precision_garbage_blocks_before_any_geometry(self):
        state = state_at()
        state["cartesian_position"] = [3.4e38, 0.0, 0.0]
        found = grasp_run.start_pose_problems(state, STEPS)
        self.assertEqual(len(found), 1)
        self.assertIn("自检", found[0])
        self.assertIn("double_precision", found[0])

    def test_all_zero_state_blocks(self):
        state = state_at()
        state["joint_position"] = [0.0] * 7
        state["cartesian_position"] = [0.0] * 3
        state["cartesian_orientation"] = [0.0] * 3
        self.assertIn("自检", grasp_run.start_pose_problems(state, STEPS)[0])


class FakeRobot:
    """只实现 execute_plan 真正调用到的那几个口子；到位即"无运动"，让 wait_until 立刻返回。"""

    def __init__(self, state, jog_on_execution_type=None):
        self.state = state
        self.commands = []
        self.jog = jog_on_execution_type

    def get_state(self, refresh=False):
        return self.state

    def set_tool(self, index):
        self.commands.append("set_tool")
        return True

    def set_control_interface(self, value):
        self.commands.append("set_control_interface")
        return True

    def set_control_mode(self, value):
        self.commands.append("set_control_mode")
        return True

    def set_execution_type(self, value):
        self.commands.append("set_execution_type")
        if self.jog is not None:      # 模拟"敲完 RUN 之后、下发之前人手动动过臂"
            self.state["cartesian_orientation"] = list(self.jog)
        return True

    def set_motion_type(self, value):
        self.commands.append("set_motion_type")
        return True

    def set_desired_cartesian_velocity(self, value):
        self.commands.append("set_velocity")
        return True

    def command_cartesian_pose(self, xyz, abc):
        self.commands.append("move")
        self.state["cartesian_position"] = [float(v) for v in xyz]
        self.state["cartesian_orientation"] = [float(v) for v in abc]
        return True

    def command_stop(self):
        self.commands.append("stop")
        return True


class ExecutePlanBehaviourTests(unittest.TestCase):
    def run_plan(self, robot, execute=True, answer="RUN"):
        buffer = io.StringIO()
        with mock.patch.object(grasp_run, "move_gripper", return_value=0), \
                mock.patch.object(grasp_run, "opening_percent", return_value=0), \
                mock.patch("builtins.input", return_value=answer), \
                contextlib.redirect_stdout(buffer):
            result = grasp_run.execute_plan(robot, STEPS, execute, readback={})
        return result, buffer.getvalue()

    def test_off_orientation_sends_nothing(self):
        robot = FakeRobot(state_at(abc_rad=[0.0, 0.0, np.pi / 2]))
        with self.assertRaises(RuntimeError) as caught:
            self.run_plan(robot)
        self.assertIn("起点校验未通过", str(caught.exception))
        self.assertNotIn("move", robot.commands)
        self.assertNotIn("set_control_interface", robot.commands)

    def test_below_grasp_point_sends_nothing(self):
        robot = FakeRobot(state_at(xyz_mm=(300.0, 100.0, 500.0)))
        with self.assertRaises(RuntimeError):
            self.run_plan(robot)
        self.assertNotIn("move", robot.commands)

    def test_jogging_after_run_is_caught_by_the_second_gate(self):
        # 第一道闸门（RUN 之前）看到的是正确姿态，设完模式后重新读到的姿态已经变了。
        robot = FakeRobot(state_at(), jog_on_execution_type=[0.0, 0.0, np.pi / 2])
        with self.assertRaises(RuntimeError) as caught:
            self.run_plan(robot)
        self.assertIn("起点校验未通过", str(caught.exception))
        self.assertNotIn("move", robot.commands)

    def test_preview_reports_the_verdict_without_raising(self):
        robot = FakeRobot(state_at(abc_rad=[0.0, 0.0, np.pi / 2]))
        result, output = self.run_plan(robot, execute=False)
        self.assertEqual(result, (False, ""))
        self.assertIn("起点校验", output)
        self.assertNotIn("move", robot.commands)

    def test_preview_still_works_before_the_arm_is_enabled(self):
        # 预览的价值就在于"还没上使能时先把路径看清楚"，所以它不许要求就绪状态。
        robot = FakeRobot(state_at(is_ready_to_move=False))
        result, output = self.run_plan(robot, execute=False)
        self.assertEqual(result, (False, ""))
        self.assertIn("起点校验通过", output)

    def test_aligned_start_runs_the_whole_sequence(self):
        robot = FakeRobot(state_at())
        completed, note = self.run_plan(robot)[0]
        self.assertTrue(completed)
        self.assertEqual(robot.commands.count("move"), 3)   # pre_grasp / descend / lift
        self.assertIn("TCP@抓取", note)


if __name__ == "__main__":
    unittest.main()
