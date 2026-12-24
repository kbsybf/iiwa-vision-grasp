"""运动到位等待的就绪掉线/超时诊断信息测试。

12-23 随机组 19 次里 7 次记「运动」失败，其中多次只留下「移动期间机械臂退出就绪
状态」或「未确认到位」，没有当时的 last_error / 关节 / 末端 / active_motion，
无法判断是安全、使能、通信抖动还是控制柜状态。这里锁定：等待与判定逻辑不变
（连续 3 帧才判掉线、超时仍超时），只在异常信息里附上最后一帧现场读数。
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))

import grasp_run  # noqa: E402
from libiiwa import Error  # noqa: E402

TARGET_M = np.array([0.3, 0.1, 0.65])
ABC = [0.0, 0.0, 0.0]


def make_state(position_mm=(300.0, 100.0, 650.0), orientation=ABC, **overrides):
    state = {
        "joint_position": [0.1, -0.3, 0.0, -1.9, 0.0, 1.5, 0.0],
        "cartesian_position": [value / 1000.0 for value in position_mm],
        "cartesian_orientation": list(orientation),
        "last_error": Error.NO_ERROR,
        "has_fired_condition": False,
        "has_active_motion": False,
        "is_ready_to_move": True,
    }
    state.update(overrides)
    return state


class ScriptedRobot:
    """按顺序返回预设状态帧；播完后一直重复最后一帧。"""

    def __init__(self, states):
        self.states = list(states)
        self.reads = 0

    def get_state(self, refresh=False):
        index = min(self.reads, len(self.states) - 1)
        self.reads += 1
        return self.states[index]


class WaitDiagTests(unittest.TestCase):
    def call(self, robot, timeout_s=0.5):
        with mock.patch.object(grasp_run, "sleep", return_value=None):
            return grasp_run.wait_until(robot, TARGET_M, ABC, timeout_s)

    def test_three_consecutive_not_ready_frames_report_field_state(self):
        not_ready = make_state(is_ready_to_move=False, has_active_motion=True)
        robot = ScriptedRobot([not_ready, not_ready, not_ready])
        with self.assertRaises(RuntimeError) as caught:
            self.call(robot)
        message = str(caught.exception)
        self.assertIn("移动期间机械臂退出就绪状态", message)
        self.assertIn("连续 3 帧", message)
        self.assertIn("last_error=NO_ERROR", message)
        self.assertIn("ready=False", message)
        self.assertIn("active=True", message)
        self.assertIn("fired=False", message)
        self.assertIn("5.73", message)                  # 0.1 rad 转成度
        self.assertIn("tcp=[300.00, 100.00, 650.00]mm", message)
        self.assertIn("abc=[0.000, 0.000, 0.000]rad", message)
        self.assertEqual(grasp_run.failure_class(caught.exception), "运动")

    def test_two_drop_frames_then_ready_still_succeeds(self):
        drop = make_state(is_ready_to_move=False)
        robot = ScriptedRobot([drop, drop, make_state()])
        state = self.call(robot)
        self.assertTrue(state["is_ready_to_move"])
        self.assertEqual(robot.reads, 3)

    def test_counter_resets_after_a_ready_frame(self):
        drop = make_state(is_ready_to_move=False)
        far_ready = make_state(position_mm=(300.0, 100.0, 640.0))
        robot = ScriptedRobot([drop, drop, far_ready, drop, drop, make_state()])
        state = self.call(robot)
        self.assertEqual(robot.reads, 6)
        self.assertAlmostEqual(state["cartesian_position"][2], 0.65)

    def test_timeout_reports_last_observed_state(self):
        far = make_state(position_mm=(310.0, 120.0, 600.0))
        robot = ScriptedRobot([far])
        with mock.patch.object(grasp_run, "monotonic", side_effect=[0.0, 0.0, 0.01, 0.02, 1.0]):
            with mock.patch.object(grasp_run, "sleep", return_value=None):
                with self.assertRaises(RuntimeError) as caught:
                    grasp_run.wait_until(robot, TARGET_M, ABC, 0.5)
        message = str(caught.exception)
        self.assertIn("秒内未确认到位，流程终止", message)
        self.assertIn("最后状态：", message)
        self.assertIn("ready=True", message)
        self.assertIn("tcp=[310.00, 120.00, 600.00]mm", message)

    def test_timeout_without_any_frame_says_so(self):
        robot = ScriptedRobot([make_state()])
        with mock.patch.object(grasp_run, "monotonic", side_effect=[0.0, 1.0]):
            with self.assertRaises(RuntimeError) as caught:
                grasp_run.wait_until(robot, TARGET_M, ABC, 0.5)
        self.assertIn("未读到状态帧", str(caught.exception))
        self.assertEqual(robot.reads, 0)


if __name__ == "__main__":
    unittest.main()
