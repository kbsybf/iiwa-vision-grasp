"""夹爪"判到位"的判据测试。

为什么单独一个文件：`move_gripper` 是整条链上唯一替人回答"夹住了没有"的地方，
而它原来的成功条件里有一条纯时序猜想——连续三次回读相同即算稳定。帧发出到机械
动作起来之间有一段静止，这段静止与"夹住不动"在回读上完全一样。于是合爪可以在
手指还没动的情况下被判"已就位"，以原开度报成功（指间其实空着），抬升时掉件，
台账把这次失败记成掉落而不是夹持——归因也跟着错。

判据本身（连续几次、间隔多少）要真机定档，这里的用例只钉死一条不需要实测的
不变量：等于指令前开度的读数，不能当作"停住了"。
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))

import grasp_run  # noqa: E402


class Clock:
    """假时钟：`monotonic()` 不前进，只有 `sleep()` 推进，超时路径因此可测。"""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Reader:
    """按顺序给出回读值；序列耗尽后停在最后一个值（模拟"卡住不动"）。"""

    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def __call__(self):
        value = self.values[min(self.calls, len(self.values) - 1)]
        self.calls += 1
        return value


def drive(values, percent, timeout_s=6.0):
    """跑一次 move_gripper。values[0] 是指令前基线，其余是逐次回读。"""
    clock = Clock()
    reader = Reader(values)
    order = []

    def fake_request(frame):
        order.append("request")
        return frame

    def counting_read():
        order.append("read")
        return reader()

    with mock.patch.object(grasp_run, "gripper_request", fake_request), \
            mock.patch.object(grasp_run, "opening_percent", counting_read), \
            mock.patch.object(grasp_run, "monotonic", clock.monotonic), \
            mock.patch.object(grasp_run, "sleep", clock.sleep):
        try:
            return grasp_run.move_gripper(percent, timeout_s), reader, order
        except RuntimeError as error:
            return error, reader, order


class SettleCriteriaTests(unittest.TestCase):
    def test_empty_close_returns_target(self):
        # 全闭合且指间没东西：回到 0% 就是到位，不必等"稳定"。
        result, _, _ = drive([100, 37, 0], percent=0)
        self.assertEqual(result, 0)

    def test_static_reading_is_not_a_settle(self):
        # 核心回归：帧发出后手指还没动，读数一直是基线 100。旧判据在第三次相同
        # 回读就返回 100，等于"合爪成功"；新判据必须一直轮到超时。
        result, reader, _ = drive([100], percent=0)
        self.assertIsInstance(result, RuntimeError)
        self.assertGreater(reader.calls, 3)

    def test_grasped_object_settles_away_from_baseline(self):
        # 指间有工件：停在与基线不同的开度上，三次相同即算夹住。
        result, reader, _ = drive([100, 99, 40, 40, 40], percent=0)
        self.assertEqual(result, 40)
        self.assertEqual(reader.calls, 5)

    def test_returning_to_baseline_does_not_settle(self):
        # 动了一下又回到基线：合爪失败（工件掉了或压根没夹），不许报成功。
        result, _, _ = drive([100, 99, 100, 100, 100, 100], percent=0)
        self.assertIsInstance(result, RuntimeError)

    def test_baseline_is_read_before_the_command_is_sent(self):
        # 基线必须在指令之前读；发完再读，读到的已经是"可能动过"的值，
        # 等于把参照点和测量点混成一个。
        _, _, order = drive([100, 0], percent=0)
        self.assertEqual(order[:2], ["read", "request"])

    def test_already_at_target_returns_immediately(self):
        result, reader, _ = drive([0, 0], percent=0)
        self.assertEqual(result, 0)
        self.assertEqual(reader.calls, 2)     # 基线 + 一次回读

    def test_timeout_message_names_the_baseline(self):
        result, _, _ = drive([100], percent=0)
        self.assertIn("指令前 100%", str(result))


if __name__ == "__main__":
    unittest.main()
