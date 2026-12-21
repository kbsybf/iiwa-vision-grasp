"""夹爪初始化程序：验证推断帧、闭环判定与失败时不静默继续。"""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "Code" / "robot" / "libiiwa"
sys.path.insert(0, str(ROBOT_DIR))

import gripper_init  # noqa: E402
from gripper import (INITIALIZED, NOT_INITIALIZED, QUERY_INITIALIZED,  # noqa: E402
                     gripper_request)


class FakeConnection:
    def __init__(self, frames):
        self.frames = list(frames)
        self.sent = []

    def sendall(self, data):
        self.sent.append(data)

    def settimeout(self, value):
        pass

    def recv(self, count):
        return self.frames.pop(0) if self.frames else b""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def serve(frames):
    connection = FakeConnection(frames)
    return mock.patch("socket.create_connection", return_value=connection), connection


class GripperInitTests(unittest.TestCase):
    def test_initialized_state_needs_no_command(self):
        patches, connection = serve([INITIALIZED])
        with patches:
            ok, message = gripper_init.initialize(settle_s=0)
        self.assertTrue(ok)
        self.assertEqual(connection.sent, [QUERY_INITIALIZED])
        self.assertIn("已处于初始化状态", message)

    def test_inferred_frame_matches_protocol_structure(self):
        self.assertEqual(
            gripper_init.INITIALIZE,
            bytes.fromhex("FF FE FD FC 01 08 02 01 00 00 00 00 00 FB"),
        )
        self.assertEqual(gripper_init.INITIALIZE[5], QUERY_INITIALIZED[5])
        self.assertEqual(gripper_init.INITIALIZE[7], 1)
        self.assertEqual(QUERY_INITIALIZED[7], 0)

    def test_uninitialized_state_sends_command_then_verifies(self):
        # 首查状态 → gripper_request 前置确认 → 命令帧 → 闭环回读
        patches, connection = serve([
            NOT_INITIALIZED,
            NOT_INITIALIZED,
            gripper_init.INITIALIZE,
            INITIALIZED,
        ])
        with patches:
            ok, message = gripper_init.initialize(settle_s=0)
        self.assertTrue(ok)
        self.assertIn("初始化成功", message)
        self.assertEqual(
            connection.sent,
            [QUERY_INITIALIZED, QUERY_INITIALIZED, gripper_init.INITIALIZE, QUERY_INITIALIZED],
        )

    def test_command_reply_mismatch_is_rejected(self):
        wrong = bytes.fromhex("FF FE FD FC 01 08 02 01 00 01 00 00 00 FB")
        patches, _ = serve([NOT_INITIALIZED, NOT_INITIALIZED, wrong])
        with patches, self.assertRaises(RuntimeError):
            gripper_init.initialize(settle_s=0)

    def test_state_not_changed_after_command_is_reported(self):
        # 帧序：查状态 → (请求前置查询, 命令回包) → 窗口 0 s 不消费帧 → 到期直读一次
        patches, _ = serve([
            NOT_INITIALIZED,
            NOT_INITIALIZED,
            gripper_init.INITIALIZE,
            NOT_INITIALIZED,
        ])
        with patches, mock.patch.object(gripper_init, "STATUS_TIMEOUT_S", 0.0):
            with self.assertRaises(RuntimeError) as caught:
                gripper_init.initialize(settle_s=0)
        message = str(caught.exception)
        # 实机证明帧是对的、只是慢，所以措辞必须先让人复查状态，不能直接断言帧错。
        self.assertIn("先跑 gripper_init.py --dry-run", message)
        self.assertNotIn("推断的命令帧可能不对", message)

    def test_slow_state_change_is_success_not_frame_error(self):
        # 2026-12-08 实机形态：窗口内没赶上，到期后直读发现已是初始化。
        patches, _ = serve([
            NOT_INITIALIZED,
            NOT_INITIALIZED,
            gripper_init.INITIALIZE,
            INITIALIZED,
        ])
        with patches, mock.patch.object(gripper_init, "STATUS_TIMEOUT_S", 0.0):
            ok, message = gripper_init.initialize(settle_s=0)
        self.assertTrue(ok)
        self.assertIn("超过", message)

    def test_window_is_long_enough_for_the_measured_lag(self):
        # 5 s 已被实机证伪；不允许再缩回去。
        self.assertGreaterEqual(gripper_init.STATUS_TIMEOUT_S, 15.0)

    def test_settle_wait_happens_after_success(self):
        # 2026-12-15 实机：状态位变 1 后立刻 CLOSE 会超时无回包，等几秒才成功。
        patches, _ = serve([
            NOT_INITIALIZED,
            NOT_INITIALIZED,
            gripper_init.INITIALIZE,
            INITIALIZED,
        ])
        with patches, mock.patch.object(gripper_init, "sleep") as sleep_mock:
            ok, message = gripper_init.initialize()
        self.assertTrue(ok)
        sleep_mock.assert_called_once_with(gripper_init.SETTLE_S)
        self.assertIn("稳定等待", message)

    def test_settle_wait_can_be_skipped_for_tests(self):
        patches, _ = serve([
            NOT_INITIALIZED,
            NOT_INITIALIZED,
            gripper_init.INITIALIZE,
            INITIALIZED,
        ])
        with patches, mock.patch.object(gripper_init, "sleep") as sleep_mock:
            gripper_init.initialize(settle_s=0)
        sleep_mock.assert_not_called()

    def test_abnormal_status_frame_is_rejected(self):
        bad = bytes.fromhex("FF FE FD FC 01 08 02 00 00 02 00 00 00 FB")
        patches, _ = serve([bad])
        with patches, self.assertRaises(RuntimeError):
            gripper_init.initialize(settle_s=0)

    def test_query_status_does_not_skip_initialized_frame(self):
        # gripper_request 会把 INITIALIZED 当抢答帧跳过；query_status 必须直接读到它
        patches, connection = serve([INITIALIZED])
        with patches:
            self.assertTrue(gripper_init.query_status())
        self.assertEqual(connection.sent, [QUERY_INITIALIZED])


if __name__ == "__main__":
    unittest.main()
