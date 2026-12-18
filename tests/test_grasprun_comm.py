"""通信类失败归因的测试。

为什么单独一个文件：验收要求失败按六类归因（感知/标定定位/运动/夹持/掉落放置/通信），
`trials.py` 与 CSV 也接受「通信」，但 `grasp_run.failure_class()` 原来只认显式类别和
「夹爪」字样，其余一律兜底成「运动」。现场真实会遇到的回连超时（TimeoutError /
socket.timeout）、连接断开（ConnectionError）和运动中偶发短包（struct.error，
12-16 收尾脚本实测过）全都被记成运动，通信类计数永远为 0，后续按失败占比调参会被带偏。

判据：通信层异常归入「通信」；显式类别仍优先；夹爪指令异常仍是「夹持」；其余兜底不变。
"""
import contextlib
import io
import json
import socket
import struct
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
from trials import read_attempts  # noqa: E402

GRASP = np.eye(4)
GRASP[:3, :3] = tool_rotation(0)
GRASP[:3, 3] = [300, 100, 650]
STEPS = plan(GRASP)["steps"]


def short_packet_error():
    """复现 libiiwa `_recv()` 在短包上的真实异常：struct.unpack 长度不足。"""
    try:
        struct.unpack("!38d", b"\x00" * 8)
    except struct.error as error:
        return error
    raise AssertionError("预期 struct.unpack 抛 struct.error")


class CommunicationFailureClassTests(unittest.TestCase):
    def test_timeout_is_communication(self):
        self.assertEqual(grasp_run.failure_class(TimeoutError("timed out")), "通信")

    def test_socket_timeout_is_communication(self):
        self.assertEqual(grasp_run.failure_class(socket.timeout("timed out")), "通信")

    def test_connection_reset_is_communication(self):
        self.assertEqual(grasp_run.failure_class(ConnectionResetError(10054, "reset")), "通信")

    def test_broken_pipe_is_communication(self):
        self.assertEqual(grasp_run.failure_class(BrokenPipeError("broken pipe")), "通信")

    def test_short_packet_is_communication(self):
        error = short_packet_error()
        self.assertEqual(grasp_run.failure_class(error), "通信")
        self.assertIn("buffer", str(error))

    def test_explicit_class_still_wins_over_communication_type(self):
        class CommWithExplicitClass(TimeoutError):
            failure_class = "掉落放置"

        self.assertEqual(grasp_run.failure_class(CommWithExplicitClass("断开")), "掉落放置")

    def test_gripper_and_motion_defaults_unchanged(self):
        self.assertEqual(grasp_run.failure_class(RuntimeError("夹爪 6 秒内未稳定")), "夹持")
        self.assertEqual(grasp_run.failure_class(RuntimeError("45 秒内未确认到位")), "运动")


class MainLoggingTests(unittest.TestCase):
    def run_main_with(self, error):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "target.json"
        log = Path(tmp.name) / "trials.csv"
        target.write_text(json.dumps({
            "frame_id": "comm-test",
            "grasp": {"status": "ok", "xyz_mm": [300.0, 100.0, 650.0]},
            "plan": {"steps": STEPS, "warnings": []},
        }), encoding="utf-8")
        shutdown = mock.Mock()

        class FakeLibIiwa:
            def __init__(self, **kwargs):
                self._communication = mock.Mock()

            def shutdown(self):
                shutdown()

        def fake_execute(robot, steps, execute, tool, readback):
            readback.update({"tcp_grasp_mm": [300.0, 100.0, 650.0], "opening_after_close": 42})
            raise error

        saved_argv = sys.argv
        with mock.patch.object(grasp_run, "LibIiwa", FakeLibIiwa), \
                mock.patch.object(grasp_run, "execute_plan", fake_execute), \
                contextlib.redirect_stdout(io.StringIO()):
            sys.argv = ["grasp_run.py", "--target", str(target),
                        "--log", str(log), "--group", "固定"]
            try:
                with self.assertRaises(type(error)):
                    grasp_run.main()
            finally:
                sys.argv = saved_argv
        self.assertTrue(shutdown.called)
        return read_attempts(log)

    def test_timeout_mid_run_is_logged_as_communication_failure(self):
        rows = self.run_main_with(TimeoutError("timed out"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["result"], "失败")
        self.assertEqual(rows[0]["failure"], "通信")
        self.assertEqual(float(rows[0]["opening_percent"]), 42.0)

    def test_short_packet_mid_run_is_logged_as_communication_failure(self):
        rows = self.run_main_with(short_packet_error())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["result"], "失败")
        self.assertEqual(rows[0]["failure"], "通信")

    def test_connection_reset_mid_run_is_logged_as_communication_failure(self):
        rows = self.run_main_with(ConnectionResetError(10054, "reset"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["result"], "失败")
        self.assertEqual(rows[0]["failure"], "通信")


if __name__ == "__main__":
    unittest.main()
