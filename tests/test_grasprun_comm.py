"""通信类失败归因的测试。

为什么单独一个文件：验收要求失败按六类归因（感知/标定定位/运动/夹持/掉落放置/通信），
`trials.py` 与 CSV 也接受「通信」，但 `grasp_run.failure_class()` 原来只认显式类别和
「夹爪」字样，其余一律兜底成「运动」。现场真实会遇到的回连超时（TimeoutError /
socket.timeout）、连接断开（ConnectionError）和运动中偶发短包（struct.error，
12-16 收尾脚本实测过）全都被记成运动，通信类计数永远为 0，后续按失败占比调参会被带偏。

判据：通信层异常归入「通信」；显式类别仍优先；夹爪指令异常仍是「夹持」；其余兜底不变。
回连阶段（LibIiwa 构造 / 设超时）失败同样记「通信」，并写一行 失败/通信 到 CSV。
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


class ConnectionPhaseLoggingTests(unittest.TestCase):
    """回连阶段失败（LibIiwa 构造里的 bind/accept，或随后设超时）同样是通信层失败。

    原实现把这句 `robot = LibIiwa(...)` 放在 try 之前：bind 失败（libiiwa.init 抛的
    是裸 Exception「Could not create communication endpoint ...」）直接冒泡出 main，
    既不写 CSV 也不归类。验收口径「拒抓也计入总试次」，30 次连续测试里每一次回连失败
    都必须留下一行 失败/通信，否则成功率被高估、归因缺一块。
    """

    def run_main_with_connection(self, factory, with_log=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "target.json"
        log = Path(tmp.name) / "trials.csv"
        target.write_text(json.dumps({
            "frame_id": "conn-phase",
            "grasp": {"status": "ok", "xyz_mm": [300.0, 100.0, 650.0]},
            "plan": {"steps": STEPS, "warnings": []},
        }), encoding="utf-8")
        argv = ["grasp_run.py", "--target", str(target)]
        if with_log:
            argv += ["--log", str(log), "--group", "固定"]
        saved_argv = sys.argv
        with mock.patch.object(grasp_run, "LibIiwa", factory), \
                mock.patch.object(grasp_run, "execute_plan",
                                  side_effect=AssertionError("回连失败不应进入 execute_plan")), \
                contextlib.redirect_stdout(io.StringIO()):
            sys.argv = argv
            try:
                with self.assertRaises(grasp_run.FailureAbort) as caught:
                    grasp_run.main()
            finally:
                sys.argv = saved_argv
        rows = read_attempts(log) if with_log and log.exists() else None
        return caught.exception, rows

    def test_bind_failure_is_logged_as_communication(self):
        def bind_fails(**kwargs):
            raise Exception("Could not create communication endpoint at 172.31.1.10:12225")

        error, rows = self.run_main_with_connection(bind_fails)
        self.assertEqual(error.failure_class, "通信")
        self.assertIn("回连阶段失败", str(error))
        self.assertIsInstance(error.__cause__, Exception)  # 原始异常链保留
        self.assertIn("172.31.1.10:12225", str(error.__cause__))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["result"], "失败")
        self.assertEqual(rows[0]["failure"], "通信")
        self.assertEqual(float(rows[0]["target_x_mm"]), 300.0)
        self.assertEqual(rows[0]["actual_x_mm"], "")
        self.assertEqual(rows[0]["opening_percent"], "")

    def test_socket_setup_failure_after_construct_shuts_down_and_logs_communication(self):
        shutdown = mock.Mock()

        class FakeLibIiwa:
            def __init__(self, **kwargs):
                self._communication = mock.Mock()
                self._communication.set_timeout.side_effect = OSError(9, "bad file descriptor")

            def shutdown(self):
                shutdown()

        error, rows = self.run_main_with_connection(FakeLibIiwa)
        self.assertEqual(error.failure_class, "通信")
        self.assertTrue(shutdown.called)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["failure"], "通信")

    def test_connection_failure_without_log_still_raises_as_communication(self):
        def accept_fails(**kwargs):
            raise OSError(10049, "cannot assign requested address")

        error, rows = self.run_main_with_connection(accept_fails, with_log=False)
        self.assertEqual(error.failure_class, "通信")
        self.assertIsNone(rows)


class ConnectTimeoutTests(unittest.TestCase):
    """柜侧不回连时必须有超时，不能无声挂死。

    12-22 现场连踩：柜内 LibIiwa 应用停连后，`grasp_run.py` 一直等 accept，
    终端只有一行"等待连接"，人分不清是卡死还是等柜子。现在等待带心跳与超时，
    超时按通信类失败落一行 CSV（拒抓也计入总试次）。
    """

    def test_timeout_is_logged_as_communication(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "target.json"
        log = Path(tmp.name) / "trials.csv"
        target.write_text(json.dumps({
            "frame_id": "timeout-test",
            "grasp": {"status": "ok", "xyz_mm": [300.0, 100.0, 650.0]},
            "plan": {"steps": STEPS, "warnings": []},
        }), encoding="utf-8")
        saved_argv = sys.argv
        with mock.patch.object(grasp_run.netwait, "wait_for_connect",
                               return_value=(None, 120.0)), \
                mock.patch.object(grasp_run, "execute_plan",
                                  side_effect=AssertionError("超时不应进入 execute_plan")), \
                contextlib.redirect_stdout(io.StringIO()):
            sys.argv = ["grasp_run.py", "--target", str(target),
                        "--log", str(log), "--group", "固定"]
            try:
                with self.assertRaises(grasp_run.FailureAbort) as caught:
                    grasp_run.main()
            finally:
                sys.argv = saved_argv
        self.assertEqual(caught.exception.failure_class, "通信")
        self.assertIn("超时", str(caught.exception))
        rows = read_attempts(log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["result"], "失败")
        self.assertEqual(rows[0]["failure"], "通信")

    def test_real_wait_timeout_uses_connect_timeout_and_logs_communication(self):
        """不 mock wait_for_connect：真跑一次短超时，锁住 --connect-timeout 的传递与闭环。

        上一项只验证「拿到 None 之后怎么归因」；这一项把 LibIiwa 换成慢连接，让
        netwait 真的等到超时返回 None，防止参数没传进 wait_for_connect 仍被旧测试放过。
        """
        import time

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "target.json"
        log = Path(tmp.name) / "trials.csv"
        target.write_text(json.dumps({
            "frame_id": "real-timeout-test",
            "grasp": {"status": "ok", "xyz_mm": [300.0, 100.0, 650.0]},
            "plan": {"steps": STEPS, "warnings": []},
        }), encoding="utf-8")

        class SlowLibIiwa:
            def __init__(self, **kwargs):
                time.sleep(0.4)
                self._communication = mock.Mock()

        saved_argv = sys.argv
        with mock.patch.object(grasp_run, "LibIiwa", SlowLibIiwa), \
                mock.patch.object(grasp_run, "execute_plan",
                                  side_effect=AssertionError("超时不应进入 execute_plan")), \
                contextlib.redirect_stdout(io.StringIO()):
            sys.argv = ["grasp_run.py", "--target", str(target),
                        "--log", str(log), "--group", "固定",
                        "--connect-timeout", "0.15"]
            try:
                with self.assertRaises(grasp_run.FailureAbort) as caught:
                    grasp_run.main()
            finally:
                sys.argv = saved_argv
        self.assertEqual(caught.exception.failure_class, "通信")
        self.assertIn("超时", str(caught.exception))
        rows = read_attempts(log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["result"], "失败")
        self.assertEqual(rows[0]["failure"], "通信")


class CycleDurationScopeTests(unittest.TestCase):
    """单次循环耗时 duration_s 不得混入等柜子回连的时间。

    12-22 的 15 行固定组走 grasp_run CLI，duration_s 从 wait_for_connect 之前起表，
    把 smartPAD 启动/accept 的 13-15 s 算进"单次循环"；12-23 随机组会话在连上之后
    才起表（第 20 行 66.0 s）。两组口径不同、与验收「采图到放置完成」也不符。
    """

    def _target_and_log(self, tmp):
        target = Path(tmp) / "target.json"
        log = Path(tmp) / "trials.csv"
        target.write_text(json.dumps({
            "frame_id": "cycle-scope",
            "grasp": {"status": "ok", "xyz_mm": [300.0, 100.0, 650.0]},
            "plan": {"steps": STEPS, "warnings": []},
        }), encoding="utf-8")
        return target, log

    def test_connect_wait_is_excluded_from_success_duration(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target, log = self._target_and_log(tmp.name)

        class FakeRobot:
            def __init__(self):
                self._communication = mock.Mock()

            def shutdown(self):
                pass

        def fake_execute(robot, steps, execute, tool, readback):
            readback.update({"tcp_grasp_mm": [300.0, 100.0, 650.0],
                             "opening_after_close": 55.0})
            return True, ""

        saved_argv = sys.argv
        # 单调时钟读数依次用于：起表(1000.0)、回连完成重置(1017.5)、落账(1050.2)。
        # 正确口径 = 1050.2 - 1017.5 = 32.7 s；若仍从回连前起表会得到 50.2 s。
        with mock.patch.object(grasp_run, "monotonic",
                               side_effect=[1000.0, 1017.5, 1050.2]), \
                mock.patch.object(grasp_run.netwait, "wait_for_connect",
                                  return_value=(FakeRobot(), 17.5)), \
                mock.patch.object(grasp_run, "execute_plan", fake_execute), \
                contextlib.redirect_stdout(io.StringIO()):
            sys.argv = ["grasp_run.py", "--target", str(target),
                        "--log", str(log), "--group", "固定"]
            try:
                grasp_run.main()
            finally:
                sys.argv = saved_argv
        rows = read_attempts(log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["result"], "成功")
        self.assertAlmostEqual(float(rows[0]["duration_s"]), 32.7, places=1)

    def test_post_connect_failure_duration_also_starts_after_connect(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target, log = self._target_and_log(tmp.name)

        class FakeRobot:
            def __init__(self):
                self._communication = mock.Mock()

            def shutdown(self):
                pass

        saved_argv = sys.argv
        # 起表 1000.0、回连完成 1017.5、失败落账 1020.2 → 执行 2.7 s，不是 20.2 s。
        with mock.patch.object(grasp_run, "monotonic",
                               side_effect=[1000.0, 1017.5, 1020.2]), \
                mock.patch.object(grasp_run.netwait, "wait_for_connect",
                                  return_value=(FakeRobot(), 17.5)), \
                mock.patch.object(grasp_run, "execute_plan",
                                  side_effect=TimeoutError("timed out")), \
                contextlib.redirect_stdout(io.StringIO()):
            sys.argv = ["grasp_run.py", "--target", str(target),
                        "--log", str(log), "--group", "固定"]
            try:
                with self.assertRaises(TimeoutError):
                    grasp_run.main()
            finally:
                sys.argv = saved_argv
        rows = read_attempts(log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["failure"], "通信")
        self.assertAlmostEqual(float(rows[0]["duration_s"]), 2.7, places=1)

    def test_connection_timeout_keeps_waited_time_as_duration(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target, log = self._target_and_log(tmp.name)
        saved_argv = sys.argv
        # 回连超时没有执行段可计，duration_s 保留实际等待了多久（13.7 s）。
        with mock.patch.object(grasp_run, "monotonic", side_effect=[1000.0, 1013.7]), \
                mock.patch.object(grasp_run.netwait, "wait_for_connect",
                                  return_value=(None, 13.7)), \
                mock.patch.object(grasp_run, "execute_plan",
                                  side_effect=AssertionError("超时不应执行")), \
                contextlib.redirect_stdout(io.StringIO()):
            sys.argv = ["grasp_run.py", "--target", str(target),
                        "--log", str(log), "--group", "固定"]
            try:
                with self.assertRaises(grasp_run.FailureAbort) as caught:
                    grasp_run.main()
            finally:
                sys.argv = saved_argv
        self.assertEqual(caught.exception.failure_class, "通信")
        rows = read_attempts(log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["failure"], "通信")
        self.assertAlmostEqual(float(rows[0]["duration_s"]), 13.7, places=1)


if __name__ == "__main__":
    unittest.main()
