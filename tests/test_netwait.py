"""等待柜子回连时的可观测性与超时行为。

这类封装最容易被写成"看起来对"的样子：直接在 accept 前面 print 一句，
测试也能过，但现场仍是一片安静。所以这里的判据全部是行为级的——
真的跑一次，看它有没有在等的时候说话、超时后有没有收手并给出下一步。
"""
import contextlib
import io
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "Code" / "robot" / "libiiwa"
sys.path.insert(0, str(ROBOT_DIR))

import netwait  # noqa: E402
import read_iiwa  # noqa: E402


def good_state():
    return {
        "joint_position": [0.0, -0.30, 0.0, -1.90, 0.0, 1.50, 0.0],
        "cartesian_position": [0.50, 0.10, 0.30],
        "cartesian_orientation": [0.0, 1.50, 0.0],
    }


class FakeConnection:
    def getpeername(self):
        return ("192.168.1.100", 54321)


class FakeCommunication:
    _connection = FakeConnection()


class FastRobot:
    """立即"连上"的假机器人，带可读的对端地址。"""

    _communication = FakeCommunication()

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def get_state(self, refresh=False):
        return good_state()

    def shutdown(self):
        pass


class WaitTests(unittest.TestCase):
    def test_fast_connect_returns_robot_without_heartbeat(self):
        lines = []
        robot, elapsed = netwait.wait_for_connect(
            FastRobot, timeout=5, beat=1, out=lines.append)
        self.assertIsInstance(robot, FastRobot)
        self.assertLess(elapsed, 1.0)
        self.assertEqual(lines, [], "连上很快时不该打等待中的噪音")

    def test_timeout_returns_none_and_says_it_is_still_waiting(self):
        # 这条是核心：等的时候必须出声，否则现场分不清"在等"和"死了"。
        def slow():
            time.sleep(0.6)
            return FastRobot()

        lines = []
        robot, elapsed = netwait.wait_for_connect(
            slow, timeout=0.25, beat=0.05, out=lines.append)
        self.assertIsNone(robot)
        self.assertGreaterEqual(elapsed, 0.2)
        self.assertTrue(lines, "超时前必须至少打过一次等待提示")
        self.assertTrue(any("仍在等待" in line for line in lines), lines)
        self.assertTrue(any("s" in line for line in lines), "提示里要有已等待秒数")

    def test_factory_error_is_not_swallowed(self):
        def boom():
            raise OSError("端口被占用")

        with self.assertRaises(OSError):
            netwait.wait_for_connect(boom, timeout=5, beat=1)

    def test_without_timeout_still_returns_when_connected(self):
        # 默认路径（不传 --timeout）不能因为引入超时而改变行为。
        robot, _ = netwait.wait_for_connect(FastRobot, timeout=None, beat=1)
        self.assertIsInstance(robot, FastRobot)

    def test_peer_address_is_read_from_connection(self):
        self.assertEqual(netwait.peer_address(FastRobot())[0], "192.168.1.100")

    def test_peer_address_is_optional(self):
        class Naked:
            pass

        self.assertIsNone(netwait.peer_address(Naked()))


class MainTimeoutTests(unittest.TestCase):
    # 与 test_statecheck 同一处耦合：main() 会先 bind 再等回连，默认地址取自
    # netcfg.PC_IP。等待行为不该由"这台机器在不在机器人网段"决定，所以固定用
    # 回环 + 端口 0；错误地址能不能被前置自检拦住，由 test_netpreflight 负责。
    LOOPBACK_ARGS = ("--ip", "127.0.0.1", "--port", "0")

    def run_main(self, robot_factory, argv=("--timeout", "0.2")):
        original = read_iiwa.LibIiwa
        read_iiwa.LibIiwa = robot_factory
        buffer = io.StringIO()
        saved = sys.argv
        sys.argv = ["read_iiwa.py", *self.LOOPBACK_ARGS, *argv]
        code = None
        try:
            with contextlib.redirect_stdout(buffer):
                read_iiwa.main()
        except SystemExit as exit_error:
            code = exit_error.code
        finally:
            sys.argv = saved
            read_iiwa.LibIiwa = original
        return code, buffer.getvalue()

    def test_timeout_exits_with_4_and_gives_next_steps(self):
        def slow(**kwargs):
            time.sleep(0.6)
            return FastRobot(**kwargs)

        code, output = self.run_main(slow)
        self.assertEqual(code, 4)
        self.assertIn("没有收到回连", output)
        self.assertIn("KLI", output)
        self.assertNotIn("PASS", output)

    def test_timeout_message_does_not_blame_the_code(self):
        def slow(**kwargs):
            time.sleep(0.6)
            return FastRobot(**kwargs)

        _, output = self.run_main(slow)
        self.assertIn("不是代码故障", output)

    def test_connected_run_reports_peer_address(self):
        code, output = self.run_main(FastRobot, argv=("--timeout", "5"))
        self.assertIsNone(code)
        self.assertIn("PASS", output)
        self.assertIn("192.168.1.100", output)

    def test_wait_behaviour_does_not_depend_on_the_local_nic(self):
        # 改了本机的监听地址，等待逻辑的结论必须不变。
        # 2026-12-11 之前这里漏了：run_main 用默认 --ip，前置自检 bind 失败退出 3，
        # 三个用例恒红，且与"等待/超时有没有实现对"完全无关。
        from unittest import mock

        with mock.patch.object(read_iiwa, "PC_IP", "203.0.113.7"):
            code, output = self.run_main(FastRobot, argv=("--timeout", "5"))
        self.assertIsNone(code)
        self.assertIn("PASS", output)


if __name__ == "__main__":
    unittest.main()
