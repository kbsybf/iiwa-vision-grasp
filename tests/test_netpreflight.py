"""监听前置自检的守卫。

这几项的用途不是"证明代码能跑"，而是钉住三个曾经误导过排查的判断：
1. PC_IP 不在本机时必须报 no_local_address，而不是让它走到 bind 抛 errno 10049；
2. 端口被占用必须报出来，因为单连接模型下重复启动只会多一个失败进程；
3. 这个模块只能判定，不许变成"顺手改网卡"的工具。
"""
import re
import socket
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "Code" / "robot" / "libiiwa"
READ_IIWA = ROBOT_DIR / "read_iiwa.py"

sys.path.insert(0, str(ROBOT_DIR))

import netpreflight  # noqa: E402

QUAD = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")

# TEST-NET-3 (RFC 5737)，保留给文档用，任何机器上都不会是本机地址。
FOREIGN = "203.0.113.7"


class ProbeTests(unittest.TestCase):
    def test_foreign_address_is_reported_as_not_local(self):
        status, code = netpreflight.probe(FOREIGN, 0)
        self.assertEqual(status, netpreflight.NO_LOCAL_ADDRESS)
        self.assertIn(code, (10049, 99))

    def test_loopback_is_accepted(self):
        # 端口 0 交给系统分配，测试不依赖 12225 是否空闲。
        status, code = netpreflight.probe("127.0.0.1", 0)
        self.assertEqual(status, netpreflight.OK, f"loopback bind 失败 errno={code}")
        self.assertIsNone(code)

    def test_second_listener_on_the_same_port_is_reported(self):
        # libiiwa 会设 SO_REUSEADDR；本检查刻意不设，所以能被占用挡住。
        holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        try:
            port = holder.getsockname()[1]
            status, code = netpreflight.probe("127.0.0.1", port)
        finally:
            holder.close()
        self.assertEqual(status, netpreflight.PORT_IN_USE, f"实际 status={status} errno={code}")


class ExplainTests(unittest.TestCase):
    def test_missing_address_points_at_the_host_not_the_cabinet(self):
        lines = netpreflight.explain("192.168.1.182", 12225,
                                     (netpreflight.NO_LOCAL_ADDRESS, 10049))
        text = "\n".join(lines)
        self.assertIn("192.168.1.182", text)
        self.assertIn("setup_pc_env.ps1", text)
        self.assertIn("netcfg.py", text)
        # 这条最容易被误判：必须明说和柜子无关。
        self.assertIn("无关", text)

    def test_port_in_use_tells_how_to_find_the_owner(self):
        text = "\n".join(netpreflight.explain("127.0.0.1", 12225,
                                             (netpreflight.PORT_IN_USE, 10048)))
        self.assertIn("12225", text)
        self.assertIn("Get-NetTCPConnection", text)

    def test_unknown_error_asks_for_the_raw_line_instead_of_mutating(self):
        text = "\n".join(netpreflight.explain("127.0.0.1", 12225,
                                             (netpreflight.UNKNOWN, 10060)))
        self.assertIn("10060", text)
        self.assertIn("别改网卡配置", text)

    def test_pass_message_does_not_look_like_a_failure(self):
        lines = netpreflight.explain("127.0.0.1", 12225, (netpreflight.OK, None))
        self.assertEqual(len(lines), 1)
        self.assertNotIn("失败", lines[0])
        self.assertIn("通过", lines[0])

    def test_summary_carries_status_and_errno(self):
        self.assertIn("通过", netpreflight.summary((netpreflight.OK, None)))
        failed = netpreflight.summary((netpreflight.NO_LOCAL_ADDRESS, 10049))
        self.assertIn("10049", failed)
        self.assertIn("地址不在本机", failed)


class ReadIiwaWiringTests(unittest.TestCase):
    def test_preflight_blocks_before_any_connection_attempt(self):
        # 这里原本是查源码文本（text.index("robot = LibIiwa(")）。建连方式一改成
        # 交给等待线程(lambda: LibIiwa(...))，文本匹配就误报——判据比被测行为弱。
        # 换成行为判据：自检失败时构造器一次都不许被调用。
        import read_iiwa

        calls = []

        def factory(**kwargs):
            calls.append(kwargs)
            raise AssertionError("前置自检失败时不该尝试建连")

        argv = ["read_iiwa.py", "--ip", FOREIGN, "--port", "0"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(read_iiwa, "LibIiwa", factory):
            with self.assertRaises(SystemExit) as caught:
                read_iiwa.main()
        self.assertEqual(caught.exception.code, 3)
        self.assertEqual(calls, [], "自检失败必须发生在任何建连尝试之前")

    def test_failed_preflight_exits_nonzero(self):
        text = READ_IIWA.read_text(encoding="utf-8")
        self.assertIn("sys.exit(3)", text)


class MainBehaviourTests(unittest.TestCase):
    def test_main_exits_three_when_the_address_is_not_local(self):
        # 只有跑一次 main() 才能证明"自检失败真的会拦住"；只查源码里有没有
        # sys.exit(3) 是弱判据——把条件改成 if False: 那种写法照样能骗过它。
        import read_iiwa
        argv = ["read_iiwa.py", "--ip", FOREIGN, "--port", "0"]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit) as caught:
                read_iiwa.main()
        self.assertEqual(caught.exception.code, 3)


class NoSideEffectsTests(unittest.TestCase):
    def test_preflight_never_mutates_network_configuration(self):
        text = (ROBOT_DIR / "netpreflight.py").read_text(encoding="utf-8")
        for forbidden in ("subprocess", "os.system", "netsh", "New-NetIPAddress",
                          "Remove-NetIPAddress", "route add"):
            self.assertNotIn(forbidden, text, f"netpreflight 不该出现 {forbidden}")

    def test_preflight_carries_no_address_of_its_own(self):
        text = (ROBOT_DIR / "netpreflight.py").read_text(encoding="utf-8")
        self.assertEqual(QUAD.findall(text), [], "地址只能来自 netcfg")


if __name__ == "__main__":
    unittest.main()
