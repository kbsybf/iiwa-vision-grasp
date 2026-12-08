"""裸端口探针的守卫。

这里钉住的不是"代码能跑"，而是三条会直接影响现场判断的性质：
1. 有人来连，必须记下对端 IP 与首包 —— 否则"有人敲门"这条证据就丢了；
2. 探针一个字都不许往外发 —— 它是判据，不是半个客户端，发东西会改变柜侧行为；
3. 没人来连时只许"缩小范围"，不许直接判定"应用没启动" —— 那是两种原因。
"""
import io
import socket
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "Code" / "robot" / "libiiwa"

sys.path.insert(0, str(ROBOT_DIR))

import knock  # noqa: E402

# TEST-NET-3 (RFC 5737)，文档保留地址，任何机器上都不会是本机地址。
FOREIGN = "203.0.113.7"


def free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


def connect_later(port, payload=b"", talk_first=True, hold=0.0):
    """后台连上去发几个字节，然后读一下看探针有没有回话。"""
    seen = {}

    def client():
        time.sleep(0.15)
        conn = socket.create_connection(("127.0.0.1", port), timeout=3)
        try:
            if payload:
                conn.sendall(payload)
            if not talk_first:
                time.sleep(hold)
            conn.settimeout(3)
            try:
                seen["reply"] = conn.recv(16)
            except OSError as error:
                seen["reply"] = error
        finally:
            conn.close()

    thread = threading.Thread(target=client, daemon=True)
    thread.start()
    return thread, seen


class HexHeadTests(unittest.TestCase):
    def test_bytes_are_shown_in_hex_with_length(self):
        text = knock.hex_head(b"\x01\x00\x00\x00")
        self.assertIn("01 00 00 00", text)
        self.assertIn("4 字节", text)

    def test_empty_payload_is_named_not_blank(self):
        self.assertIn("先不说话", knock.hex_head(b""))

    def test_long_payload_is_truncated(self):
        text = knock.hex_head(b"\xaa" * 40, limit=4)
        self.assertIn("…", text)
        self.assertIn("40 字节", text)


class ServeTests(unittest.TestCase):
    def test_knock_records_peer_and_first_bytes(self):
        port = free_port()
        thread, seen = connect_later(port, b"\x01\x00\x00\x00\x2a")
        lines = []
        events = knock.serve("127.0.0.1", port, timeout=3, peek=2, out=lines.append)
        thread.join(5)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["peer"][0], "127.0.0.1")
        self.assertTrue(events[0]["payload"].startswith(b"\x01\x00\x00\x00\x2a"))
        self.assertTrue(any("敲门" in line for line in lines))

    def test_probe_sends_nothing_back(self):
        port = free_port()
        thread, seen = connect_later(port, b"\x07")
        knock.serve("127.0.0.1", port, timeout=3, peek=1, out=lambda _: None)
        thread.join(5)
        # 探针立刻 close，客户端应当先读到 EOF 而不是任何数据。
        self.assertEqual(seen.get("reply"), b"")

    def test_silent_peer_does_not_hang_the_probe(self):
        port = free_port()
        # 客户端连上后闭嘴 3 s。探针若把 recv 当作无超时的阻塞调用，就会一直等到
        # 对方松手（≈3 s），而死线只有 1 s —— 这个差值就是判据。
        thread, _ = connect_later(port, b"", talk_first=False, hold=3.0)
        started = time.monotonic()
        events = knock.serve("127.0.0.1", port, timeout=1.0, peek=0.3, out=lambda _: None)
        spent = time.monotonic() - started
        thread.join(5)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["payload"], b"")
        self.assertLess(spent, 1.8)

    def test_silence_returns_empty_and_respects_timeout(self):
        port = free_port()
        started = time.monotonic()
        events = knock.serve("127.0.0.1", port, timeout=0.6, out=lambda _: None)
        self.assertEqual(events, [])
        self.assertLess(time.monotonic() - started, 3.0)

    def test_port_is_released_after_timeout(self):
        port = free_port()
        knock.serve("127.0.0.1", port, timeout=0.4, out=lambda _: None)
        # 放不掉端口，下一次 read_iiwa 就会报 PORT_IN_USE，看起来像"上一条还活着"。
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", port))
        finally:
            sock.close()


class VerdictTests(unittest.TestCase):
    def test_knock_verdict_blames_protocol_not_cable(self):
        events = [{"peer": ("192.168.1.100", 51234), "payload": b"", "after": 1.0}]
        text = "\n".join(knock.verdict(events, "192.168.1.182", 12225, 60))
        self.assertIn("192.168.1.100", text)
        self.assertIn("CABINET_HOST", text)
        self.assertIn("协议层", text)

    def test_silence_verdict_keeps_both_causes_open(self):
        text = "\n".join(knock.verdict([], "192.168.1.182", 12225, 60))
        self.assertIn("没启动", text)      # A：应用没跑
        self.assertIn("网络不通", text)    # B：应用在跑但线不通
        self.assertIn("日志面板", text)    # 分流动作，不能只给结论不给下一步


class MainTests(unittest.TestCase):
    def run_main(self, argv):
        buffer = io.StringIO()
        with mock.patch("sys.argv", ["knock.py"] + argv), redirect_stdout(buffer):
            with self.assertRaises(SystemExit) as caught:
                knock.main()
        return caught.exception.code, buffer.getvalue()

    def test_exit_4_when_nobody_knocks(self):
        port = free_port()
        code, out = self.run_main(
            ["--ip", "127.0.0.1", "--port", str(port), "--timeout", "0.6"])
        self.assertEqual(code, 4)
        self.assertIn("没有任何连接尝试", out)

    def test_exit_3_when_address_is_not_local(self):
        code, out = self.run_main(
            ["--ip", FOREIGN, "--port", "12225", "--timeout", "1"])
        self.assertEqual(code, 3)
        self.assertIn("不在这台机器", out)

    def test_zero_timeout_is_refused(self):
        code, out = self.run_main(["--ip", "127.0.0.1", "--timeout", "0"])
        self.assertEqual(code, 2)
        self.assertIn("必须大于 0", out)


if __name__ == "__main__":
    unittest.main()
