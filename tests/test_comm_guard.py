"""精确 TCP 帧收发封装（comm_guard）的离线测试。

使用本地 socketpair 真实 TCP/流式字节通道，无需机器人：
  - 单精度 152 字节状态帧被拆成多段 TCP 分片到达时能正确拼齐，不再抛 struct.error；
  - 缓冲区连续积压两帧时，单精度只读 152 字节，不会越界读入下一帧导致解包失败；
  - 对端关闭（0 字节或半帧 EOF）明确抛 ConnectionResetError，且被 grasp_run 归为「通信」；
  - 双精度 304 字节模式按 304 字节精确收发；
  - 对 mock / 无连接实例安全跳过，不影响现有单测。
"""
import socket
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))

import comm_guard  # noqa: E402
import grasp_run  # noqa: E402
from libiiwa import LibIiwaCommunication  # noqa: E402


class FakeRobotHolder:
    def __init__(self, comm):
        self._communication = comm


def make_loopback_pair():
    """Windows 下 socket.socketpair() 走 AF_INET loopback，支持真实 TCP 拆包与 EOF。"""
    return socket.socketpair()


def make_comm(conn, double_precision=False):
    comm = LibIiwaCommunication(double_precision=double_precision, run_without_communication=False)
    comm._connection = conn
    return comm


class ExactFramingTests(unittest.TestCase):
    def test_fragmented_float32_packet_is_reassembled(self):
        client, server = make_loopback_pair()
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        comm = make_comm(server, double_precision=False)
        self.assertTrue(comm_guard.install_exact_framing(FakeRobotHolder(comm)))

        expected = [1.0] + [float(i) for i in range(1, 34)] + [-10.0, 0.0, 1.0, 0.0]
        raw = struct.pack("!38f", *expected)
        self.assertEqual(len(raw), 152)

        def send_in_chunks():
            for start, end in ((0, 40), (40, 100), (100, 152)):
                client.sendall(raw[start:end])
                time.sleep(0.01)

        thread = threading.Thread(target=send_in_chunks)
        thread.start()
        got = comm._recv()
        thread.join()
        self.assertEqual(len(got), 38)
        self.assertAlmostEqual(got[0], 1.0, places=5)
        self.assertAlmostEqual(got[34], -10.0, places=5)
        self.assertAlmostEqual(got[36], 1.0, places=5)

    def test_back_to_back_float32_packets_do_not_overread(self):
        client, server = make_loopback_pair()
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        comm = make_comm(server, double_precision=False)
        self.assertTrue(comm_guard.install_exact_framing(FakeRobotHolder(comm)))

        frame1 = struct.pack("!38f", *([1.0] + [1.5] * 33 + [-10.0, 0.0, 1.0, 0.0]))
        frame2 = struct.pack("!38f", *([1.0] + [2.5] * 33 + [-10.0, 0.0, 1.0, 1.0]))
        # 一次性写入 304 字节：旧 recv(304) 会全部吞掉并因长度不等于 152 崩掉
        client.sendall(frame1 + frame2)

        got1 = comm._recv()
        got2 = comm._recv()
        self.assertAlmostEqual(got1[1], 1.5, places=5)
        self.assertAlmostEqual(got2[1], 2.5, places=5)
        self.assertAlmostEqual(got2[37], 1.0, places=5)

    def test_double_precision_uses_304_bytes(self):
        client, server = make_loopback_pair()
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        comm = make_comm(server, double_precision=True)
        self.assertTrue(comm_guard.install_exact_framing(FakeRobotHolder(comm)))

        raw = struct.pack("!38d", *([1.0] + [3.25] * 33 + [-10.0, 0.0, 1.0, 0.0]))
        self.assertEqual(len(raw), 304)
        client.sendall(raw[:120])
        threading.Timer(0.01, lambda: client.sendall(raw[120:])).start()

        got = comm._recv()
        self.assertAlmostEqual(got[1], 3.25, places=9)

    def test_eof_raises_connection_reset_and_classifies_as_communication(self):
        client, server = make_loopback_pair()
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        comm = make_comm(server, double_precision=False)
        self.assertTrue(comm_guard.install_exact_framing(FakeRobotHolder(comm)))

        client.sendall(b"\x00" * 16)
        client.close()
        with self.assertRaises(ConnectionResetError) as caught:
            comm._recv()
        self.assertIn("16/152", str(caught.exception))
        self.assertEqual(grasp_run.failure_class(caught.exception), "通信")

    def test_send_uses_sendall_and_packs_exact_command(self):
        client, server = make_loopback_pair()
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        comm = make_comm(server, double_precision=False)
        self.assertTrue(comm_guard.install_exact_framing(FakeRobotHolder(comm)))

        cmd = [103, 100.0, 200.0, 300.0, 0.0, 0.0, 3.14, 0.0]
        comm._send(cmd)
        received = comm_guard.recv_exact(client, 32)
        unpacked = struct.unpack("!8f", received)
        self.assertAlmostEqual(unpacked[0], 103.0, places=5)
        self.assertAlmostEqual(unpacked[3], 300.0, places=5)

    def test_mock_or_offline_comm_is_safely_skipped(self):
        dummy = FakeRobotHolder(mock.Mock())
        self.assertFalse(comm_guard.install_exact_framing(dummy))
        offline = LibIiwaCommunication(run_without_communication=True)
        self.assertFalse(comm_guard.install_exact_framing(FakeRobotHolder(offline)))


if __name__ == "__main__":
    unittest.main()
