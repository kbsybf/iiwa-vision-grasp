"""夹爪协议闸门：只放宽初始化标志位 0，其余异常帧与动作确认仍须拦住。"""
import io
import socket
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "Code" / "robot" / "libiiwa"
sys.path.insert(0, str(ROBOT_DIR))

import gripper  # noqa: E402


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


def reply_to(command, value=None):
    """按命令帧回一帧：开度查询用 value 填开度字节，动作帧原样回。"""
    frame = bytearray(command)
    if value is not None:
        frame[gripper.OPENING_INDEX] = value
    return bytes(frame)


def serve(frames):
    connection = FakeConnection(frames)
    return mock.patch.object(socket, "create_connection", return_value=connection), connection


class GripperGateTests(unittest.TestCase):
    def test_zero_initialization_flag_warns_but_allows_read(self):
        patches, _ = serve([gripper.NOT_INITIALIZED, reply_to(gripper.READ_OPENING, 100)])
        out = io.StringIO()
        with patches, redirect_stdout(out):
            value = gripper.opening_percent()
        self.assertEqual(value, 100)
        self.assertIn("初始化标志位为 0", out.getvalue())

    def test_normal_initialization_flag_does_not_warn(self):
        patches, _ = serve([gripper.INITIALIZED, reply_to(gripper.READ_OPENING, 42)])
        out = io.StringIO()
        with patches, redirect_stdout(out):
            value = gripper.opening_percent()
        self.assertEqual(value, 42)
        self.assertEqual(out.getvalue(), "")

    def test_malformed_initialization_reply_still_rejected(self):
        bad = bytes.fromhex("FF FE FD FC 01 08 02 00 00 02 00 00 00 FB")
        patches, _ = serve([bad, reply_to(gripper.READ_OPENING, 100)])
        with patches, self.assertRaises(RuntimeError):
            gripper.opening_percent()

    def test_abnormal_opening_reply_still_rejected(self):
        bad = bytes.fromhex("FF FE FD FC 01 06 02 00 00 64 00 00 01 FB")
        patches, _ = serve([gripper.NOT_INITIALIZED, bad])
        with patches, self.assertRaises(RuntimeError):
            gripper.opening_percent()

    def test_opening_above_100_still_rejected(self):
        patches, _ = serve([gripper.NOT_INITIALIZED, reply_to(gripper.READ_OPENING, 101)])
        with patches, self.assertRaises(RuntimeError):
            gripper.opening_percent()

    def test_action_reply_mismatch_still_rejected(self):
        patches, _ = serve([gripper.NOT_INITIALIZED, reply_to(gripper.CLOSE)])
        with patches, self.assertRaises(RuntimeError):
            gripper.set_and_verify_opening(gripper.OPEN)

    def test_initialization_query_precedes_command(self):
        patches, connection = serve([
            gripper.NOT_INITIALIZED,
            reply_to(gripper.READ_OPENING, 100),
        ])
        with patches:
            gripper.opening_percent()
        self.assertEqual(connection.sent, [gripper.QUERY_INITIALIZED, gripper.READ_OPENING])

    def test_stable_off_baseline_opening_counts_as_grasped(self):
        # 每次 opening_percent/gripper_request 都先查询初始化位再读开度，
        # 故每个逻辑步骤消耗 [INITIALIZED, 数据帧] 两帧。
        frames = [
            gripper.INITIALIZED, reply_to(gripper.READ_OPENING, 100),   # 基线读取
            gripper.INITIALIZED, reply_to(gripper.CLOSE),               # 动作应答
        ]
        for _ in range(3):                                              # 连续稳定非基线 36%
            frames += [gripper.INITIALIZED, reply_to(gripper.READ_OPENING, 36)]
        patches, _ = serve(frames)
        with patches:
            value = gripper.set_and_verify_opening(gripper.CLOSE, timeout_s=2)
        self.assertEqual(value, 36)

    def test_baseline_reading_never_counts_as_grasped(self):
        frames = [
            gripper.INITIALIZED, reply_to(gripper.READ_OPENING, 100),   # 基线
            gripper.INITIALIZED, reply_to(gripper.CLOSE),               # 动作应答
        ]
        for _ in range(20):                                             # 始终等于基线 100
            frames += [gripper.INITIALIZED, reply_to(gripper.READ_OPENING, 100)]
        patches, _ = serve(frames)
        with patches, self.assertRaises(RuntimeError):
            gripper.set_and_verify_opening(gripper.CLOSE, timeout_s=1)


if __name__ == "__main__":
    unittest.main()
