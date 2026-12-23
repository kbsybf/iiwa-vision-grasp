"""精确 TCP 帧收发封装，不修改上游钉死版本的 libiiwa.py。

为什么需要它
------------
上游 `libiiwa.py`（@ a17a491）的 `LibIiwaCommunication._recv()` 只调用一次
`self._connection.recv(self.STATE_LENGTH * 8)`（固定请求 304 字节），然后立刻
`struct.unpack('!' + _data_type * 38, data)`。单精度模式每帧实际是 38×4 = 152 字节：

1. TCP 是字节流而非消息边界：152 字节若被拆成两段到达，单次 `recv` 返回不足 152 字节，
   `struct.unpack` 直接抛 `struct.error: unpack requires a buffer of 152 bytes`。
2. 对端关闭连接（EOF）时 `recv` 返回 `b""`（0 字节），同样被误报成 `struct.error`，
   掩盖了真正的断连原因（12-23 随机连续会话试次 #18 实测命中）。
3. 连续缓冲两帧时，单精度下 `recv(304)` 会把下一帧一起读出来，导致超过 152 字节而解包失败。
4. `_send()` 使用 `send()` 而非 `sendall()`，理论上存在部分发送风险。

本模块在不改动 `libiiwa.py` 源码的前提下，把已连接实例的 `_recv` / `_send` 替换为
按精确帧长循环收发的实现：拆包自动拼齐、单精度绝不越界多读、对端关闭明确抛
`ConnectionResetError`（归入 `grasp_run.COMMUNICATION_ERRORS` → 失败类别「通信」）。
"""
import struct


def recv_exact(conn, expected_bytes):
    """从流式 socket 精确读满 expected_bytes 字节；遇 EOF 抛 ConnectionResetError。"""
    chunks = []
    received = 0
    while received < expected_bytes:
        chunk = conn.recv(expected_bytes - received)
        if not chunk:
            raise ConnectionResetError(
                f"对端已关闭连接（状态帧仅收到 {received}/{expected_bytes} 字节）")
        chunks.append(chunk)
        received += len(chunk)
    return b"".join(chunks)


def install_exact_framing(robot):
    """为已连接的 LibIiwa 实例安装精确帧长收发。

    对 mock 对象或 run_without_communication 模式安全跳过，返回是否成功安装。
    """
    comm = getattr(robot, "_communication", None)
    if comm is None or getattr(comm, "_run_without_communication", False):
        return False
    conn = getattr(comm, "_connection", None)
    if conn is None or not (hasattr(conn, "recv") and hasattr(conn, "sendall")):
        return False
    state_length = getattr(comm, "STATE_LENGTH", None)
    command_length = getattr(comm, "COMMAND_LENGTH", None)
    data_type = getattr(comm, "_data_type", None)
    if not (isinstance(state_length, int) and isinstance(command_length, int)
            and data_type in ("f", "d")):
        return False

    state_fmt = "!" + data_type * state_length
    state_bytes = struct.calcsize(state_fmt)
    command_fmt = f"!{command_length}{data_type}"

    def _send_exact(command):
        if comm._run_without_communication:
            return
        data = struct.pack(command_fmt, *command)
        comm._connection.sendall(data)

    def _recv_exact():
        if comm._run_without_communication:
            return [1, -10] + [0] * (comm.STATE_LENGTH - 2)
        data = recv_exact(comm._connection, state_bytes)
        return struct.unpack(state_fmt, data)

    comm._send = _send_exact
    comm._recv = _recv_exact
    return True
