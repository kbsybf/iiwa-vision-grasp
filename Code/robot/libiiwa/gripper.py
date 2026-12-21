"""Read and command the Ethernet gripper using its 14-byte protocol."""

import argparse
import socket
from time import monotonic, sleep

from netcfg import GRIPPER_ADDRESS

QUERY_INITIALIZED = bytes.fromhex("FF FE FD FC 01 08 02 00 00 00 00 00 00 FB")
INITIALIZED = bytes.fromhex("FF FE FD FC 01 08 02 00 00 01 00 00 00 FB")
NOT_INITIALIZED = bytes.fromhex("FF FE FD FC 01 08 02 00 00 00 00 00 00 FB")
READ_OPENING = bytes.fromhex("FF FE FD FC 01 06 02 00 00 00 00 00 00 FB")
CLOSE = bytes.fromhex("FF FE FD FC 01 06 02 01 00 00 00 00 00 FB")
OPEN = bytes.fromhex("FF FE FD FC 01 06 02 01 00 64 00 00 00 FB")
OPENING_INDEX = 9


def read_frame(connection, deadline):
    data = bytearray()
    while len(data) < len(INITIALIZED):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("等待夹爪应答超时")
        connection.settimeout(remaining)
        chunk = connection.recv(len(INITIALIZED) - len(data))
        if not chunk:
            raise ConnectionError("夹爪应答不完整")
        data.extend(chunk)
    return bytes(data)


def gripper_request(command, before_write=None):
    with socket.create_connection(GRIPPER_ADDRESS, timeout=1.5) as connection:
        connection.sendall(QUERY_INITIALIZED)
        initialization = read_frame(connection, monotonic() + 1.5)
        if initialization not in (INITIALIZED, NOT_INITIALIZED):
            raise RuntimeError(f"夹爪初始化应答异常 {initialization.hex(' ')}")
        if initialization == NOT_INITIALIZED:
            print("警告：夹爪初始化标志位为 0，按现场授权继续；动作结果以开度回读为准")

        if before_write is not None:
            before_write()
        connection.settimeout(1.5)
        try:
            connection.sendall(command)
            deadline = monotonic() + 1.5
            reply = read_frame(connection, deadline)
            while reply == INITIALIZED:
                reply = read_frame(connection, deadline)
        except OSError as error:
            if command in (OPEN, CLOSE):
                raise RuntimeError("夹爪动作状态未知，请在现场检查") from error
            raise
        return reply


def opening_percent():
    reply = gripper_request(READ_OPENING)
    value = reply[OPENING_INDEX]
    if value > 100 or reply[:OPENING_INDEX] + b"\0" + reply[OPENING_INDEX + 1:] != READ_OPENING:
        raise RuntimeError(f"夹爪开度应答异常 {reply.hex(' ')}")
    return value


def set_and_verify_opening(command, before_write=None, timeout_s=6.0, settle_samples=3):
    """发动作帧并确认到位。

    闭合到位有两种：空夹一路收到 target%，或指间有物体时夹爪停在一个稳定的
    中间开度（夹住）。仅当开度等于指令前基线时不算稳定——那只是机械动作还没起来，
    若据此判成功，空夹会被当成夹住。窗口要求连续 settle_samples 次相同且非基线。
    """
    target = command[OPENING_INDEX]
    before = opening_percent()
    if gripper_request(command, before_write=before_write) != command:
        raise RuntimeError("夹爪动作指令已发送，应答未确认，请在现场检查")
    deadline = monotonic() + timeout_s
    window = []
    while monotonic() < deadline:
        value = opening_percent()
        if value == target:
            return value
        if value == before:
            window.clear()          # 回到基线 = 没动或已退回，不算夹住
        else:
            window.append(value)
            if (len(window) >= settle_samples
                    and len(set(window[-settle_samples:])) == 1):
                return value        # 非基线稳定开度 = 夹住物体
        sleep(0.25)
    raise RuntimeError(
        f"夹爪 {timeout_s:g} 秒内既未到 {target}%，也未在非基线开度上稳定"
        f"（指令前 {before}%）")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "open", "close"))
    args = parser.parse_args()
    current = opening_percent()
    print(f"当前夹爪开度 {current}%")
    if args.action == "status":
        return
    target = OPEN if args.action == "open" else CLOSE
    if input("确认夹口净空及工件放置条件后输入 RUN: ").strip().upper() != "RUN":
        print("操作已取消。")
        return
    print(f"夹爪回读开度 {set_and_verify_opening(target)}%")


if __name__ == "__main__":
    main()
