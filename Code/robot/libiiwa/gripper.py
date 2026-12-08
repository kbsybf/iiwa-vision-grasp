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


def set_and_verify_opening(command, before_write=None):
    target = command[OPENING_INDEX]
    if gripper_request(command, before_write=before_write) != command:
        raise RuntimeError("夹爪动作指令已发送，应答未确认，请在现场检查")
    deadline = monotonic() + 5
    while monotonic() < deadline:
        if opening_percent() == target:
            return target
        sleep(0.25)
    raise RuntimeError(f"夹爪已应答动作指令，未确认开度达到 {target}%")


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
