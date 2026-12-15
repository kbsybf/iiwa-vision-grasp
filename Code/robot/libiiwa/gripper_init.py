"""夹爪初始化（命令帧基于协议结构推断，非手册确认）。

仓库内没有夹爪手册。下面的 INITIALIZE 帧是按已验证帧的结构规律推断的：

    查询初始化:  FF FE FD FC 01 08 02 00 00 00 00 00 00 FB
    已初始化回包: FF FE FD FC 01 08 02 00 01 00 00 00 00 FB
    推断初始化帧: FF FE FD FC 01 08 02 01 00 00 00 00 00 FB
                                     ^^ 字节 7 由查询帧的 00 改成动作帧的 01

字节 5 是功能码（08 初始化、06 开度/动作）；字节 7 是 00 查询 / 01 执行。
这与 READ_OPENING → CLOSE/OPEN 的变化规律一致。

因为是推断而非手册确认，程序采用严格闭环：发送后必须查到状态位变为 01
才算成功，否则明确报错，绝不静默继续。

注意：状态查询不能复用 gripper_request——后者会把 INITIALIZED 回包当作
"夹爪抢答的初始化帧"跳过，导致读不到真正的状态。
"""
import argparse
import socket
import sys
from pathlib import Path
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gripper  # noqa: E402
from gripper import (INITIALIZED, NOT_INITIALIZED, QUERY_INITIALIZED,  # noqa: E402
                     gripper_request)

INITIALIZE = bytes.fromhex("FF FE FD FC 01 08 02 01 00 00 00 00 00 FB")
# 2026-12-08 实机首跑：推断帧下发后 5 s 窗口内状态位没变，程序报"帧可能不对"；
# 随后复查状态已是 1。即帧是对的，是窗口短。20 s 是量级估计，实测延迟未量化。
STATUS_TIMEOUT_S = 20.0
# 2026-12-15 实机：状态位变 1 后立刻下发 CLOSE，动作帧无回包（超时）；隔几秒重试
# 则闭合到 0%。夹爪初始化后需要一段稳定时间才接受动作，这里在成功后等待。
SETTLE_S = 2.0


def query_status():
    """查初始化状态：True=已初始化，False=未初始化；异常帧抛错。"""
    with socket.create_connection(gripper.GRIPPER_ADDRESS, timeout=1.5) as connection:
        connection.sendall(QUERY_INITIALIZED)
        reply = gripper.read_frame(connection, monotonic() + 1.5)
    if reply == INITIALIZED:
        return True
    if reply == NOT_INITIALIZED:
        return False
    raise RuntimeError(f"夹爪初始化状态应答异常 {reply.hex(' ')}")


def wait_until_initialized(timeout_s=STATUS_TIMEOUT_S):
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        if query_status():
            return True
        sleep(0.25)
    return False


def initialize(settle_s=None):
    """返回 (是否成功, 说明)。已初始化时不重复下发命令。

    settle_s 是状态位变 1 后的稳定等待；None 取 SETTLE_S，测试可传 0 跳过。
    """
    duration = SETTLE_S if settle_s is None else settle_s

    if query_status():
        return True, "夹爪已处于初始化状态，未发送命令"

    reply = gripper_request(INITIALIZE)
    if reply != INITIALIZE:
        raise RuntimeError(f"初始化命令应答不匹配 {reply.hex(' ')}，请在现场检查")

    if wait_until_initialized(STATUS_TIMEOUT_S):
        if duration > 0:
            sleep(duration)
        return True, f"初始化成功，状态位已变为 1，稳定等待 {duration:g} s"

    # 窗口是诊断阈值，不是判定真值：2026-12-08 实机首跑没赶上 5 s 窗口，
    # 复查时状态位已变 1。到期后再直读一次，避免把"生效慢"报成"帧错"——
    # 后者会把人引去改一个正确的帧。
    if query_status():
        if duration > 0:
            sleep(duration)
        return True, f"初始化成功，但状态位生效超过 {STATUS_TIMEOUT_S:g} s（窗口偏短，不影响结果），稳定等待 {duration:g} s"
    raise RuntimeError(
        "初始化命令已被确认，状态位始终为 0。先跑 gripper_init.py --dry-run 复查状态；"
        "确实是 0 才怀疑推断的命令帧，请查夹爪手册"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只查询状态，不下发初始化命令")
    args = parser.parse_args()

    state = "已初始化" if query_status() else "未初始化"
    print(f"夹爪当前状态：{state}")
    if args.dry_run:
        return
    if input("确认夹口净空后输入 RUN 下发初始化命令: ").strip().upper() != "RUN":
        print("操作已取消。")
        return
    ok, message = initialize()
    print(message)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
