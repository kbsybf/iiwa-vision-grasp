"""Read joint angles and flange pose from the Sunrise LibIiwa application.

首次连柜子的自检入口：除了打印，还要给出 PASS/FAIL。判据在 statecheck.py，
理由是单/双精度不匹配时 libiiwa 不会抛异常，只会给出一组假数。
"""
import argparse
import sys

from libiiwa import LibIiwa
from netcfg import DOUBLE_PRECISION, PC_IP, PC_PORT
from netpreflight import OK, explain, probe
from netwait import peer_address, wait_for_connect
from statecheck import describe, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default=PC_IP, help="Local wired IPv4")
    parser.add_argument("--port", type=int, default=PC_PORT)
    parser.add_argument("--double", action="store_true", default=DOUBLE_PRECISION,
                        help="柜内 LibIiwa 按双精度发状态时才加；默认取 netcfg.DOUBLE_PRECISION")
    parser.add_argument("--timeout", type=float, default=None,
                        help="等回连的秒数；不给则一直等（上游行为）。等不到时退出码 4")
    args = parser.parse_args()

    # 先确认这个地址在本机、端口空闲。不做这一步，bind 失败只会留一句 errno 10049，
    # 现场会把它误判成"柜子没连上"或"程序卡住"。
    result = probe(args.ip, args.port)
    for line in explain(args.ip, args.port, result):
        print(line, flush=True)
    if result[0] != OK:
        sys.exit(3)

    timeout = args.timeout if args.timeout and args.timeout > 0 else None
    span = "直到柜子回连" if timeout is None else f"最多 {timeout:g} s"
    print(f"等待柜内 LibIiwa 回连：{args.ip}:{args.port}（{span}）", flush=True)
    print("启动顺序：PC 先起、smartPAD 后启——柜子是主动回连的一方。", flush=True)

    # accept() 不可中断且无超时，所以建连放到后台线程，主线程报时并可超时收手。
    # 这样"在等"和"卡死"在现场能分开，也避免人反复重启脚本而不去查线。
    robot, elapsed = wait_for_connect(
        lambda: LibIiwa(ip=args.ip, port=args.port, double_precision=args.double),
        timeout=timeout)

    if robot is None:
        print(f"\n{elapsed:.0f} s 内没有收到回连。这不是代码故障，按顺序查：", flush=True)
        print(f"  ① 柜内 LibIiwa 应用是否已 RUN（应用栏）；其参数页应为"
              f" Controller: {args.ip} / Port: {args.port}", flush=True)
        print("  ② 网线是否插在柜子的 KLI 口（丝印 KLI 或 X66），不是 Service/诊断口", flush=True)
        print("  ③ 柜子与 PC 是否同网段：ARP 表里能否看到柜子的 MAC", flush=True)
        print("三条都正确仍等不到：去掉 --timeout 再跑（会一直等），"
              "然后在 smartPAD 上手动启动 LibIiwa，看是否立刻连上。", flush=True)
        sys.exit(4)

    print(f"已连上，用时 {elapsed:.1f} s。", flush=True)
    peer = peer_address(robot)
    if peer:
        print(f"对端 {peer[0]}:{peer[1]} —— 这串 IP 就是柜子在 KLI 口的地址，"
              f"可回填 netcfg.CABINET_HOST。", flush=True)
    try:
        state = robot.get_state(refresh=True)
        for line in describe(state):
            print(line)
        found = problems(state)
        if found:
            print("\nFAIL 状态自检未通过：")
            for item in found:
                print(f"  - {item}")
            print("\n处理顺序：① 确认柜内 LibIiwa 应用已 RUN；② 确认它发的是单精度"
                  "（否则加 --double 重跑）；③ 两者都对仍 FAIL，把上面原值发我。")
            sys.exit(2)
        print("\nPASS 状态自检通过：七轴角在限位内，法兰位置在伸展范围内，"
              "姿态按弧度解析。可以继续 D1 的下一步。")
    finally:
        # 单连接、无重连：不关掉，下一次运行就得去 smartPAD 重启应用。
        # 上游 close() 在从未 accept 成功时会抛 AttributeError，这里不当失败。
        try:
            robot.shutdown()
        except Exception as error:  # noqa: BLE001 - 清理阶段的异常不覆盖自检结论
            print(f"关闭连接时忽略：{error}")


if __name__ == "__main__":
    main()
