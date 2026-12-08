"""Read joint angles and flange pose from the Sunrise LibIiwa application.

首次连柜子的自检入口：除了打印，还要给出 PASS/FAIL。判据在 statecheck.py，
理由是单/双精度不匹配时 libiiwa 不会抛异常，只会给出一组假数。
"""
import argparse
import sys

from libiiwa import LibIiwa
from netcfg import PC_IP, PC_PORT
from netpreflight import OK, explain, probe
from statecheck import describe, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default=PC_IP, help="Local wired IPv4")
    parser.add_argument("--port", type=int, default=PC_PORT)
    parser.add_argument("--double", action="store_true",
                        help="柜内 LibIiwa 按双精度发状态时才加；默认单精度")
    args = parser.parse_args()

    # 先确认这个地址在本机、端口空闲。不做这一步，bind 失败只会留一句 errno 10049，
    # 现场会把它误判成"柜子没连上"或"程序卡住"。
    result = probe(args.ip, args.port)
    for line in explain(args.ip, args.port, result):
        print(line, flush=True)
    if result[0] != OK:
        sys.exit(3)

    print(f"Waiting for Sunrise LibIiwa at {args.ip}:{args.port} ...", flush=True)
    print("注意：accept() 没有超时，这一步会一直等柜内应用回连。", flush=True)
    robot = LibIiwa(ip=args.ip, port=args.port, double_precision=args.double)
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
