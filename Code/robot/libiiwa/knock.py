"""裸端口探针：柜内的 LibIiwa 到底有没有来敲门。

read_iiwa.py 已经让"在等"变得可见，但它把两件事捆在一起：进程在等、柜子没来。
而"柜子没来"本身有两种完全不同的原因——

  A) 柜侧 LibIiwa 应用没部署 / 没启动；
  B) 应用在跑，但柜子到 PC 这一段网络不通。

在 PC 这一侧，能分开它们的判据只有一个：**有没有 TCP 连接尝试到达过 12225**。
本工具就是那个判据，而且刻意比 libiiwa 更早一层：只 accept、读首包若干字节、
立刻关闭；不解析协议、不握手、不回包。好处是当 libiiwa 因为 API 版本不匹配
抛出一句含糊的异常时，这一层仍然能说"有人敲门了，来自 192.168.1.x，首包 8 字节"。

用法（与 read_iiwa 互斥，两者都占 12225）：

    python knock.py --timeout 60

然后在 smartPAD 上把 LibIiwa 应用「停止 → 启动」，盯着终端。

判读：

  * 出现「第 N 次敲门」→ 网络通、应用在跑。问题在协议层（端口 / API_VERSION / 单双精度）。
  * 全程零敲门         → 应用没启动，或这一段网络不通。靠柜侧日志面板分流，见 verdict()。

两点现场提醒：
  1. 单连接模型下探针会占住端口，判完必须停掉再跑 read_iiwa，否则 read_iiwa 报
     PORT_IN_USE —— 这是设计如此，不是故障。
  2. 探针关闭连接时柜侧会记一条连接中断，属正常。它不是正式连接，别拿它判数据。
"""
import argparse
import socket
import sys
import time

from netcfg import PC_IP, PC_PORT
from netpreflight import OK, explain, probe

DEFAULT_PEEK = 3.0
HEAD_BYTES = 64


def hex_head(payload, limit=24):
    """首包的十六进制摘要。柜侧若先说话，这串字节就是它的 API 版本握手。"""
    if not payload:
        return "对方先不说话（等上位机先发）"
    head = " ".join(f"{b:02x}" for b in payload[:limit])
    if len(payload) > limit:
        head += " …"
    return f"{head}（共 {len(payload)} 字节）"


def serve(ip, port, timeout=60.0, peek=DEFAULT_PEEK, out=print):
    """绑定并等连接；每条连接记一条事件，到点或出错就返回已收集的事件列表。

    :param peek: accept 之后最多等多少秒读首包。柜侧若先不说话，不能把探针卡在 recv 上。
    :return: [{"peer": (ip, port), "payload": bytes, "after": 秒}]
    """
    events = []
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        # 与 netpreflight 一致：不设 SO_REUSEADDR，端口被别人占住就必须暴露出来。
        sock.bind((ip, port))
        sock.listen(1)
        started = time.monotonic()
        deadline = started + max(timeout, 0.0)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            sock.settimeout(remaining)
            try:
                conn, peer = sock.accept()
            except socket.timeout:
                break
            except OSError as error:
                out(f"  接受连接时出错，停止等待：{error}")
                break
            try:
                payload = b""
                if peek > 0:
                    conn.settimeout(peek)
                    try:
                        payload = conn.recv(HEAD_BYTES)
                    except (socket.timeout, OSError):
                        payload = b""
            finally:
                conn.close()
            after = time.monotonic() - started
            events.append({"peer": peer, "payload": payload, "after": after})
            out(f"  第 {len(events)} 次敲门：来自 {peer[0]}:{peer[1]}"
                f"（已等 {after:.1f} s）；首包 {hex_head(payload)}")
    finally:
        sock.close()
    return events


def verdict(events, ip, port, timeout=0.0):
    """把事件列表翻成结论 + 下一步。没有连接时不许下结论，只许缩小范围。"""
    if events:
        peer = events[0]["peer"][0]
        return [
            f"结论：{len(events)} 次连接尝试到达 {ip}:{port}，最早来自 {peer}。",
            "→ 网络这一段是通的，柜侧 LibIiwa 也在跑（连接是它主动发起的）。",
            "→ 问题在协议层，不在线：按顺序查端口号、柜侧 API_VERSION 是否与 libiiwa.py "
            "一致、单双精度是否两端相同。",
            f"→ 顺手把 netcfg.CABINET_HOST 从 None 改成 \"{peer}\"，这是柜子在 KLI 口的"
            "真实地址（由它自己发起连接时暴露，比 ARP 扫描可靠）。",
            "→ 然后停掉本探针，跑 read_iiwa.py 做正式连接与状态自检。",
        ]

    return [
        f"结论：{timeout:g} s 内没有任何连接尝试到达 {ip}:{port}。",
        "→ 这还不是结论，只是把范围收敛到两种原因，必须靠柜侧分流：",
        "  A) 应用没部署 / 没启动：smartPAD 应用栏里找不到 LibIiwa，或找到但状态是"
        "「已停止」；日志面板里一条相关告警都没有。",
        "  B) 应用在跑但网络不通：日志面板有「连接 "
        f"{ip} 失败 / 超时」这类行（柜侧 Log to SmartPad = Warning，失败会写），"
        "PC 侧 ARP 也看不到对端。",
        "→ 判据顺序：① 看日志面板有没有连接失败行；② 看应用栏里有没有 LibIiwa 及其状态；"
        "③ 两者都在仍零敲门，才去查线序、换网口、核对 KLI 地址段。",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default=PC_IP, help="本机有线 IPv4，默认取 netcfg.PC_IP")
    parser.add_argument("--port", type=int, default=PC_PORT)
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="等多久（秒），默认 60。零敲门时退出码 4")
    parser.add_argument("--peek", type=float, default=DEFAULT_PEEK,
                        help="accept 后读首包最多等几秒，默认 3")
    args = parser.parse_args(argv)

    if args.timeout <= 0:
        print("--timeout 必须大于 0。零秒探针什么也证明不了，只会给一个假的『没人敲门』。")
        sys.exit(2)

    result = probe(args.ip, args.port)
    for line in explain(args.ip, args.port, result):
        print(line, flush=True)
    if result[0] != OK:
        sys.exit(3)

    print(f"裸探针监听 {args.ip}:{args.port}，最多等 {args.timeout:g} s。"
          "只 accept，不握手、不回包。", flush=True)
    print("现在去 smartPAD：把 LibIiwa 应用「停止 → 启动」，盯这一行下面。", flush=True)

    events = serve(args.ip, args.port, timeout=args.timeout, peek=args.peek)
    print()
    for line in verdict(events, args.ip, args.port, args.timeout):
        print(line)
    # 0 = 有人敲门；4 = 零敲门（与 read_iiwa 的"等不到"同码，脚本可以同一条分支处理）。
    sys.exit(0 if events else 4)


if __name__ == "__main__":
    main()
