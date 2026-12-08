"""等待柜内 LibIiwa 回连时的可观测性封装。

两条背景都来自上游实现（libiiwa.py @ a17a491），不是推测：

1. `LibIiwaCommunication.init()` 里的 `accept()` 没有超时。柜子不来连时进程会
   永久阻塞，终端一片安静——与"卡死""崩了"在现场无法区分，于是人会把时间花在
   重启脚本上，而不是查线。
2. `accept()` 成功后上游会打印 `[INFO] Connection from <ip>:<port>`，那串 IP 就是
   柜子在 KLI 口的真实地址。所以柜子地址不需要靠 ARP 扫描去猜：连上的第一行就有。

本模块只负责"看得见的等待 + 可选超时 + 把对端地址捞出来"：
不 bind、不 accept、不产生任何网络流量，连接仍由 libiiwa 自己建立，
因此单连接 / 无重连的约束不受影响。
"""
import threading
import time


def wait_for_connect(factory, timeout=None, beat=10.0, out=print):
    """在后台线程里建立连接，主线程按 beat 秒报一次已等待时长。

    `accept()` 不可中断，所以只能把建连放到后台线程，主线程负责报时与超时判定。

    :param factory: 无参可调用对象，返回已连上的客户端（通常是 lambda: LibIiwa(...)）
    :param timeout: 最多等多少秒；None 表示一直等（与上游行为一致）
    :param beat: 报时间隔（秒）
    :param out: 输出函数，测试可注入

    :return: (robot 或 None, 实际耗时秒数)；超时返回 (None, elapsed)
    :raises: factory 抛出的异常原样上抛（例如端口被占），不吞掉
    """
    holder = {}
    done = threading.Event()

    def worker():
        try:
            holder["robot"] = factory()
        except BaseException as error:  # noqa: BLE001 - 原样转交主线程处理
            holder["error"] = error
        finally:
            done.set()

    started = time.monotonic()
    threading.Thread(target=worker, name="accept-wait", daemon=True).start()

    while True:
        elapsed = time.monotonic() - started
        if timeout is not None and elapsed >= timeout:
            return None, elapsed
        window = beat if timeout is None else min(beat, timeout - elapsed)
        if done.wait(max(window, 1e-3)):
            break
        elapsed = time.monotonic() - started
        if timeout is not None and elapsed >= timeout:
            return None, elapsed
        out(f"  仍在等待回连：已等 {int(elapsed)} s"
            f"（accept 无超时，进程没有卡死；柜子连上会立刻继续）")

    if "error" in holder:
        raise holder["error"]
    return holder.get("robot"), time.monotonic() - started


def peer_address(robot):
    """取对端地址，失败返回 None。

    读的是上游私有属性（`_communication._connection`）。这里刻意读而不改动：
    版本与 blob sha 已钉死（a17a491 / 36d17a02），且全程只有 try/except 包着，
    拿不到就当没有——它是诊断信息，不该让主流程因为拿不到而失败。
    """
    try:
        connection = getattr(getattr(robot, "_communication", None), "_connection", None)
        return connection.getpeername() if connection is not None else None
    except OSError:
        return None
