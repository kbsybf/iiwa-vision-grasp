"""监听前置自检：在 libiiwa 动手之前，把 bind 失败翻译成可执行的下一步。

libiiwa.init() 的第一件事是 socket.bind((PC_IP, PC_PORT))。上游用裸 except 兜住
这个失败，只打一句 "Could not create communication endpoint at ip:port" 再抛一个
不带信息的 Exception —— errno 被吞掉，于是"地址不在本机"、"端口被占用"、
"权限被拒"这三种原因在现场变成同一句话，排查方向被抹平。

（2026-12-08 实测：网卡只有 APIPA 地址（169.254.x/16，说明这条线上没有 DHCP）时，
socket 层报 errno=10049。同一个失败走 libiiwa 就只剩上面那句，看不出是地址问题。）

本模块只做判定与措辞：不读配置文件、不改网络设置、不产生任何网络流量。
"""
import socket

OK = "ok"
NO_LOCAL_ADDRESS = "no_local_address"
PORT_IN_USE = "port_in_use"
DENIED = "denied"
UNKNOWN = "unknown"

# Windows winsock 直接给出的值；括号里是 POSIX 值，便于同一套测试在别的平台跑。
_ADDR_NOT_AVAILABLE = {10049, 99}   # WSAEADDRNOTAVAIL
_ADDR_IN_USE = {10048, 98}          # WSAEADDRINUSE
_DENIED = {10013, 13}               # WSAEACCES

_STATUS_TEXT = {
    NO_LOCAL_ADDRESS: "地址不在本机",
    PORT_IN_USE: "端口被占用",
    DENIED: "绑定被拒绝",
    UNKNOWN: "未归类错误",
}


def _classify(error):
    code = error.errno
    if code in _ADDR_NOT_AVAILABLE:
        return NO_LOCAL_ADDRESS
    if code in _ADDR_IN_USE:
        return PORT_IN_USE
    if code in _DENIED:
        return DENIED
    return UNKNOWN


def probe(ip, port):
    """尝试绑定 ip:port，成功即释放，不进入 listen/accept。

    返回 (status, errno)。这里刻意不设 SO_REUSEADDR：libiiwa 自己会设，
    而本检查不设，才能把"上一次的实例还在监听"暴露成 PORT_IN_USE。
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((ip, port))
        return OK, None
    except OSError as error:
        return _classify(error), error.errno
    finally:
        sock.close()


def summary(result):
    """一句话结论，供日志或日报引用。"""
    status, code = result
    if status == OK:
        return "监听自检通过"
    return f"监听自检失败（{_STATUS_TEXT[status]}，errno={code}）"


def explain(ip, port, result):
    """把 (status, errno) 变成人可以直接照做的一组行。"""
    status, code = result
    if status == OK:
        return [f"监听自检通过：{ip}:{port} 可绑定。下面才开始等柜内 LibIiwa 回连。"]

    if status == NO_LOCAL_ADDRESS:
        return [
            f"监听自检失败：{ip} 不在这台机器的任何网卡上（errno={code}）。",
            "libiiwa 一 bind 就会退出，这跟柜子是否在线无关——不要去柜子那边找原因。",
            "处理顺序：",
            "  1) Get-NetIPAddress -AddressFamily IPv4 看有线网卡是不是这个地址；",
            "  2) 没配就提权跑 tools\\setup_pc_env.ps1，它会把网卡设成 netcfg.PC_IP；",
            "  3) 已配好仍报这个错，说明计划网段变了——改 netcfg.py 的 PC_IP/SUBNET，"
            "不要只改命令行 --ip，否则柜子回连的目标地址和网卡地址又对不上。",
        ]

    if status == PORT_IN_USE:
        return [
            f"端口已被占用：{ip}:{port} 上已有进程在监听（errno={code}）。",
            "通常就是上一次的 read_iiwa 还在等回连。先确认再决定：",
            f"  Get-NetTCPConnection -LocalPort {port} | Select-Object OwningProcess, State",
            "单连接模型下重复启动不会成功，只会多出一个失败进程。",
        ]

    if status == DENIED:
        return [
            f"绑定被系统拒绝：{ip}:{port}（errno={code}）。",
            "一般是权限或安全软件拦截。用管理员终端重试；仍失败就查防火墙/EDR 的拦截记录。",
        ]

    return [
        f"绑定时出现未归类的错误：errno={code}。",
        "把这一行原样发回来，先别改网卡配置——未归类时改配置只是增加变量。",
    ]
