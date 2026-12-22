import json
import sys
import struct
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))
from grasp.pose import tcp_from_tip, tip_from_tcp
import move_z_close_libiiwa as mz
import gripper
from libiiwa import (ControlInterface, ControlMode, ExecutionType,
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION
import netpreflight
import netwait

LOG = []
LOG_PATH = HERE / "place.log"
def say(*a):
    line = " ".join(str(x) for x in a); print(line, flush=True); LOG.append(line)
    LOG_PATH.write_text("\n".join(LOG), encoding="utf-8")

def get_state(robot, retries=10):
    for i in range(retries):
        try: return robot.get_state(refresh=True)
        except struct.error:
            if i == retries - 1: raise
            sleep(0.1)

def cart_step(robot, target_mm, abc, tag, timeout=90):
    deadline = monotonic() + timeout
    mz.require_accepted(robot.command_cartesian_pose(target_mm / 1000.0, abc), f"下发 {tag}")
    last = None
    while monotonic() < deadline:
        s = get_state(robot)
        now = 1000 * np.asarray(s["cartesian_position"], float)
        err = float(np.linalg.norm(now - target_mm))
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        # 到位判定优先（与 try_grasp_once 一致）：LIN 收尾后 ready 可能复位，
        # 但位置到了就算到位，避免把成功步误判为失败。
        if not s["has_active_motion"] and err <= 1.5:
            return True, s, err
        if not s["is_ready_to_move"] and not s["has_active_motion"]:
            return False, s, "退出就绪且已停止"
        last = (s, err)
        sleep(0.15)
    return False, last[0], last[1]

robot = None
try:
    cfg = json.loads((HERE.parent.parent / "examples" / "demo_config.json").read_text(encoding="utf-8"))
    place = np.asarray(cfg["place_mm"], float)
    t_grasp_tcp = np.asarray(cfg["T_grasp_tcp"], float)
    block_h = float(json.loads((HERE / "target.json").read_text(encoding="utf-8"))["surface_height_mm"])
    # 尖端(抓取系原点)要在 桌面Z + 方块高；TCP 由实测姿态反算，不写死 27°。
    tip_target = place + np.array([0, 0, block_h])
    say("放置桌面点=", place.round(1).tolist(), " 方块高=", round(block_h, 1))
    say("放置尖端目标=", tip_target.round(1).tolist())

    probe = netpreflight.probe(PC_IP, PC_PORT)
    for line in netpreflight.explain(PC_IP, PC_PORT, probe):
        say(line)
    if probe[0] != netpreflight.OK:
        raise RuntimeError("监听自检失败，未进入等回连")

    say("等待连接", PC_IP, PC_PORT)
    robot, waited = netwait.wait_for_connect(
        lambda: LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION),
        timeout=300.0, beat=10.0)
    if robot is None:
        raise TimeoutError(f"等待柜内 LibIiwa 回连超时（{waited:.0f}s）："
                           "先确认 smartPAD 上 LibIiwa 应用已启动，再重跑")
    say("回连耗时", f"{waited:.1f}s", "对端", netwait.peer_address(robot))
    robot._communication.set_timeout(30.0)

    st = get_state(robot)
    if st["last_error"].name != "NO_ERROR" or st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError(f"柜侧未就绪: err={st['last_error']} ready={st['is_ready_to_move']} active={st['has_active_motion']}")
    cur = 1000 * np.asarray(st["cartesian_position"], float)
    say("当前 TCP=", cur.round(1).tolist(), " 开度=", gripper.opening_percent(), "%")
    if gripper.opening_percent() >= 95:
        raise RuntimeError("夹爪已张开，没有夹持物体，拒绝放置")

    # 姿态沿用状态原始顺序（与 try_grasp_once.metrics 一致）：
    # command_cartesian_pose 期待的 abc 就是 cartesian_orientation 的原始顺序；
    # 反转成 [c,b,a] 是 scipy "xyz" 口径，会下发错误的大姿态跳变，
    # 控制器判为不可行路径而拒绝（2026-12-22 XY 对位 ASYNCHRONOUS_MOTION_ERROR 根因）。
    abc = np.asarray(st["cartesian_orientation"], float)
    tool_z = R.from_euler("xyz", [abc[2], abc[1], abc[0]]).apply([0, 0, 1])
    t_world_tcp = tcp_from_tip(tip_target, abc, t_grasp_tcp)
    tcp_target = t_world_tcp[:3, 3]
    tip_back = tip_from_tcp(t_world_tcp, t_grasp_tcp)
    tip_err = float(np.linalg.norm(tip_back - tip_target))
    say("当前工具Z方向:", tool_z.round(3).tolist())
    say("下发姿态 abc=", abc.round(3).tolist())
    say("放置 TCP 目标=", tcp_target.round(1).tolist())
    say("正向反推尖端=", tip_back.round(2).tolist(),
        f"目标 {tip_target.round(2).tolist()} 误差 {tip_err:.3f} mm")
    if tip_err > 1.0:
        raise RuntimeError(f"放置几何自检失败 err={tip_err:.2f}mm")

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度 5mm/s")

    # 分步 LIN：大跨度一步会触发 ASYNCHRONOUS_MOTION_ERROR，拆成 ≤12mm 小步
    def move_series(start_mm, goal_mm, label, step=12.0):
        delta = goal_mm - start_mm
        n = max(1, int(np.ceil(np.linalg.norm(delta) / step)))
        say(f"{label}: 拆 {n} 步")
        curp = start_mm.copy()
        for i in range(1, n + 1):
            wp = start_mm + delta * (i / n)
            ok, s, e = cart_step(robot, wp, abc, f"{label} {i}/{n}")
            if not ok:
                return False, s, e
            curp = 1000 * np.asarray(s["cartesian_position"], float)
        return True, s, 0.0

    # 两段式（与抓取一致，避免对角路径顶限位）：
    # 1) XY 对位：保持当前高位 Z，只把 TCP 的 XY 移到放置点 XY。
    xy_target = np.array([tcp_target[0], tcp_target[1], cur[2]])
    say("XY 对位(保持高位 Z)", xy_target.round(1).tolist())
    ok, st, err = move_series(cur, xy_target, "放置XY对位")
    say("XY对位:", "到位" if ok else f"失败 {err}")
    if not ok: raise RuntimeError("放置XY对位失败")

    # 2) 纯 Z 下降到放置 TCP 目标（XY 不变）
    say("纯Z下降到放置位", tcp_target.round(1).tolist())
    ok, st, err = move_series(1000 * np.asarray(st["cartesian_position"], float), tcp_target, "下降放置")
    say("下降放置:", "到位" if ok else f"失败 {err}")
    if not ok: raise RuntimeError("下降放置失败")

    # 3) 张开夹爪
    say("张开夹爪放下")
    gripper.set_and_verify_opening(gripper.OPEN)
    sleep(0.5)
    say("张开后开度=", gripper.opening_percent(), "%")

    # 4) 抬离 60mm（分步；不用 PTP 以保持在放置点正上方）
    lift = 1000 * np.asarray(st["cartesian_position"], float) + np.array([0, 0, 60.0])
    ok, st, err = move_series(1000 * np.asarray(st["cartesian_position"], float), lift, "放置后抬离")
    say("放置后抬离:", "到位" if ok else f"失败 {err}")
    say("放置完成")
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    if robot is not None:
        try:
            robot.shutdown()
        except Exception as error:
            say("关闭连接失败:", error)
    (HERE / "place.log").write_text("\n".join(LOG), encoding="utf-8")
