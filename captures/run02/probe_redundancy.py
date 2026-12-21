"""冗余度探针：小幅转动 A1，观察 A5 余量与工具倾角如何变化。

目的：找到能释放 A5 顶限的冗余关节调整方向。
只读 A1 小步（±5°）关节 PTP，每步读回关节余量和工具 Z 倾角，不下发笛卡尔运动。
"""
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz
from libiiwa import (ControlInterface, ControlMode, ExecutionType,
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION
import statecheck

HERE = Path(__file__).resolve().parent
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def abc_to_rot(abc):
    a, b, c = np.asarray(abc, dtype=float)
    return R.from_euler("xyz", [c, b, a])


def report(tag, st):
    q = np.degrees(np.asarray(st["joint_position"], dtype=float))
    margins = [statecheck.JOINT_LIMIT_DEG[i] - abs(q[i]) for i in range(7)]
    z = abc_to_rot(st["cartesian_orientation"]).apply([0, 0, 1])
    tilt = np.degrees(np.arccos(np.clip(np.dot(z, [0, 0, -1]), -1, 1)))
    say(f"[{tag}] XYZ[mm] {(1000*np.asarray(st['cartesian_position'])).round(1).tolist()} "
        f"tilt={tilt:.1f}deg tool-Z={np.round(z,2).tolist()}")
    say(f"[{tag}] joints[deg] {q.round(1).tolist()}")
    say(f"[{tag}] margins[deg] {[round(m,1) for m in margins]}  A5余量={margins[4]:.1f}")
    return q, margins, tilt


def joint_ptp(robot, qt, tag):
    mz.require_accepted(robot.command_joint_position(qt), f"下发 {tag}")
    deadline = monotonic() + 30.0
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        q = np.asarray(s["joint_position"], dtype=float)
        if not s["has_active_motion"] and np.max(np.abs(q - qt)) < np.radians(0.5):
            return True, s, "到位"
        sleep(0.1)
    return False, s, "超时"


try:
    say("=== 冗余度探针：A1 小步，观察 A5 释放 ===")
    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION)
    robot._communication.set_timeout(10.0)

    st = robot.get_state(refresh=True)
    problems = statecheck.problems(st)
    if problems:
        raise RuntimeError(f"状态自检未通过: {problems}")
    if st["last_error"].name != "NO_ERROR":
        raise RuntimeError(f"柜侧已有错误 {st['last_error']}，需重启应用")
    if st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError("机器人未在就绪静止状态")
    q0, m0, t0 = report("起点", st)

    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")

    base = np.asarray(st["joint_position"], dtype=float)
    for delta_deg in (-5.0, 10.0):  # 先 -5，再回到基线+5（净 +5）
        qt = base.copy()
        qt[0] += np.radians(delta_deg)
        ok, s, msg = joint_ptp(robot, qt, f"A1 {delta_deg:+.0f}deg")
        say(f"[A1 {delta_deg:+.0f}deg] {msg}")
        if not ok:
            break
        report(f"A1{delta_deg:+.0f}", s)
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "probe_redundancy.log").write_text("\n".join(log), encoding="utf-8")
