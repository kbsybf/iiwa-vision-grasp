"""A3 递进探针：逐步增大 A3，观察工具倾角能否降到 0，同时监控 A5 余量。

每次 A3 +5°（关节 PTP），读回倾角/工具Z/A5余量/TCP。
若倾角单调下降且 A5 有余量，继续；否则停在该点报告。
不改姿态下发，纯关节运动，安全。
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
STEP_DEG = 5.0
MAX_TOTAL = 45.0
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def metrics(st):
    q = np.degrees(np.asarray(st["joint_position"], dtype=float))
    margins = [statecheck.JOINT_LIMIT_DEG[i] - abs(q[i]) for i in range(7)]
    a, b, c = np.asarray(st["cartesian_orientation"], dtype=float)
    z = R.from_euler("xyz", [c, b, a]).apply([0, 0, 1])
    tilt = np.degrees(np.arccos(np.clip(np.dot(z, [0, 0, -1]), -1, 1)))
    return q, margins, tilt, z, 1000 * np.asarray(st["cartesian_position"], dtype=float)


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
    say("=== A3 递进探针（找工具垂直且 A5 安全的构型）===")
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
    q, m, tilt, z, xyz = metrics(st)
    say(f"基线: A3={q[2]:.1f} A5={q[4]:.1f} A5余量={m[4]:.1f} tilt={tilt:.1f}deg XYZ={xyz.round(0).tolist()}")

    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")

    base = np.asarray(st["joint_position"], dtype=float)
    a3_start = base[2].copy()
    total = 0.0
    best = (tilt, total, q.copy(), m.copy(), xyz.copy(), z.copy())
    while total < MAX_TOTAL - 1e-6:
        step = min(STEP_DEG, MAX_TOTAL - total)
        qt = base.copy()
        qt[2] = a3_start + np.radians(total + step)
        ok, s, msg = joint_ptp(robot, qt, f"A3 +{total+step:.0f}deg(累计)")
        if not ok:
            say(f"[A3 累计+{total+step:.0f}] {msg}")
            break
        q2, m2, tilt2, z2, xyz2 = metrics(s)
        say(f"[A3 累计+{total+step:.0f}] A3={q2[2]:.1f} A5={q2[4]:.1f} A5余量={m2[4]:.1f} "
            f"tilt={tilt2:.1f}deg tool-Z={np.round(z2,2).tolist()} XYZ={xyz2.round(0).tolist()}")
        if tilt2 < best[0] and m2[4] > 3.0:
            best = (tilt2, total + step, q2.copy(), m2.copy(), xyz2.copy(), z2.copy())
        total += step
        if tilt2 <= 1.0:
            say("已接近垂直，停止")
            break
        if m2[4] < 3.0:
            say("A5 余量不足，停止")
            break

    say(f"最佳: tilt={best[0]:.1f}deg @ A3累计+{best[1]:.0f}deg, A5余量={best[3][4]:.1f}, "
        f"XYZ={best[4].round(0).tolist()}, joints={np.round(best[2],1).tolist()}")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "probe_a3_sweep.log").write_text("\n".join(log), encoding="utf-8")
