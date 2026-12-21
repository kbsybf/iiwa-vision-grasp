"""腕部冗余探针：分别小幅转动 A3/A4/A6，观察 A5 余量与工具倾角变化。

从基线出发，每个候选关节测 +8° 与 -8°，读完回到基线。
找出能增大 A5 余量且不增大工具倾角的关节/方向，为继续转姿态铺路。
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
CANDIDATES = [2, 3, 5]  # A3, A4, A6 (0-based)
DELTA_DEG = 8.0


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
    say("=== 腕部冗余探针：A3/A4/A6 小步 ===")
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
    say(f"基线: A5={q[4]:.1f} A5余量={m[4]:.1f} tilt={tilt:.1f}deg XYZ={xyz.round(0).tolist()}")
    say(f"基线 joints[deg] {q.round(1).tolist()}")

    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")

    base = np.asarray(st["joint_position"], dtype=float)
    for idx in CANDIDATES:
        for delta in (+DELTA_DEG, -DELTA_DEG):
            qt = base.copy()
            qt[idx] += np.radians(delta)
            ok, s, msg = joint_ptp(robot, qt, f"A{idx+1} {delta:+.0f}deg")
            if not ok:
                say(f"[A{idx+1} {delta:+.0f}deg] {msg}")
                continue
            q2, m2, tilt2, z2, xyz2 = metrics(s)
            say(f"[A{idx+1} {delta:+.0f}deg] A5={q2[4]:.1f} A5余量={m2[4]:.1f} "
                f"tilt={tilt2:.1f}deg XYZ={xyz2.round(0).tolist()} tool-Z={np.round(z2,2).tolist()}")
            # 回基线
            ok2, s2, msg2 = joint_ptp(robot, base, f"回基线 A{idx+1}")
            if not ok2:
                say(f"[回基线 A{idx+1}] {msg2} —— 中止")
                robot.shutdown()
                raise SystemExit(0)
    robot.shutdown()
except SystemExit:
    pass
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "probe_wrist.log").write_text("\n".join(log), encoding="utf-8")
