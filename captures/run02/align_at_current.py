"""保持当前 5.4° 姿态，分步 XY 平移回物块上方。不下降、不抓取。

当前工具倾角 5.4°，尖端偏移约 18.8mm（<25mm 门限）。
TCP 被 A3 带偏到 [-417,284,586]，需移回物块 [-211,465]。
保持当前姿态（笛卡尔 LIN），15mm/步，验证新姿态下 XY 平移是否可行。
"""
import json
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
XY_STEP_MM = 15.0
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
    return q, margins, tilt, z, np.asarray(st["cartesian_position"], dtype=float), np.asarray(st["cartesian_orientation"], dtype=float)


def cart_step(robot, target_m, abc, tag, timeout=45.0):
    mz.require_accepted(robot.command_cartesian_pose(target_m, abc), f"下发 {tag}")
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        if not s["is_ready_to_move"]:
            return False, s, "退出就绪"
        if not s["has_active_motion"] and mz.near_pose(s, target_m, abc):
            return True, s, "到位"
        sleep(0.12)
    return False, s, "超时"


try:
    say("=== 保持当前姿态 XY 回位（不下降）===")
    tj = json.loads((HERE / "target.json").read_text(encoding="utf-8"))
    grab = np.asarray(tj["grasp"]["xyz_mm"], dtype=float)
    say("抓取点 XY [mm]:", grab[:2].round(1).tolist())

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

    q, m, tilt, z, xyz, abc = metrics(st)
    say(f"起点 XYZ [mm]: {(1000*xyz).round(1).tolist()}  tilt={tilt:.1f}deg")
    say(f"起点姿态 ABC [deg]: {np.degrees(abc).round(2).tolist()}")
    say(f"起点关节 [deg]: {q.round(1).tolist()}  A5余量={m[4]:.1f}")

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度 5mm/s")

    current_mm = 1000 * xyz
    goal = np.array([grab[0], grab[1], current_mm[2]])
    dist = np.linalg.norm(goal[:2] - current_mm[:2])
    n = int(np.ceil(dist / XY_STEP_MM))
    say(f"XY 距物块 {dist:.1f}mm，拆 {n} 步（每步≤{XY_STEP_MM}mm）")

    for i in range(1, n + 1):
        wp_mm = current_mm + (goal - current_mm) * (i / n)
        ok, s, msg = cart_step(robot, wp_mm / 1000.0, abc, f"XY {i}/{n}")
        q2, m2, tilt2, z2, xyz2, abc2 = metrics(s)
        say(f"[XY {i}/{n}] {msg} XYZ={(1000*xyz2).round(1).tolist()} "
            f"tilt={tilt2:.1f}deg A5余={m2[4]:.1f} A7余={m2[6]:.1f}")
        if not ok:
            say(f"XY 回位在第 {i}/{n} 步失败")
            break
    else:
        say("XY 回位完成")

    st = robot.get_state(refresh=True)
    q2, m2, tilt2, z2, xyz2, abc2 = metrics(st)
    say("最终 TCP [mm]:", (1000 * xyz2).round(1).tolist())
    say("最终 tool-Z:", np.round(z2, 3).tolist(), f"tilt={tilt2:.1f}deg 尖端偏移={200*np.linalg.norm(z2[:2]):.1f}mm")
    say("最终 error:", st["last_error"])
    say("暂停：未下降、未闭合")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "align_at_current.log").write_text("\n".join(log), encoding="utf-8")
