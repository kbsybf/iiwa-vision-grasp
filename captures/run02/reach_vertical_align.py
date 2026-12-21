"""两步：① 转 A3 使工具垂直；② 保持垂直姿态 XY 平移回物块上方。不下降、不抓取。

A5 恒为 169.1°（关节 PTP 不改它，故 0.9° 余量不作为停止条件）。
阶段1：A3 每次 +5°（关节 PTP），直到倾角<=2° 或倾角不再下降。
阶段2：以阶段1最终姿态，分步 XY 平移到物块上方（Z 保持），15mm/步。
停在物块上方，等人工核对 Z 与手眼后再决定下降。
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
log = []
A3_STEP = 5.0
A3_MAX = 55.0
XY_STEP_MM = 15.0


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


def joint_ptp(robot, qt, tag, timeout=30.0):
    mz.require_accepted(robot.command_joint_position(qt), f"下发 {tag}")
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        q = np.asarray(s["joint_position"], dtype=float)
        if not s["has_active_motion"] and np.max(np.abs(q - qt)) < np.radians(0.5):
            return True, s, "到位"
        sleep(0.1)
    return False, s, "超时"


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
    say("=== 转垂直 + XY 回位（不下降）===")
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

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")

    # 阶段1：A3 递进转垂直
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP（阶段1）")
    q, m, tilt, z, xyz, abc = metrics(st)
    say(f"阶段1起点: A3={q[2]:.1f} tilt={tilt:.1f}deg XYZ={(1000*xyz).round(0).tolist()}")
    base = np.asarray(st["joint_position"], dtype=float)
    a3_start = base[2].copy()
    total = 0.0
    prev_tilt = tilt
    while total < A3_MAX - 1e-6:
        step = min(A3_STEP, A3_MAX - total)
        qt = base.copy()
        qt[2] = a3_start + np.radians(total + step)
        ok, s, msg = joint_ptp(robot, qt, f"A3 +{total+step:.0f}deg")
        if not ok:
            say(f"[A3 +{total+step:.0f}] {msg}")
            break
        q2, m2, tilt2, z2, xyz2, abc2 = metrics(s)
        say(f"[A3 +{total+step:.0f}] A3={q2[2]:.1f} A5={q2[4]:.1f}(余{m2[4]:.1f}) "
            f"tilt={tilt2:.1f}deg tool-Z={np.round(z2,2).tolist()} XYZ={(1000*xyz2).round(0).tolist()}")
        total += step
        q, m, tilt, z, xyz, abc = q2, m2, tilt2, z2, xyz2, abc2
        if tilt2 <= 2.0:
            say("工具已接近垂直")
            break
        if tilt2 >= prev_tilt - 0.15:
            say("倾角不再明显下降，停止 A3")
            break
        prev_tilt = tilt2
    say(f"阶段1结果: tilt={tilt:.1f}deg, A3累计+{total:.0f}deg, "
        f"姿态ABC={np.degrees(abc).round(1).tolist()}")

    if tilt > 3.0:
        say(f"倾角 {tilt:.1f}deg 仍偏大，中止（不做 XY 回位）")
        robot.shutdown()
    else:
        # 阶段2：保持垂直姿态，XY 平移回物块上方
        mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN（阶段2）")
        mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度 5mm/s")
        current_mm = 1000 * xyz
        goal = np.array([grab[0], grab[1], current_mm[2]])
        dist = np.linalg.norm(goal[:2] - current_mm[:2])
        n = int(np.ceil(dist / XY_STEP_MM)) if dist > 0.1 else 0
        say(f"阶段2: XY 距物块 {dist:.1f}mm，拆 {n} 步，保持姿态 {np.degrees(abc).round(1).tolist()}")
        for i in range(1, n + 1):
            wp_mm = current_mm + (goal - current_mm) * (i / n)
            ok, s, msg = cart_step(robot, wp_mm / 1000.0, abc, f"XY {i}/{n}")
            q2, m2, tilt2, z2, xyz2, abc2 = metrics(s)
            say(f"[XY {i}/{n}] {msg} XYZ={(1000*xyz2).round(1).tolist()} tilt={tilt2:.1f}deg")
            if not ok:
                say(f"XY 回位在第 {i}/{n} 步失败")
                break
        else:
            say("XY 回位完成")

        st = robot.get_state(refresh=True)
        q2, m2, tilt2, z2, xyz2, abc2 = metrics(st)
        say("最终 TCP [mm]:", (1000 * xyz2).round(1).tolist())
        say("最终 tool-Z:", np.round(z2, 3).tolist(), f"tilt={tilt2:.1f}deg")
        say("最终 error:", st["last_error"])
        say("暂停：未下降、未闭合。请核对 Z 与手眼后决定")
        robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "reach_vertical_align.log").write_text("\n".join(log), encoding="utf-8")
