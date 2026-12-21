"""释放贴死的 A7 轴，再重试柜侧此前拒绝的转姿态与 XY 平移。

阶段 1：关节 PTP 把 A7 从下限（-174.7°）拉回安全区 -90°（纯关节运动，安全）。
阶段 2：笛卡尔 LIN 原地转姿态到抓取姿态 [0,0,pi]（位置不变）。
阶段 3：保持目标姿态，朝物块方向平移 20mm，验证 A7 释放后卡死是否解除。
每阶段独立记录，任一失败都优雅退出并写日志。
"""
import json
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz
from libiiwa import (ControlInterface, ControlMode, ExecutionType,
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION
import statecheck

HERE = Path(__file__).resolve().parent
log = []
SAFE_A7_DEG = -90.0


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def wait_joint(robot, target, timeout=40.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        q = np.asarray(s["joint_position"], dtype=float)
        if not s["has_active_motion"] and np.max(np.abs(q - target)) < np.radians(0.5):
            return True, s, "到位"
        sleep(0.1)
    return False, s, "超时"


def wait_cartesian(robot, target_m, abc, timeout=60.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        if not s["is_ready_to_move"]:
            return False, s, "退出就绪状态"
        if not s["has_active_motion"] and mz.near_pose(s, target_m, abc):
            return True, s, "到位"
        sleep(0.15)
    return False, s, "超时"


try:
    say("=== 释放 A7 + 重试转姿态 ===")
    tj = json.loads((HERE / "target.json").read_text(encoding="utf-8"))
    target_abc = np.asarray(tj["grasp"]["abc_rad"], dtype=float)
    grab = np.asarray(tj["grasp"]["xyz_mm"], dtype=float)
    say("目标抓取姿态 ABC [deg]:", np.degrees(target_abc).round(2).tolist())
    say("抓取点 XYZ [mm]:", grab.round(1).tolist(), "(Z 未验证)")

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
    for line in statecheck.describe(st):
        say(line)

    q0 = np.asarray(st["joint_position"], dtype=float)
    margins = [statecheck.JOINT_LIMIT_DEG[i] - abs(np.degrees(q0[i])) for i in range(7)]
    say("各轴限位余量 [deg]:", [round(m, 1) for m in margins])

    # 阶段 1：释放 A7
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP 运动类型")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")

    if margins[6] < 30.0:
        qt = q0.copy()
        qt[6] = np.radians(SAFE_A7_DEG)
        say(f"[阶段1] A7 贴限（余量 {margins[6]:.1f}°），关节 PTP 拉回 {SAFE_A7_DEG}°")
        mz.require_accepted(robot.command_joint_position(qt), "下发释放 A7")
        ok, st, msg = wait_joint(robot, qt)
        say("[阶段1]", msg)
        if not ok:
            raise RuntimeError(f"释放 A7 失败: {msg}")
    else:
        say(f"[阶段1] A7 余量 {margins[6]:.1f}°，无需释放")

    st = robot.get_state(refresh=True)
    q1 = np.asarray(st["joint_position"], dtype=float)
    say("释放后关节 [deg]:", np.degrees(q1).round(2).tolist())
    say("释放后姿态 ABC [deg]:", np.degrees(st["cartesian_orientation"]).round(2).tolist())

    # 阶段 2：转姿态到目标（位置不变）
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN 运动类型")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "笛卡尔速度 5mm/s")
    cur_pos = np.asarray(st["cartesian_position"], dtype=float)
    say("[阶段2] 原地转姿态到", np.degrees(target_abc).round(1).tolist(), "位置保持",
        (1000 * cur_pos).round(1).tolist())
    mz.require_accepted(robot.command_cartesian_pose(cur_pos, target_abc), "下发转姿态")
    ok, st, msg = wait_cartesian(robot, cur_pos, target_abc)
    say("[阶段2]", msg)
    if not ok:
        raise RuntimeError(f"转姿态失败: {msg}")
    say("[阶段2] 到位姿态 ABC [deg]:", np.degrees(st["cartesian_orientation"]).round(2).tolist())
    q2 = np.asarray(st["joint_position"], dtype=float)
    say("[阶段2] 到位关节 [deg]:", np.degrees(q2).round(2).tolist())
    margins2 = [statecheck.JOINT_LIMIT_DEG[i] - abs(np.degrees(q2[i])) for i in range(7)]
    say("[阶段2] 到位后余量 [deg]:", [round(m, 1) for m in margins2])

    # 阶段 3：朝物块方向平移 20mm，验证卡死解除
    cur_pos = np.asarray(st["cartesian_position"], dtype=float)
    grab_m = grab / 1000.0
    direction = grab_m - cur_pos
    direction[2] = 0.0
    direction = direction / np.linalg.norm(direction)
    target = cur_pos + direction * 0.020
    say("[阶段3] 朝物块平移 20mm 到", (1000 * target).round(1).tolist())
    mz.require_accepted(robot.command_cartesian_pose(target, target_abc), "下发验证平移")
    ok, st, msg = wait_cartesian(robot, target, target_abc)
    say("[阶段3]", msg)
    if not ok:
        raise RuntimeError(f"验证平移失败: {msg}")
    say("[阶段3] 到位 XYZ [mm]:", (1000 * np.asarray(st["cartesian_position"])).round(1).tolist())
    say("卡死解除，A7 释放 + 转姿态 + 平移均成功")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "free_a7_rotate.log").write_text("\n".join(log), encoding="utf-8")
