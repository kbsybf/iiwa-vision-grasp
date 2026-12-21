"""A7 释放后验证：保持当前姿态，分步 XY 平移到物块上方，看能走多远。

不转姿态（避开柜侧有问题的转姿态规划器），只做小步 XY 平移。
记录走了几步、最终位置、是否到位、失败时的关节余量。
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
MAX_STEP_MM = 15.0
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def one_step(robot, target_m, abc, label, timeout=45.0):
    mz.require_accepted(robot.command_cartesian_pose(target_m, abc), f"下发 {label}")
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
    say("=== A7 释放后分步 XY 验证（保持当前姿态）===")
    tj = json.loads((HERE / "target.json").read_text(encoding="utf-8"))
    grab = np.asarray(tj["grasp"]["xyz_mm"], dtype=float)
    say("抓取点 XY [mm]:", grab[:2].round(1).tolist(), "(仅验证平移，不抓取)")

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

    abc = np.asarray(st["cartesian_orientation"], dtype=float)
    current = np.asarray(st["cartesian_position"], dtype=float) * 1000.0
    goal = np.array([grab[0], grab[1], current[2]])
    total = np.linalg.norm(goal - current)
    n = int(np.ceil(total / MAX_STEP_MM))
    say(f"XY 对位总距离 {total:.1f}mm，拆 {n} 步（每步≤{MAX_STEP_MM}mm）")

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度 5mm/s")

    for i in range(1, n + 1):
        waypoint = current + (goal - current) * (i / n)
        say(f"[步 {i}/{n}] 目标 {(waypoint).round(1).tolist()}")
        ok, s, msg = one_step(robot, waypoint / 1000.0, abc, f"步 {i}/{n}")
        q = np.asarray(s["joint_position"], dtype=float)
        m = [statecheck.JOINT_LIMIT_DEG[k] - abs(np.degrees(q[k])) for k in range(7)]
        say(f"[步 {i}/{n}] {msg}，当前 XYZ {(1000*np.asarray(s['cartesian_position'])).round(1).tolist()}，"
            f"余量 {[round(x,1) for x in m]}")
        if not ok:
            say(f"在第 {i}/{n} 步失败")
            break
    else:
        say("XY 对位全部完成")

    st = robot.get_state(refresh=True)
    say("最终 TCP [mm]:", (1000 * np.asarray(st["cartesian_position"])).round(1).tolist())
    say("最终姿态 ABC [deg]:", np.degrees(st["cartesian_orientation"]).round(2).tolist())
    say("最终 error:", st["last_error"])
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "xy_after_release.log").write_text("\n".join(log), encoding="utf-8")
