"""分步关节 PTP 复位到 12-22 已验证的 SAFE 构型（诊断每步应答）。

一步到 SAFE 被控制柜拒绝（当前构型与 SAFE 最大差 47°）；现场
reach_vertical_align.py 已验证小步关节 PTP 可行。这里把 7 轴差按 N 步插值，
每步下发后轮询到位，任一步被拒即打印 state[0]/last_error 并停止。
"""
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz  # noqa: E402
from libiiwa import (ControlInterface, ControlMode, ExecutionType,  # noqa: E402
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION  # noqa: E402
import netwait  # noqa: E402
import statecheck  # noqa: E402

HERE = Path(__file__).resolve().parent
SAFE_JOINTS_DEG = np.array([125.91, 16.28, 7.48, -85.36, 150.25, -79.18, -90.0])
STEPS = 6
TOL_DEG = 0.5
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def wait_joints(robot, target_rad, timeout_s=20.0):
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        q = np.asarray(s["joint_position"], dtype=float)
        if not s["has_active_motion"] and np.max(np.abs(np.degrees(q - target_rad))) < TOL_DEG:
            return True, s, "到位"
        sleep(0.12)
    return False, s, "超时"


robot = None
try:
    say("=== 分步关节 PTP 复位到 SAFE 构型 ===")
    robot, waited = netwait.wait_for_connect(
        lambda: LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION),
        timeout=120.0, beat=10.0)
    if robot is None:
        raise RuntimeError("回连超时")
    robot._communication.set_timeout(10.0)
    say(f"回连耗时 {waited:.1f} s")

    # 柜侧 LibIiwa 刚重启的头几秒可能还在初始化（未就绪/有残留错误），轮询等稳定
    st = robot.get_state(refresh=True)
    for _ in range(40):
        if st["last_error"].name == "NO_ERROR" and not st["has_fired_condition"] \
                and not st["has_active_motion"] and st["is_ready_to_move"] \
                and not statecheck.problems(st):
            break
        sleep(0.5)
        st = robot.get_state(refresh=True)
    problems = statecheck.problems(st)
    if problems:
        raise RuntimeError(f"状态自检未通过: {problems}")
    if st["last_error"].name != "NO_ERROR" or st["has_fired_condition"]:
        raise RuntimeError(f"柜侧异常 {st['last_error']} fired={st['has_fired_condition']}")
    if st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError("机器人未就绪静止")

    q0 = np.asarray(st["joint_position"], dtype=float)
    say("起点关节 [deg]:", np.degrees(q0).round(2).tolist())
    say("目标关节 [deg]:", SAFE_JOINTS_DEG.tolist())
    say("每轴差 [deg]:", (SAFE_JOINTS_DEG - np.degrees(q0)).round(2).tolist())

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")

    for i in range(1, STEPS + 1):
        q_deg = np.degrees(q0) + (SAFE_JOINTS_DEG - np.degrees(q0)) * (i / STEPS)
        qt = np.radians(q_deg)
        ok = robot.command_joint_position(qt)
        s = robot.get_state(refresh=True)
        say(f"[{i}/{STEPS}] command_joint_position={ok} last_error={s['last_error']}")
        if not ok:
            raise RuntimeError(f"第 {i}/{STEPS} 步下发被拒")
        arrived, s2, msg = wait_joints(robot, qt)
        say(f"[{i}/{STEPS}] {msg} 关节={np.degrees(s2['joint_position']).round(1).tolist()}")
        if not arrived:
            raise RuntimeError(f"第 {i}/{STEPS} 步未到位: {msg}")

    s = robot.get_state(refresh=True)
    say("复位完成 XYZ [mm]:", (1000 * np.asarray(s["cartesian_position"])).round(1).tolist())
    say("复位完成 ABC [deg]:", np.degrees(s["cartesian_orientation"]).round(2).tolist())
    say("复位完成关节 [deg]:", np.degrees(s["joint_position"]).round(2).tolist())
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "_home_diag.log").write_text("\n".join(log), encoding="utf-8")
    if robot is not None:
        robot.shutdown()
