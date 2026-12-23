"""单次连接：分步关节 PTP 复位到 SAFE 起点，不下发抓放、不写台账。"""
import sys
from time import monotonic, sleep

import numpy as np

ROOT = r"d:/iiwa-vision-grasp"
sys.path.insert(0, ROOT + "/Code/robot/libiiwa")
import move_z_close_libiiwa as mz  # noqa: E402
from libiiwa import (ControlInterface, ControlMode, ExecutionType,  # noqa: E402
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION  # noqa: E402
import comm_guard  # noqa: E402
import netwait  # noqa: E402
import statecheck  # noqa: E402

SAFE_JOINTS_DEG = np.array([125.38, 16.67, 0.0, -82.68, 0.0, 80.64, 80.38])
HOME_STEPS = 9
TOL_DEG = 0.5

robot = None
try:
    print("=== 复位到 SAFE 起点 ===", flush=True)
    robot, waited = netwait.wait_for_connect(
        lambda: LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION),
        timeout=300.0, beat=10.0)
    if robot is None:
        raise RuntimeError("回连超时")
    robot._communication.set_timeout(10.0)
    comm_guard.install_exact_framing(robot)
    print(f"回连耗时 {waited:.1f} s", flush=True)
    st = robot.get_state(refresh=True)
    if statecheck.problems(st) or st["last_error"].name != "NO_ERROR" \
            or st["has_fired_condition"] or st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError(f"未就绪: last_error={st['last_error']} ready={st['is_ready_to_move']} "
                           f"active={st['has_active_motion']}")
    q0 = np.asarray(st["joint_position"], dtype=float)
    print("起点关节 [deg]:", np.degrees(q0).round(2).tolist(), flush=True)
    if np.max(np.abs(np.degrees(q0) - SAFE_JOINTS_DEG)) < TOL_DEG:
        print("已在 SAFE 起点，无需复位", flush=True)
    else:
        mz.require_accepted(robot.set_tool(0), "选择 Gripper")
        mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
        mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
        mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
        mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
        mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")
        for i in range(1, HOME_STEPS + 1):
            q_deg = np.degrees(q0) + (SAFE_JOINTS_DEG - np.degrees(q0)) * (i / HOME_STEPS)
            qt = np.radians(q_deg)
            if not robot.command_joint_position(qt):
                raise RuntimeError(f"复位第 {i}/{HOME_STEPS} 步下发被拒")
            deadline = monotonic() + 20.0
            while monotonic() < deadline:
                s = robot.get_state(refresh=True)
                if s["last_error"].name != "NO_ERROR":
                    raise RuntimeError(f"复位报错 {s['last_error']}")
                if not s["has_active_motion"] and np.max(np.abs(np.degrees(
                        np.asarray(s["joint_position"]) - qt))) < TOL_DEG:
                    break
                sleep(0.12)
            else:
                raise RuntimeError(f"复位第 {i}/{HOME_STEPS} 步到位超时")
            print(f"[{i}/{HOME_STEPS}] 到位 关节={np.degrees(s['joint_position']).round(1).tolist()}", flush=True)
        print("复位完成 → SAFE 起点", flush=True)
except Exception as error:
    print("复位失败:", error, flush=True)
finally:
    if robot is not None:
        robot.shutdown()
