"""把夹爪中物块安全放到放件点：分步 LIN 下降 → 张开夹爪，不写台账。"""
import sys
from time import monotonic

import numpy as np

ROOT = r"d:/iiwa-vision-grasp"
sys.path.insert(0, ROOT + "/Code/robot/libiiwa")
import grasp_run  # noqa: E402
import move_z_close_libiiwa as mz  # noqa: E402
from libiiwa import (ControlInterface, ControlMode, ExecutionType,  # noqa: E402
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION  # noqa: E402
import gripper  # noqa: E402
import netwait  # noqa: E402
import statecheck  # noqa: E402

ABC = np.array([-2.278, 0.471, -3.105])
PLACE_XY = np.array([-291.72, 311.39])
END_Z = 215.0
STEP_MAX_MM = 70.0
SPEED_M_S = 0.02

robot = None
try:
    print("=== 放下物块：分步下降到放件点 → 张开夹爪 ===", flush=True)
    before_open = gripper.opening_percent()
    print(f"当前夹爪开度 {before_open}%（<100% 说明指间有物块）", flush=True)
    robot, waited = netwait.wait_for_connect(
        lambda: LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION),
        timeout=300.0, beat=10.0)
    if robot is None:
        raise RuntimeError("回连超时")
    robot._communication.set_timeout(10.0)
    st = robot.get_state(refresh=True)
    if statecheck.problems(st) or st["last_error"].name != "NO_ERROR" \
            or st["has_fired_condition"] or st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError(f"未就绪: last_error={st['last_error']} ready={st['is_ready_to_move']} "
                           f"active={st['has_active_motion']}")
    start = 1000.0 * np.asarray(st["cartesian_position"], dtype=float)
    print(f"回连 {waited:.1f}s 起点 TCP[mm]={start.round(1).tolist()}", flush=True)

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN")
    mz.require_accepted(robot.set_desired_cartesian_velocity(SPEED_M_S), "速度 20 mm/s")

    pts = []
    for f in (0.5, 1.0):
        xy = start[:2] + (PLACE_XY - start[:2]) * f
        pts.append([xy[0], xy[1], start[2]])
    n = max(1, int(np.ceil((start[2] - END_Z) / STEP_MAX_MM)))
    for i in range(1, n + 1):
        z = start[2] + (END_Z - start[2]) * (i / n)
        pts.append([PLACE_XY[0], PLACE_XY[1], z])

    started = monotonic()
    for idx, p in enumerate(pts, 1):
        target_m = np.asarray(p, dtype=float) / 1000.0
        try:
            mz.require_accepted(robot.command_cartesian_pose(target_m, ABC), f"下发 {idx}/{len(pts)}")
            grasp_run.wait_until(robot, target_m, ABC, 45.0)
        except Exception:
            try:
                robot.command_stop()
            except Exception:
                pass
            raise
        print(f"[{idx}/{len(pts)}] 到位 {np.round(p, 1).tolist()} "
              f"({monotonic() - started:.1f}s)", flush=True)

    after = gripper.set_and_verify_opening(gripper.OPEN)
    print(f"夹爪已张开 {before_open}% -> {after}%，物块放下", flush=True)
except Exception as error:
    print("放下失败:", error, flush=True)
finally:
    if robot is not None:
        robot.shutdown()
