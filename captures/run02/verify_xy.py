"""决定性验证：保持姿态，沿 World +X 平移 20mm（与成功的 +Z 20mm 唯一区别是方向）。"""
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz
from libiiwa import LibIiwa, ControlInterface, ControlMode, MotionType, ExecutionType
from netcfg import PC_IP, PC_PORT

HERE = Path(__file__).resolve().parent
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


try:
    say("=== 验证：当前姿态 +X 20mm ===")
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)
    state = mz.checked_state(robot)
    start = state["cartesian_position"]
    abc = state["cartesian_orientation"]
    target = start + np.array([0.020, 0, 0])
    say("起点 [mm]:", (1000 * start).round(2).tolist())
    say("目标 [mm]:", (1000 * target).round(2).tolist())
    say("保持姿态 ABC [deg]:", np.degrees(abc).round(2).tolist())

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "直线运动")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度")

    mz.require_accepted(robot.command_cartesian_pose(target, abc), "下发 +X 20mm")
    deadline = monotonic() + 45
    arrived = False
    while monotonic() < deadline:
        state = mz.checked_state(robot)
        if not state["is_ready_to_move"]:
            raise RuntimeError("退出就绪状态")
        if not state["has_active_motion"] and mz.near_pose(state, target, abc):
            arrived = True
            break
        sleep(0.15)
    if not arrived:
        raise RuntimeError("45s 未到位")
    say("验证成功 +X 20mm")
    say("到位 [mm]:", (1000 * state["cartesian_position"]).round(2).tolist())
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "verify_xy.log").write_text("\n".join(log), encoding="utf-8")
