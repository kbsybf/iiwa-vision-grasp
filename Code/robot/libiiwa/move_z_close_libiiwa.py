"""Move the iiwa 50 mm along World Z and verify the final gripper opening."""

import argparse
from math import dist
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation

from gripper import CLOSE, OPEN, opening_percent, set_and_verify_opening
from libiiwa import ControlInterface, ControlMode, Error, ExecutionType, LibIiwa, MotionType
from netcfg import DOUBLE_PRECISION, PC_IP, PC_PORT

MOVE_M = 0.050
SPEED_M_S = 0.005
POSITION_TOLERANCE_M = 0.001
ANGLE_TOLERANCE_DEG = 0.5

def checked_state(robot):
    state = robot.get_state(refresh=True)
    if state["last_error"] != Error.NO_ERROR or state["has_fired_condition"]:
        raise RuntimeError(f"机械臂状态异常 {state['last_error']}")
    if not np.all(np.isfinite([state["cartesian_position"], state["cartesian_orientation"]])):
        raise RuntimeError("机械臂返回了无效位姿")
    return state


def near_pose(state, xyz, abc):
    rotation_error = Rotation.from_euler("ZYX", abc).inv() * Rotation.from_euler(
        "ZYX", state["cartesian_orientation"]
    )
    return (
        dist(state["cartesian_position"], xyz) <= POSITION_TOLERANCE_M
        and np.degrees(rotation_error.magnitude()) <= ANGLE_TOLERANCE_DEG
    )


def require_accepted(accepted, operation):
    if not accepted:
        raise RuntimeError(f"控制柜拒绝 {operation}")


def run(robot, execute, down_open=False):
    offset_m, gripper_command, target_opening, gripper_action = (
        (-MOVE_M, OPEN, 100, "张开") if down_open else (MOVE_M, CLOSE, 0, "闭合")
    )
    if checked_state(robot)["has_active_motion"]:
        raise RuntimeError("机械臂正在运动")
    require_accepted(robot.set_tool(0), "选择 Gripper")
    state = checked_state(robot)
    start = state["cartesian_position"]
    abc = state["cartesian_orientation"]
    target = start.astype(float) + [0, 0, offset_m]
    print("World 中 Gripper /Tcp1 的起点 XYZ [mm]", (1000 * start).round(2))
    print("World 中 Gripper /Tcp1 的目标 XYZ [mm]", (1000 * target).round(2))
    print(f"保持姿态，速度 {SPEED_M_S * 1000:g} mm/s，到位后夹爪{gripper_action}至 {target_opening}%")

    if not execute:
        print("预览结束。如需实机执行，请使用 --execute。")
        return
    print("夹爪当前开度 [%]", opening_percent())
    if input("确认现场运行模式、路径和夹口净空后输入 RUN: ").strip().upper() != "RUN":
        print("已取消，未发送移动或夹爪指令。")
        return

    require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "设置标准接口")
    require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "设置位置控制")
    require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "设置直线运动")
    require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "设置异步执行")
    require_accepted(robot.set_desired_cartesian_velocity(SPEED_M_S), "设置直线速度")

    state = checked_state(robot)
    if state["has_active_motion"] or not state["is_ready_to_move"] or not near_pose(state, start, abc):
        raise RuntimeError("机械臂未就绪或起点已变化")

    try:
        require_accepted(robot.command_cartesian_pose(target, abc), f"下发 World Z {offset_m * 1000:+g} mm 直线移动")
        deadline = monotonic() + 45
        while monotonic() < deadline:
            state = checked_state(robot)
            if not state["is_ready_to_move"]:
                raise RuntimeError("移动期间机械臂退出就绪状态")
            if not state["has_active_motion"] and near_pose(state, target, abc):
                break
            sleep(0.15)
        else:
            raise RuntimeError("45 秒内未确认到位，流程终止")
    except (RuntimeError, KeyboardInterrupt):
        try:
            robot.command_stop()
        except Exception as error:
            print(f"停止请求未确认 {error}")
        raise

    def confirm_at_target():
        state = checked_state(robot)
        if state["has_active_motion"] or not state["is_ready_to_move"] or not near_pose(state, target, abc):
            raise RuntimeError("夹爪动作前未能确认机械臂已到位且就绪")

    actual_opening = set_and_verify_opening(gripper_command, before_write=confirm_at_target)
    print(f"机械臂已到位，夹爪回读开度 {actual_opening}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Allow the operator to confirm live motion")
    parser.add_argument("--down-open", action="store_true", help="Move -50 mm along World Z and open the gripper")
    args = parser.parse_args()

    print(f"等待 smartPAD 启动 LibIiwa，监听 {PC_IP}:{PC_PORT}"
          f"（{'双' if DOUBLE_PRECISION else '单'}精度，须与柜侧过程数据页一致）", flush=True)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION)
    try:
        # This timeout is exposed by the communication object in the bundled libiiwa version.
        robot._communication.set_timeout(2.5)
        run(robot, args.execute, down_open=args.down_open)
    finally:
        robot.shutdown()


if __name__ == "__main__":
    main()
