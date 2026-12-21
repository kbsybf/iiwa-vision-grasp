"""同步执行模式验证：command_cartesian_pose 返回即运动完成，避免异步运动堆积。

保持当前姿态，分步 LIN 到物块上方、保守下降，暂停核对。
"""
import sys
import json
import traceback
from pathlib import Path
from time import sleep

import numpy as np

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz
import grasp_run
from libiiwa import LibIiwa, ControlInterface, ControlMode, MotionType, ExecutionType
from netcfg import PC_IP, PC_PORT

HERE = Path(__file__).resolve().parent
MAX_STEP_MM = 20.0
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def sync_step(robot, target_m, abc, label):
    raw = robot.get_state(refresh=True)
    if str(raw["last_error"]) != "Error.NO_ERROR":
        raise RuntimeError(f"{label} 前柜侧已有错误 {raw['last_error']}，请先重启应用")
    mz.require_accepted(robot.command_cartesian_pose(target_m, abc), f"下发 {label}")
    # 同步模式：command 返回即到位，读一次状态确认。
    state = robot.get_state(refresh=True)
    say(f"  {label}: error={state['last_error']} XYZ [mm]:",
        (1000 * np.asarray(state["cartesian_position"])).round(2).tolist())
    if str(state["last_error"]) != "Error.NO_ERROR":
        raise RuntimeError(f"{label} 后柜侧报错 {state['last_error']}")
    sleep(0.3)


def move_stepped(robot, goal_mm, abc, label):
    state = robot.get_state(refresh=True)
    current = np.asarray(state["cartesian_position"]) * 1000.0
    goal = np.asarray(goal_mm, dtype=float)
    total = np.linalg.norm(goal - current)
    n = int(np.ceil(total / MAX_STEP_MM))
    say(f"{label}: 总距离 {total:.1f}mm，拆 {n} 步")
    for i in range(1, n + 1):
        waypoint = current + (goal - current) * (i / n)
        sync_step(robot, waypoint / 1000.0, abc, f"{label} {i}/{n}")


try:
    tj = json.loads((HERE / "target.json").read_text(encoding="utf-8"))
    grab_xyz = np.asarray(tj["grasp"]["xyz_mm"], dtype=float)
    say("=== 同步执行模式抓取 ===")
    say("视觉抓取点 [mm]:", grab_xyz.round(2).tolist(), "(Z 未验证)")

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)

    state = robot.get_state(refresh=True)
    abc = state["cartesian_orientation"]
    say("起点 [mm]:", (1000 * np.asarray(state["cartesian_position"])).round(2).tolist())
    say("保持姿态 ABC [deg]:", np.degrees(abc).round(2).tolist())
    say("错误码:", state["last_error"])

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "直线运动")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_SYNCHRONOUS), "同步执行")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度")
    say("已设为同步执行")

    current = np.asarray(robot.get_state(refresh=True)["cartesian_position"]) * 1000.0
    approach = np.array([grab_xyz[0], grab_xyz[1], current[2]])
    move_stepped(robot, approach, abc, "XY 对位")

    descend = approach + [0, 0, -30]
    move_stepped(robot, descend, abc, "保守下降")

    final = robot.get_state(refresh=True)
    say("当前 TCP [mm]:", (1000 * np.asarray(final["cartesian_position"])).round(2).tolist())
    say("夹爪开度 [%]:", grasp_run.opening_percent())
    say("暂停：核对位置后再闭合")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "grasp_sync.log").write_text("\n".join(log), encoding="utf-8")
