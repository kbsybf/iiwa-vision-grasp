"""抓取尝试：全程保持当前姿态（柜侧拒绝任何姿态改变），只做平移。

步骤：
1. LIN 移到物块 XY 上方，Z 保持当前高度（安全）
2. LIN 保守下降 30mm
3. 暂停，核对 TCP 位置后再决定是否闭合
"""
import sys
import json
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz
import grasp_run
from libiiwa import LibIiwa, ControlInterface, ControlMode, MotionType, ExecutionType
from netcfg import PC_IP, PC_PORT

HERE = Path(__file__).resolve().parent
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def move_to(robot, target_m, abc, label, timeout_s=120):
    state = mz.checked_state(robot)
    if state["has_active_motion"] or not state["is_ready_to_move"]:
        raise RuntimeError(f"{label} 前机械臂未就绪")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), f"设置 {label} LIN")
    mz.require_accepted(robot.command_cartesian_pose(target_m, abc), f"下发 {label}")
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        state = mz.checked_state(robot)
        if not state["is_ready_to_move"]:
            raise RuntimeError(f"{label} 期间退出就绪状态")
        if not state["has_active_motion"] and mz.near_pose(state, target_m, abc):
            say(f"{label} 到位 XYZ [mm]:", (1000 * state["cartesian_position"]).round(2).tolist())
            return
        sleep(0.2)
    raise RuntimeError(f"{label} {timeout_s}s 内未到位")


try:
    tj = json.loads((HERE / "target.json").read_text(encoding="utf-8"))
    grab_xyz = np.asarray(tj["grasp"]["xyz_mm"], dtype=float)   # 视觉抓取点 [-211,465,235]
    say("=== 无转姿抓取尝试 ===")
    say("视觉抓取点 [mm]:", grab_xyz.round(2).tolist(), "(Z 未验证)")

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)

    state = mz.checked_state(robot)
    start = state["cartesian_position"]
    abc = state["cartesian_orientation"]      # 保持当前姿态，绝不改变
    say("起点 XYZ [mm]:", (1000 * start).round(2).tolist())
    say("保持姿态 ABC [deg]:", np.degrees(abc).round(2).tolist())

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度")

    # 第一步：XY 移到抓取点上方，Z 保持当前高度。
    approach = np.array([grab_xyz[0], grab_xyz[1], start[2] * 1000])
    say("第一步：XY 移到", approach[:2].round(1).tolist(), "Z 保持", round(approach[2], 1))
    move_to(robot, approach / 1000.0, abc, "XY 对位", timeout_s=180)

    # 第二步：保守下降 30mm。
    descend = approach + [0, 0, -30]
    say("第二步：下降 30mm 到 Z =", round(descend[2], 1))
    move_to(robot, descend / 1000.0, abc, "保守下降", timeout_s=120)

    final = mz.checked_state(robot)
    say("当前 TCP [mm]:", (1000 * final["cartesian_position"]).round(2).tolist())
    say("夹爪开度 [%]:", grasp_run.opening_percent())
    say("暂停：核对 TCP 是否在物块上方；确认后再闭合")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "grasp_no_rotation.log").write_text("\n".join(log), encoding="utf-8")
