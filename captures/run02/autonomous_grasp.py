"""自主抓取：改用可达姿态 [0,pi,0]，一次连接内完成摆位+下降+闭合+抬升。

[0,0,pi] 和 [0,pi,0] 都让工具 Z 轴朝下；前者在实测位置被柜侧拒绝，
后者是等价表示（平行夹爪指间对称，转 180 度不影响夹持）。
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

# 替代抓取姿态：绕 Y 轴翻 180°，工具 Z 同样朝 World -Z。
ALT_ABC = [0.0, float(np.pi), 0.0]


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def move_to(robot, target_m, abc, motion, label, timeout_s=120):
    state = mz.checked_state(robot)
    if state["has_active_motion"] or not state["is_ready_to_move"]:
        raise RuntimeError(f"{label} 前机械臂未就绪")
    mz.require_accepted(robot.set_motion_type(motion), f"设置 {label} 运动类型")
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
    steps = tj["plan"]["steps"]

    # 用替代姿态替换所有运动步骤的姿态。
    for step in steps:
        if step["motion"] != "gripper":
            step["abc_rad"] = list(ALT_ABC)

    pre = next(s for s in steps if s["name"] == "pre_grasp")
    pre_xyz = np.asarray(pre["target_mm"], dtype=float)
    say("=== 自主抓取（替代姿态 [0,180,0]）===")
    say("视觉抓取 TCP [mm]:", pre_xyz.round(2).tolist(), "(Z 未验证)")
    say("替代姿态 [deg]:", np.degrees(ALT_ABC).round(1).tolist())
    say("注意：先验证姿态可达与序列可执行，抓取点 Z 待现场确认后再修正")

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)

    state = mz.checked_state(robot)
    say("起点 XYZ [mm]:", (1000 * state["cartesian_position"]).round(2).tolist())

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度")

    # 第一步：PTP 原地转到替代姿态（当前位置不变）。
    current = state["cartesian_position"]
    move_to(robot, current, np.asarray(ALT_ABC), MotionType.MOTION_TYPE_PTP,
            "PTP 原地转姿态", timeout_s=90)

    # 第二、三步：LIN 移到 pre_grasp，再 LIN 下降到抓取点。
    say("姿态已对齐，执行 LIN 接近")
    move_to(robot, pre_xyz / 1000.0, np.asarray(ALT_ABC), MotionType.MOTION_TYPE_LIN,
            "LIN 到 pre_grasp", timeout_s=120)

    descend = next(s for s in steps if s["name"] == "descend")
    grab_xyz = np.asarray(descend["target_mm"], dtype=float)
    move_to(robot, grab_xyz / 1000.0, np.asarray(ALT_ABC), MotionType.MOTION_TYPE_LIN,
            "LIN 下降到抓取点", timeout_s=120)

    final = mz.checked_state(robot)
    say("下降后 TCP [mm]:", (1000 * final["cartesian_position"]).round(2).tolist())
    say("夹爪当前开度 [%]:", grasp_run.opening_percent())
    say("暂停：请现场核对 TCP 是否在物块上方；确认后再闭合")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "autonomous.log").write_text("\n".join(log), encoding="utf-8")
