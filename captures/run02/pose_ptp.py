"""两步摆位：第一步用 PTP 原地转姿态（避开 LIN 大角度转向失败），第二步 LIN 平移。"""
import sys
import json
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
    pre = next(s for s in tj["plan"]["steps"] if s["name"] == "pre_grasp")
    pose_xyz = np.asarray(pre["target_mm"], dtype=float) + [0, 0, 50]
    abc = np.asarray(pre["abc_rad"], dtype=float)

    say("=== 两步摆位（PTP 转姿态 + LIN 平移）===")
    say("第一步 PTP：原地转姿态到", np.degrees(abc).round(1).tolist(), "deg")
    say("第二步 LIN：保持姿态平移到 XYZ [mm]", pose_xyz.round(2).tolist())

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)

    state = mz.checked_state(robot)
    start = state["cartesian_position"]
    say("起点 XYZ [mm]:", (1000 * start).round(2).tolist(), "错误码:", state["last_error"])

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "设置速度")

    # 第一步：PTP 原地转姿态
    move_to(robot, start, abc, MotionType.MOTION_TYPE_PTP, "PTP 原地转姿态", timeout_s=90)

    # 第二步：LIN 保持姿态平移
    move_to(robot, pose_xyz / 1000.0, abc, MotionType.MOTION_TYPE_LIN, "LIN 平移", timeout_s=120)

    say("两步摆位完成")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "pose.log").write_text("\n".join(log), encoding="utf-8")
