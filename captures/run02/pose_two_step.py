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


def move_to(robot, target_m, abc, label, timeout_s=120):
    raw = robot.get_state(refresh=True)
    say(f"[{label}] 进入时 error={raw['last_error']} ready={raw['is_ready_to_move']} "
        f"active={raw['has_active_motion']} fired={raw['has_fired_condition']}")
    if raw["last_error"] != 0 and str(raw["last_error"]) != "Error.NO_ERROR":
        robot.get_last_error(clear_after_read=True)
        raw = robot.get_state(refresh=True)
        say(f"[{label}] 清错误后 error={raw['last_error']}")
    state = mz.checked_state(robot)
    if state["has_active_motion"] or not state["is_ready_to_move"]:
        raise RuntimeError(f"{label} 前机械臂未就绪")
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

    say("=== 两步摆位 ===")
    say("第一步：原地转姿态到", np.degrees(abc).round(1).tolist(), "deg")
    say("第二步：保持姿态平移到 XYZ [mm]", pose_xyz.round(2).tolist())

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "直线运动")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "设置速度")

    state = mz.checked_state(robot)
    start = state["cartesian_position"]
    say("起点 XYZ [mm]:", (1000 * start).round(2).tolist(), "错误码:", state["last_error"])

    # 第一步：原地转姿态（目标位置 = 当前位置）
    move_to(robot, start, abc, "原地转姿态", timeout_s=60)

    # 第二步：保持姿态平移
    move_to(robot, pose_xyz / 1000.0, abc, "平移到 pre_grasp 上方")

    say("两步摆位完成")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "pose.log").write_text("\n".join(log), encoding="utf-8")
