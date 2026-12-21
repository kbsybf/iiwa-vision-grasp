"""抓取尝试：把大位移拆成 20mm 小步，绕开柜侧的单步位移限制。

全程保持当前姿态，每步 LIN ≤20mm，单独下发、单独确认到位。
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
MAX_STEP_MM = 15.0
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def one_step(robot, target_m, abc, label, timeout_s=45, retry=2):
    for attempt in range(retry + 1):
        raw = robot.get_state(refresh=True)
        if str(raw["last_error"]) != "Error.NO_ERROR":
            say(f"  [{label}] 运动前有错误 {raw['last_error']}，清标志")
            robot.get_last_error(clear_after_read=True)
            sleep(0.5)
        state = mz.checked_state(robot)
        if state["has_active_motion"] or not state["is_ready_to_move"]:
            raise RuntimeError(f"{label} 前未就绪")
        mz.require_accepted(robot.command_cartesian_pose(target_m, abc), f"下发 {label}")
        deadline = monotonic() + timeout_s
        failed = False
        while monotonic() < deadline:
            state = robot.get_state(refresh=True)
            if str(state["last_error"]) != "Error.NO_ERROR":
                say(f"  [{label}] 运动中出现错误 {state['last_error']}")
                failed = True
                break
            if not state["is_ready_to_move"]:
                raise RuntimeError(f"{label} 期间退出就绪")
            if not state["has_active_motion"] and mz.near_pose(state, target_m, abc):
                sleep(0.5)   # 步间稳定，避免连续异步运动触发柜侧错误
                return state
            sleep(0.15)
        if failed:
            robot.get_last_error(clear_after_read=True)
            sleep(0.5)
            continue
        say(f"  [{label}] 超时，重试 {attempt+1}/{retry}")
    raise RuntimeError(f"{label} 重试 {retry} 次仍未到位")


def move_stepped(robot, goal_mm, abc, label):
    state = mz.checked_state(robot)
    current = np.asarray(state["cartesian_position"]) * 1000.0
    goal = np.asarray(goal_mm, dtype=float)
    total = np.linalg.norm(goal - current)
    n = int(np.ceil(total / MAX_STEP_MM))
    say(f"{label}: 总距离 {total:.1f}mm，拆成 {n} 步（每步≤{MAX_STEP_MM}mm）")
    for i in range(1, n + 1):
        waypoint = current + (goal - current) * (i / n)
        one_step(robot, waypoint / 1000.0, abc, f"{label} {i}/{n}")
        say(f"  步 {i}/{n} 到位: {(waypoint).round(1).tolist()}")
    return waypoint


try:
    tj = json.loads((HERE / "target.json").read_text(encoding="utf-8"))
    grab_xyz = np.asarray(tj["grasp"]["xyz_mm"], dtype=float)
    say("=== 分步抓取 ===")
    say("视觉抓取点 [mm]:", grab_xyz.round(2).tolist(), "(Z 未验证)")

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)

    state = mz.checked_state(robot)
    abc = state["cartesian_orientation"]
    say("起点 [mm]:", (1000 * np.asarray(state["cartesian_position"])).round(2).tolist())
    say("保持姿态 ABC [deg]:", np.degrees(abc).round(2).tolist())

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "直线运动")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度")

    # 第一步：XY 对位，Z 保持当前高度。
    current = np.asarray(state["cartesian_position"]) * 1000.0
    approach = np.array([grab_xyz[0], grab_xyz[1], current[2]])
    move_stepped(robot, approach, abc, "XY 对位")

    # 第二步：保守下降 30mm。
    descend = approach + [0, 0, -30]
    move_stepped(robot, descend, abc, "保守下降")

    final = mz.checked_state(robot)
    say("当前 TCP [mm]:", (1000 * np.asarray(final["cartesian_position"])).round(2).tolist())
    say("夹爪开度 [%]:", grasp_run.opening_percent())
    say("暂停：核对位置后再闭合")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "grasp_stepped.log").write_text("\n".join(log), encoding="utf-8")
