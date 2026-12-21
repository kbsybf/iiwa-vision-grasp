import sys
import json
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation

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
    target_json = json.loads((HERE / "target.json").read_text(encoding="utf-8"))
    steps = target_json["plan"]["steps"]
    pre = next(s for s in steps if s["name"] == "pre_grasp")
    grab_xyz = np.asarray(pre["target_mm"], dtype=float)      # World mm
    abc = np.asarray(pre["abc_rad"], dtype=float)
    pose_xyz = grab_xyz + [0, 0, 50]                           # pre_grasp 上方 50 mm

    say("=== 摆位运动 ===")
    say("目标 XYZ [mm]:", pose_xyz.round(2).tolist())
    say("目标 ABC [rad]:", abc.tolist())
    say("速度: 5 mm/s，姿态从当前转到 plan 姿态")

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)

    state = mz.checked_state(robot)
    start = state["cartesian_position"]
    say("起点 XYZ [mm]:", (1000 * start).round(2).tolist())
    say("错误码:", state["last_error"])

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "直线运动")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "设置速度")

    target_m = pose_xyz / 1000.0
    mz.require_accepted(robot.command_cartesian_pose(target_m, abc), "下发摆位运动")

    deadline = monotonic() + 120
    arrived = False
    while monotonic() < deadline:
        state = mz.checked_state(robot)
        if not state["is_ready_to_move"]:
            raise RuntimeError("运动期间机械臂退出就绪状态")
        if not state["has_active_motion"] and mz.near_pose(state, target_m, abc):
            arrived = True
            break
        sleep(0.2)
    if not arrived:
        raise RuntimeError("120 秒内未确认摆位到位")

    say("摆位完成")
    say("到位 XYZ [mm]:", (1000 * state["cartesian_position"]).round(2).tolist())
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "pose.log").write_text("\n".join(log), encoding="utf-8")
