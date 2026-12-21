"""只读诊断：读取当前七轴构型，判断轴限余量，为关节空间规划提供依据。

不下发任何运动、不清错误、不改任何配置，只连上柜子读一帧状态。
"""
import json
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
from libiiwa import LibIiwa
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION
import statecheck

HERE = Path(__file__).resolve().parent
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


try:
    say("=== 只读关节构型诊断（不下发运动）===")
    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION)
    robot._communication.set_timeout(10.0)

    state = robot.get_state(refresh=True)

    problems = statecheck.problems(state)
    say("状态自检:", problems if problems else "通过")
    for line in statecheck.describe(state):
        say(line)

    joints_deg = np.degrees(np.asarray(state["joint_position"], dtype=float))
    limits = statecheck.JOINT_LIMIT_DEG
    margins = [limits[i] - abs(joints_deg[i]) for i in range(7)]
    say("各轴绝对角 [deg]:", joints_deg.round(2).tolist())
    say("各轴标称限位 [deg]:", list(limits))
    say("各轴限位余量 [deg]:", [round(m, 1) for m in margins])
    weakest = int(np.argmin(margins))
    say(f"最紧的轴: A{weakest + 1}，余量 {margins[weakest]:.1f} deg")

    say("error=%s ready=%s active_motion=%s condition=%s" % (
        state["last_error"], state["is_ready_to_move"],
        state["has_active_motion"], state["has_fired_condition"]))
    say("关节速度 [deg/s]:", np.degrees(np.asarray(state["joint_velocity"], dtype=float)).round(2).tolist())
    say("关节力矩 [Nm]:" , np.asarray(state["joint_torque"], dtype=float).round(2).tolist())

    tj = json.loads((HERE / "target.json").read_text(encoding="utf-8"))
    grab = np.asarray(tj["grasp"]["xyz_mm"], dtype=float)
    cur = np.asarray(state["cartesian_position"], dtype=float) * 1000.0
    say("当前 TCP [mm]:", cur.round(1).tolist())
    say("抓取点 XYZ [mm]:", grab.round(1).tolist())
    say("到抓取点位移 XYZ [mm]:", (grab - cur).round(1).tolist())
    say("当前 ABC [deg]:", np.degrees(state["cartesian_orientation"]).round(2).tolist())
    say("目标 ABC [deg]:", np.degrees(tj["grasp"]["abc_rad"]).round(2).tolist())

    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "diagnose_joints.log").write_text("\n".join(log), encoding="utf-8")
