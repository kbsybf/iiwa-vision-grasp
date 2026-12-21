"""把工具 Z 转到垂直朝下（抓取所需），用最小旋转目标 + 六步插值。

ABC 约定统一用 scipy Euler 'xyz' 顺序 [C,B,A]（与 statecheck / 实测工具 Z 一致）。
目标：工具 Z = [0,0,-1]，由当前姿态最小旋转得到；位置保持在物块正上方不变。
每步 LIN 下发，避开柜侧对大角度转姿态的拒绝；失败时打印各轴余量。
"""
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz
from libiiwa import (ControlInterface, ControlMode, ExecutionType,
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION
import statecheck

HERE = Path(__file__).resolve().parent
STEPS = 6
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def abc_to_rot(abc):
    """KUKA ABC(rad) -> scipy Rotation，约定 xyz 顺序 [C,B,A]。"""
    a, b, c = np.asarray(abc, dtype=float)
    return R.from_euler("xyz", [c, b, a])


def rot_to_abc(rot):
    c, b, a = rot.as_euler("xyz")
    return np.array([a, b, c])


def wait_cartesian(robot, target_m, abc, timeout=60.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        if not s["is_ready_to_move"]:
            return False, s, "退出就绪"
        if not s["has_active_motion"] and mz.near_pose(s, target_m, abc):
            return True, s, "到位"
        sleep(0.15)
    return False, s, "超时"


try:
    say("=== 转工具朝下（最小旋转 + 六步插值）===")
    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION)
    robot._communication.set_timeout(10.0)

    st = robot.get_state(refresh=True)
    problems = statecheck.problems(st)
    if problems:
        raise RuntimeError(f"状态自检未通过: {problems}")
    if st["last_error"].name != "NO_ERROR":
        raise RuntimeError(f"柜侧已有错误 {st['last_error']}，需重启应用")
    if st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError("机器人未在就绪静止状态")
    for line in statecheck.describe(st):
        say(line)

    pos = np.asarray(st["cartesian_position"], dtype=float)
    abc_cur = np.asarray(st["cartesian_orientation"], dtype=float)
    say("起点 XYZ [mm]:", (1000 * pos).round(1).tolist())
    say("起点 ABC [deg]:", np.degrees(abc_cur).round(2).tolist())

    rot_cur = abc_to_rot(abc_cur)
    rz = rot_cur.apply([0, 0, 1])
    tz = np.array([0, 0, -1.0])
    say("起点 tool-Z:", np.round(rz, 3).tolist())
    tilt = np.degrees(np.arccos(np.clip(np.dot(rz, tz), -1, 1)))
    say(f"当前偏离竖直 {tilt:.1f} deg")

    axis = np.cross(rz, tz)
    if np.linalg.norm(axis) < 1e-6:
        say("工具已朝下，无需转动")
        robot.shutdown()
    else:
        axis = axis / np.linalg.norm(axis)
        ang = np.arccos(np.clip(np.dot(rz, tz), -1, 1))
        rot_tgt = R.from_rotvec(axis * ang) * rot_cur
        abc_tgt = rot_to_abc(rot_tgt)
        say("目标 ABC [deg]:", np.degrees(abc_tgt).round(2).tolist(), f"(转 {np.degrees(ang):.1f}deg)")

        mz.require_accepted(robot.set_tool(0), "选择 Gripper")
        mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
        mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
        mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN")
        mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
        mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度 5mm/s")

        sl = Slerp([0, 1], R.concatenate([rot_cur, rot_tgt]))

        for i in range(1, STEPS + 1):
            rot_i = sl(i / STEPS)
            abci = rot_to_abc(rot_i)
            z_i = rot_i.apply([0, 0, 1])
            say(f"[转姿态 {i}/{STEPS}] 目标 ABC {np.degrees(abci).round(1).tolist()} "
                f"tool-Z {np.round(z_i, 2).tolist()}")
            mz.require_accepted(robot.command_cartesian_pose(pos, abci), f"下发转姿态 {i}/{STEPS}")
            ok, st, msg = wait_cartesian(robot, pos, abci)
            say(f"[转姿态 {i}/{STEPS}] {msg}")
            if not ok:
                q_now = np.asarray(st["joint_position"], dtype=float) if st is not None else None
                if q_now is not None:
                    margins = [statecheck.JOINT_LIMIT_DEG[k] - abs(np.degrees(q_now[k])) for k in range(7)]
                    say(f"[转姿态 {i}/{STEPS}] 失败时余量 [deg]:", [round(m, 1) for m in margins])
                raise RuntimeError(f"转姿态 {i}/{STEPS} 失败: {msg}")

        st = robot.get_state(refresh=True)
        say("转姿态完成，最终 ABC [deg]:", np.degrees(st["cartesian_orientation"]).round(2).tolist())
        say("最终 tool-Z:", np.round(abc_to_rot(st["cartesian_orientation"]).apply([0, 0, 1]), 3).tolist())
        say("当前 TCP [mm]:", (1000 * np.asarray(st["cartesian_position"])).round(1).tolist())
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "rotate_down.log").write_text("\n".join(log), encoding="utf-8")
