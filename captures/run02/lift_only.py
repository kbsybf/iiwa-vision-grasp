"""从当前抓取位只续做抬升，不重抓、不复位、不张爪。

前置：夹爪仍夹着物体（开度稳定在中间值）、机器人静止在抓取位、柜侧应用已重启。
"""
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz
import gripper
import gripper_init
import statecheck
from libiiwa import (ControlInterface, ControlMode, ExecutionType,
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION

log = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    log.append(line)


def metrics(st):
    q = np.degrees(np.asarray(st["joint_position"], dtype=float))
    from scipy.spatial.transform import Rotation as R
    a, b, c = np.asarray(st["cartesian_orientation"], dtype=float)
    z = R.from_euler("xyz", [c, b, a]).apply([0, 0, 1])
    tilt = np.degrees(np.arccos(np.clip(abs(z[2]), -1, 1)))
    return q, z, tilt, 1000 * np.asarray(st["cartesian_position"]), np.asarray(st["cartesian_orientation"], dtype=float)


def cart_step(robot, target_m, abc, tag, timeout=60.0):
    deadline = monotonic() + timeout
    mz.require_accepted(robot.command_cartesian_pose(target_m, abc), f"下发 {tag}")
    last = None
    while monotonic() < deadline:
        st = robot.get_state(refresh=True)
        now = 1000 * np.asarray(st["cartesian_position"])
        err = float(np.linalg.norm(now - 1000 * target_m))
        last = (st, err)
        if err <= 1.5 and not st["has_active_motion"]:
            return True, st, err
        sleep(0.15)
    st, err = last
    return False, st, err


try:
    say("=== 从抓取位续做抬升（不重抓）===")

    before_open = gripper.opening_percent()
    say("抬升前夹爪开度 =", before_open, "%")
    if before_open >= 95:
        raise RuntimeError("夹爪已张开，物体可能已掉落，停止抬升")
    if not gripper_init.query_status():
        raise RuntimeError("夹爪未初始化，先处理再抬升")

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION)
    robot._communication.set_timeout(30.0)

    st = robot.get_state(refresh=True)
    problems = statecheck.problems(st)
    if problems:
        raise RuntimeError(f"状态自检未通过: {problems}")
    if st["last_error"].name != "NO_ERROR":
        raise RuntimeError(f"柜侧仍有错误 {st['last_error']}，请先重启 LibIiwa 应用")
    if st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError("机器人未在就绪静止状态")

    q, z, tilt, start_mm, abc = metrics(st)
    say("当前 TCP [mm]:", start_mm.round(2).tolist(), "tilt", round(tilt, 2))
    EXPECT = np.array([-357.8, 387.7, 228.1])
    dist = float(np.linalg.norm(start_mm - EXPECT))
    say("距上次抓取位", round(dist, 2), "mm")
    if dist > 25.0:
        raise RuntimeError(f"机器人不在预期抓取位（偏 {dist:.1f}mm），拒绝抬升")

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度 5mm/s")

    lift = start_mm + np.array([0, 0, 60.0])
    say("抬升目标 TCP [mm]:", lift.round(2).tolist())
    ok, st, err = cart_step(robot, lift / 1000.0, abc, "抬升60", timeout=90.0)
    say("抬升结果:", "到位" if ok else f"未到位 err={err:.2f}mm",
        "error=", st["last_error"], "active=", st["has_active_motion"])

    after_open = gripper.opening_percent()
    say("抬升后夹爪开度 =", after_open, "%")
    if after_open >= 95:
        say("警告：抬升后夹爪张开，物体可能已掉落")
    elif abs(after_open - before_open) > 5:
        say("警告：开度变化超过 5%，可能滑脱")
    else:
        say("开度未变，物体仍被夹持")
    say("续做抬升结束")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "lift_only.log").write_text("\n".join(log), encoding="utf-8")
