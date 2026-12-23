"""收尾：把夹着的方块放回桌面 → 张开夹爪 → PTP 回安全初始构型。

不重抓、不做放置规划。前置：夹爪夹着方块、机器人静止在抬升位。
"""
import struct
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz
import gripper
import gripper_init
import statecheck
from libiiwa import (ControlInterface, ControlMode, ExecutionType,
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION

SAFE_JOINTS_DEG = np.array([125.91, 16.28, 7.48, -85.36, 150.25, -79.18, -90.0])
EXPECT_TCP = np.array([-354.6, 390.9, 279.2])   # 上次抬升位 TCP
log = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    log.append(line)


def get_state(robot, retries=8):
    """运动中偶发短包(struct.unpack 报 buffer 不足)，重试读取而非崩溃。"""
    for i in range(retries):
        try:
            return robot.get_state(refresh=True)
        except struct.error:
            if i == retries - 1:
                raise
            sleep(0.1)
    return robot.get_state(refresh=True)


def cart_step(robot, target_mm, abc, tag, timeout=60.0):
    deadline = monotonic() + timeout
    mz.require_accepted(robot.command_cartesian_pose(target_mm / 1000.0, abc), f"下发 {tag}")
    last = None
    while monotonic() < deadline:
        st = get_state(robot)
        now = 1000 * np.asarray(st["cartesian_position"], dtype=float)
        err = float(np.linalg.norm(now - target_mm))
        last = (st, err)
        if err <= 1.5 and not st["has_active_motion"]:
            return True, st, err
        sleep(0.15)
    st, err = last
    return False, st, err


def joint_ptp(robot, qt, tag, timeout=60.0):
    mz.require_accepted(robot.command_joint_position(qt), f"下发 {tag}")
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        st = get_state(robot)
        q = np.asarray(st["joint_position"], dtype=float)
        if not st["has_active_motion"] and np.max(np.abs(q - qt)) < np.radians(0.5):
            return True, st
        sleep(0.1)
    return False, st


try:
    say("=== 收尾：放回方块 → 张开夹爪 → 回初始位 ===")
    before = gripper.opening_percent()
    say("夹爪开度 =", before, "%")
    if before >= 95:
        say("夹爪已是张开状态，方块可能已不在夹持中；仍继续回初始位")
    if not gripper_init.query_status():
        raise RuntimeError("夹爪未初始化，先处理再收尾")

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION)
    robot._communication.set_timeout(30.0)

    st = get_state(robot)
    problems = statecheck.problems(st)
    if problems:
        raise RuntimeError(f"状态自检未通过: {problems}")
    if st["last_error"].name != "NO_ERROR":
        raise RuntimeError(f"柜侧仍有错误 {st['last_error']}，请先重启 LibIiwa 应用")
    if st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError("机器人未在就绪静止状态")

    cur = 1000 * np.asarray(st["cartesian_position"], dtype=float)
    a, b, c = np.asarray(st["cartesian_orientation"], dtype=float)
    abc = np.array([c, b, a])
    say("当前 TCP =", cur.round(1).tolist())
    dist = float(np.linalg.norm(cur - EXPECT_TCP))
    say("距上次抬升位 =", round(dist, 2), "mm")
    if dist > 60.0:
        raise RuntimeError(f"机器人不在预期抬升位（偏 {dist:.1f}mm），拒绝收尾")

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "下降速度 5mm/s")

    if before < 95:
        # 先把方块降到桌面（方块被提起约 60mm），避免张开时从高处掉落弹跳
        down = cur + np.array([0.0, 0.0, -60.0])
        say("下降放回方块，目标 TCP =", down.round(1).tolist())
        ok, st, err = cart_step(robot, down, abc, "放回下降")
        say("放回下降:", "到位" if ok else f"未到位 err={err:.2f}")
        if not ok:
            raise RuntimeError("放回下降未到位，停止收尾")
        cur = 1000 * np.asarray(st["cartesian_position"], dtype=float)

    say("张开夹爪")
    gripper.set_and_verify_opening(gripper.OPEN)
    say("张开后开度 =", gripper.opening_percent(), "%")

    # 抬离方块一点再走关节，避免夹爪蹭到方块
    up = 1000 * np.asarray(st["cartesian_position"], dtype=float) + np.array([0.0, 0.0, 20.0])
    ok, st, err = cart_step(robot, up, abc, "张开后抬离")
    say("张后抬离:", "到位" if ok else f"未到位 err={err:.2f}")

    say("PTP 回安全初始构型", SAFE_JOINTS_DEG.tolist())
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")
    ok, st = joint_ptp(robot, np.radians(SAFE_JOINTS_DEG), "回初始位")
    q = np.degrees(np.asarray(st["joint_position"], dtype=float))
    say("回初始位:", "到位" if ok else "未到位", "关节 =", q.round(1).tolist())

    say("收尾完成；最终开度 =", gripper.opening_percent(), "%")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "end_session.log").write_text("\n".join(log), encoding="utf-8")
