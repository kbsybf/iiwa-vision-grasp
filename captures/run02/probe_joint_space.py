"""关节空间探针：读七轴构型 + 验证关节 PTP 小步是否可执行。

第一段纯只读：关节角、限位余量、错误/就绪状态。
第二段在余量最大的轴上做 +2° 关节 PTP（安全小步），确认关节下发通道可用。
若第二段成功，即可用「关节空间 + 数值 IK」绕开笛卡尔 IK 顶限。
"""
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz
from libiiwa import (ControlInterface, ControlMode, ExecutionType,
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION
import statecheck

HERE = Path(__file__).resolve().parent
log = []
STEP_DEG = 2.0


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


try:
    say("=== 关节空间探针 ===")
    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION)
    robot._communication.set_timeout(10.0)

    st = robot.get_state(refresh=True)
    problems = statecheck.problems(st)
    say("状态自检:", problems if problems else "通过")
    for line in statecheck.describe(st):
        say(line)

    q0 = np.asarray(st["joint_position"], dtype=float)
    p0_mm = np.asarray(st["cartesian_position"], dtype=float) * 1000.0
    margins = [statecheck.JOINT_LIMIT_DEG[i] - abs(np.degrees(q0[i])) for i in range(7)]
    say("各轴限位余量 [deg]:", [round(m, 1) for m in margins])
    say(f"最紧的轴: A{int(np.argmin(margins)) + 1}，余量 {min(margins):.1f} deg")
    say("error=%s ready=%s active=%s condition=%s" % (
        st["last_error"], st["is_ready_to_move"],
        st["has_active_motion"], st["has_fired_condition"]))

    if problems:
        raise RuntimeError("状态自检未通过，先排查配置/回连")
    if st["last_error"].name != "NO_ERROR":
        raise RuntimeError(f"柜侧已有错误 {st['last_error']}，需重启应用")
    if st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError("机器人未在就绪静止状态")

    probe_axis = int(np.argmax(margins))
    say(f"探针：对余量最大的 A{probe_axis + 1} 做 +{STEP_DEG} deg 关节 PTP")
    qt = q0.copy()
    qt[probe_axis] += np.radians(STEP_DEG)

    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP 运动类型")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")

    mz.require_accepted(robot.command_joint_position(qt), f"下发 A{probe_axis + 1} +{STEP_DEG} deg")
    deadline = monotonic() + 30.0
    arrived = False
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            raise RuntimeError(f"关节 PTP 期间报错 {s['last_error']}")
        q_now = np.asarray(s["joint_position"], dtype=float)
        if not s["has_active_motion"] and np.max(np.abs(q_now - qt)) < np.radians(0.5):
            arrived = True
            st = s
            break
        sleep(0.1)
    if not arrived:
        raise RuntimeError("30s 内未确认关节 PTP 到位")

    say("关节 PTP 小步成功")
    say("到位关节 [deg]:", np.degrees(np.asarray(st["joint_position"], dtype=float)).round(2).tolist())
    say("到位 TCP [mm]:", (1000 * np.asarray(st["cartesian_position"], dtype=float)).round(1).tolist())
    say("探针前 TCP [mm]:", p0_mm.round(1).tolist())
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "probe_joint_space.log").write_text("\n".join(log), encoding="utf-8")
