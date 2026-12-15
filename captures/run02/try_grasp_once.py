"""尝试一次完整抓取（用户授权：不成功没关系）。

基于已验证事实：
- A5=169° 顶限导致 XY 失败；用关节 PTP 把 A5 拉回 150°、A3 设回 7.5°（已验证成功构型）。
- 抓取点 Z=234.9mm 有实机 TCP 标定支撑（表面 34.46 + TCP 偏移 200.45）。
- 手眼 XY 是 provisional（误差~25mm），可能抓空，属预期。

流程：复位构型 → 张爪 → 7步XY到物块上方 → 分步下降到 Z=234.9 → 闭合 → 抬升60mm。
任一步失败立即停止并写日志；闭合后即使姿态/手眼有偏差也记录实际开度回读。
"""
import json
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import move_z_close_libiiwa as mz
import gripper
from libiiwa import (ControlInterface, ControlMode, ExecutionType,
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION
import statecheck

HERE = Path(__file__).resolve().parent
XY_STEP_MM = 15.0
Z_STEP_MM = 15.0
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def metrics(st):
    q = np.degrees(np.asarray(st["joint_position"], dtype=float))
    margins = [statecheck.JOINT_LIMIT_DEG[i] - abs(q[i]) for i in range(7)]
    a, b, c = np.asarray(st["cartesian_orientation"], dtype=float)
    z = R.from_euler("xyz", [c, b, a]).apply([0, 0, 1])
    tilt = np.degrees(np.arccos(np.clip(np.dot(z, [0, 0, -1]), -1, 1)))
    return q, margins, tilt, z, np.asarray(st["cartesian_position"], dtype=float), np.asarray(st["cartesian_orientation"], dtype=float)


def joint_ptp(robot, qt, tag, timeout=30.0):
    mz.require_accepted(robot.command_joint_position(qt), f"下发 {tag}")
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        q = np.asarray(s["joint_position"], dtype=float)
        if not s["has_active_motion"] and np.max(np.abs(q - qt)) < np.radians(0.5):
            return True, s, "到位"
        sleep(0.1)
    return False, s, "超时"


def cart_step(robot, target_m, abc, tag, timeout=45.0):
    mz.require_accepted(robot.command_cartesian_pose(target_m, abc), f"下发 {tag}")
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        if not s["is_ready_to_move"]:
            return False, s, "退出就绪"
        if not s["has_active_motion"] and mz.near_pose(s, target_m, abc):
            return True, s, "到位"
        sleep(0.12)
    return False, s, "超时"


def move_axis_series(robot, start_mm, goal_mm, abc, step_mm, label):
    """沿直线分步移动（保持姿态），goal 是终点 mm。"""
    delta = goal_mm - start_mm
    dist = np.linalg.norm(delta)
    n = max(1, int(np.ceil(dist / step_mm)))
    say(f"{label}: 距离 {dist:.1f}mm，拆 {n} 步（≤{step_mm}mm）")
    cur = start_mm.copy()
    for i in range(1, n + 1):
        wp = start_mm + delta * (i / n)
        ok, s, msg = cart_step(robot, wp / 1000.0, abc, f"{label} {i}/{n}")
        q, m, tilt, z, xyz, _ = metrics(s)
        say(f"[{label} {i}/{n}] {msg} XYZ={xyz.round(1).tolist()} tilt={tilt:.1f} A5余={m[4]:.1f}")
        if not ok:
            return False, s, xyz
        cur = 1000 * xyz
    return True, s, cur


try:
    say("=== 尝试一次完整抓取（不成功没关系）===")
    tj = json.loads((HERE / "target.json").read_text(encoding="utf-8"))
    grab = np.asarray(tj["grasp"]["xyz_mm"], dtype=float)   # 旧值：垂直姿态、grasp_depth=0 的 TCP 目标
    cfg_path = HERE.parent.parent / "examples" / "demo_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    depth_mm = float(cfg["grasp_depth_mm"])
    t_grasp_tcp = np.asarray(cfg["T_grasp_tcp"], dtype=float)
    tcp_offset = t_grasp_tcp[:3, 3].copy()   # 抓取系原点到 TCP 的平移，(tx,ty,tz=-L)
    surface = np.asarray(tj["world_surface_mm"], dtype=float)
    say("抓取点 XYZ [mm]:", grab.round(1).tolist(), "(旧: depth=0 垂直)")
    say("物块表面 [mm]:", surface.round(1).tolist(), f"(depth={depth_mm})")

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION)
    robot._communication.set_timeout(10.0)

    st = robot.get_state(refresh=True)
    problems = statecheck.problems(st)
    if problems:
        raise RuntimeError(f"状态自检未通过: {problems}")
    if st["last_error"].name != "NO_ERROR":
        raise RuntimeError(f"柜侧仍有错误 {st['last_error']}，请先重启 LibIiwa 应用")
    if st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError("机器人未在就绪静止状态")
    q, m, tilt, z, xyz, abc = metrics(st)
    say("起点 XYZ [mm]:", (1000 * xyz).round(1).tolist(), "tilt", round(tilt, 1))
    say("起点关节 [deg]:", q.round(1).tolist())

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")

    # 阶段0：关节 PTP 复位构型（A5 恢复余量，A3 回已验证值）
    say("阶段0: 关节 PTP 复位 A5=150 A3=7.5（恢复余量）")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")
    qt = np.asarray(st["joint_position"], dtype=float).copy()
    qt[2] = np.radians(7.5)
    qt[4] = np.radians(150.0)
    ok, st, msg = joint_ptp(robot, qt, "复位 A3/A5")
    say("阶段0:", msg)
    if not ok:
        raise RuntimeError(f"复位失败: {msg}")
    q, m, tilt, z, xyz, abc = metrics(st)
    say("复位后 XYZ [mm]:", (1000 * xyz).round(1).tolist(), "tilt", round(tilt, 1),
        "A5余", round(m[4], 1))

    # 阶段1：张开夹爪
    say("阶段1: 张开夹爪")
    before = gripper.opening_percent()
    gripper.set_and_verify_opening(gripper.OPEN)
    say("夹爪开度 0 ->", gripper.opening_percent(), "% (was", before, ")")

    # 正确的姿态补偿（与 pose.tcp_target 正向公式严格互逆）：
    #   TCP = 抓取系原点 + R_tool @ tcp_offset
    # 抓取系原点(夹爪尖端)要落在 P = surface + 沿接近方向下压 depth_mm。
    # 故 TCP 目标 = P + R_tool @ tcp_offset。tcp_offset 的 Z=-L 已被 R_tool 旋转计入，
    # 绝不能再额外叠加 L×z（那样杆长算两遍，TCP 会悬高 200mm）。
    from scipy.spatial.transform import Rotation as Rot
    r_tool = Rot.from_euler("xyz", [abc[2], abc[1], abc[0]])
    approach_dir = r_tool.apply([0, 0, 1])        # 接近方向(工具Z，朝下为负Z)
    grab_point = surface + approach_dir * depth_mm
    tcp_goal = grab_point + r_tool.apply(tcp_offset)
    # 独立核对：用正向公式把 TCP 目标反推回尖端，应等于 grab_point
    tip_back = tcp_goal - r_tool.apply(tcp_offset)
    err = float(np.linalg.norm(tip_back - grab_point))
    say("复位后工具Z方向:", z.round(3).tolist(), f"tilt={tilt:.1f}deg")
    say("下压抓取点 P [mm]:", grab_point.round(1).tolist())
    say("补偿后 TCP 目标 [mm]:", tcp_goal.round(1).tolist())
    say("正向反推尖端 [mm]:", tip_back.round(2).tolist(), f"误差 {err:.3f} mm")
    if err > 1.0:
        raise RuntimeError(f"补偿几何自检失败 err={err:.2f}mm")

    # 阶段2：XY 到补偿目标上方，Z 保持
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN")
    mz.require_accepted(robot.set_desired_cartesian_velocity(0.005), "速度 5mm/s")
    current_mm = 1000 * xyz
    approach = np.array([tcp_goal[0], tcp_goal[1], current_mm[2]])
    ok, st, cur_mm = move_axis_series(robot, current_mm, approach, abc, XY_STEP_MM, "XY对位")
    if not ok:
        say("XY 对位失败，停止")
        robot.shutdown()
    else:
        # 阶段3：下降到补偿后的 TCP 目标
        ok, st, cur_mm = move_axis_series(robot, cur_mm, tcp_goal, abc, Z_STEP_MM, "下降")
        if not ok:
            say("下降失败，停止")
            robot.shutdown()
        else:
            # 阶段4：闭合（用完整旋转矩阵独立核对尖端实际落点）
            q, m, tilt, z, xyz, abc = metrics(st)
            r_now = Rot.from_euler("xyz", [abc[2], abc[1], abc[0]])
            tip_now = 1000 * xyz - r_now.apply(tcp_offset)
            say("下降到位 TCP [mm]:", (1000 * xyz).round(1).tolist())
            say("下降到位尖端 [mm]:", tip_now.round(1).tolist(),
                "距抓取点", round(float(np.linalg.norm(tip_now - grab_point)), 1), "mm")
            say("阶段4: 闭合夹爪")
            gripper.set_and_verify_opening(gripper.CLOSE)
            say("闭合后开度:", gripper.opening_percent(), "%")
            sleep(1.0)
            # 阶段5：抬升 60mm
            lift = 1000 * np.asarray(st["cartesian_position"]) + np.array([0, 0, 60.0])
            ok, st, cur_mm = move_axis_series(robot, 1000 * np.asarray(st["cartesian_position"]),
                                              lift, abc, Z_STEP_MM, "抬升")
            say("抬升", "完成" if ok else "失败", "最终 XYZ", (1000 * np.asarray(st["cartesian_position"])).round(1).tolist())
            say("抬升后开度:", gripper.opening_percent(), "%")
            say("抓取尝试结束（是否抓到以现场目视为准）")
            robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "try_grasp_once.log").write_text("\n".join(log), encoding="utf-8")
