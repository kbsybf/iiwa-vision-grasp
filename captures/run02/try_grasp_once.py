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

sys.path.insert(0, r"d:\iiwa-vision-grasp")
sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
from grasp.pose import pose_from_xyz_abc, tcp_from_tip, tip_from_tcp
import move_z_close_libiiwa as mz
import gripper
import gripper_init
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


def cart_step(robot, target_m, abc, tag, timeout=60.0):
    mz.require_accepted(robot.command_cartesian_pose(target_m, abc), f"下发 {tag}")
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        # 到位判定优先：LIN 运动收尾后 ready 标志可能复位为 False、active=False，
        # 但 TCP 已到目标位（near_pose 满足）。此时必须先认到位，否则把成功的
        # 最后一步误判成"退出就绪且已停止"（2026-12-22 下降 24/24 即此情况）。
        # is_ready=False 但仍在运动(active=True)是减速态，继续等。
        if not s["has_active_motion"] and mz.near_pose(s, target_m, abc):
            return True, s, "到位"
        if not s["is_ready_to_move"] and not s["has_active_motion"]:
            return False, s, "退出就绪且已停止"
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
            say(f"[{label} {i}/{n}] 失败详情: error={s['last_error']} ready={s['is_ready_to_move']} "
                f"active={s['has_active_motion']} condition={s['has_fired_condition']} "
                f"关节全余量={[round(x,1) for x in m]}")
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

    # 阶段0：完整 7 轴复位到已知安全构型（昨晚 XY 7/7 成功的构型）。
    # 只复位 A3/A5 会让 A4 等轴保持不确定的起点值，下降途中可能顶限（已实测 A4 余量 17→1.5° 报错）。
    # 固定全部 7 轴，消除起点姿态波动；该构型最小余量 19.8°(A5)，A4 余 34.6°，全部安全。
    SAFE_JOINTS_DEG = np.array([125.91, 16.28, 7.48, -85.36, 150.25, -79.18, -90.0])
    say("阶段0: 关节 PTP 完整复位到安全构型", SAFE_JOINTS_DEG.tolist())
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")
    qt = np.radians(SAFE_JOINTS_DEG)
    ok, st, msg = joint_ptp(robot, qt, "完整复位 7 轴")
    say("阶段0:", msg)
    if not ok:
        raise RuntimeError(f"复位失败: {msg}")
    q, m, tilt, z, xyz, abc = metrics(st)
    say("复位后 XYZ [mm]:", (1000 * xyz).round(1).tolist(), "tilt", round(tilt, 1))
    say("复位后关节 [deg]:", q.round(1).tolist(), "全余量", [round(x, 1) for x in m])
    if min(m) < 10.0:
        raise RuntimeError(f"复位后仍有轴余量不足 {min(m):.1f}deg")

    # 阶段1：确保夹爪已初始化（状态位0时只回ACK不执行动作，必须先初始化+稳定）
    say("阶段1: 检查夹爪初始化状态")
    if not gripper_init.query_status():
        say("夹爪未初始化，下发初始化帧")
        ok_g, msg_g = gripper_init.initialize()
        say("夹爪初始化:", ok_g, msg_g)
        if not ok_g:
            raise RuntimeError(f"夹爪初始化失败: {msg_g}")
        sleep(1.0)   # 初始化后再稳定一下，避免紧接查询超时（实测延迟）
    else:
        say("夹爪已初始化")
    sleep(0.5)
    before = gripper.opening_percent()
    say("阶段1: 张开夹爪（当前开度", before, "%）")
    if before >= 95:
        say("夹爪已是张开状态，跳过张开指令")
    else:
        gripper.set_and_verify_opening(gripper.OPEN)
        say("夹爪开度", before, "->", gripper.opening_percent(), "%")

    # 正确的姿态补偿（grasp.pose.tcp_from_tip，已单测）：
    #   TCP = 抓取系原点 + R_tool @ tcp_offset
    # 抓取系原点(夹爪尖端)要落在 P = surface + 沿接近方向下压 depth_mm。
    # 故 TCP 目标 = P + R_tool @ tcp_offset。tcp_offset 的 Z=-L 已被 R_tool 旋转计入，
    # 绝不能再额外叠加 L×z（那样杆长算两遍，TCP 会悬高 200mm）。
    approach_dir = z                                    # 工具Z(单位向量，朝下为负Z)，由当前 abc 算出
    grab_point = surface + approach_dir * depth_mm
    t_world_tcp = tcp_from_tip(grab_point, abc, t_grasp_tcp)
    tcp_goal = t_world_tcp[:3, 3]
    # 独立核对：用正向公式把 TCP 目标反推回尖端，应等于 grab_point
    tip_back = tip_from_tcp(t_world_tcp, t_grasp_tcp)
    err = float(np.linalg.norm(tip_back - grab_point))
    say("复位后工具Z方向:", z.round(3).tolist(), f"tilt={tilt:.1f}deg")
    say("下压抓取点 P [mm]:", grab_point.round(1).tolist())
    say("补偿后 TCP 目标 [mm]:", tcp_goal.round(1).tolist())
    say("正向反推尖端 [mm]:", tip_back.round(2).tolist(), f"误差 {err:.3f} mm")
    if err > 1.0:
        raise RuntimeError(f"补偿几何自检失败 err={err:.2f}mm")

    # 安全闸门：尖端目标 Z 必须 >= 物块表面 Z - 12mm。
    # 不依赖桌面估计(surface_height 口径不稳)，直接以表面为基准。
    # 允许 depth<=12mm(斜27°时下探约10.7mm，尖端Z~39mm，离桌面~33mm)，让指尖探到方块中部再闭合；
    # 2026-12-16 曾因 depth=20(旧表面下尖端Z~14mm)触碰桌面并按急停，此闸门仍拦截该类指令。
    tip_min_z = surface[2] - 12.0
    say(f"安全闸门: 物块表面Z={surface[2]:.1f}mm, 尖端目标Z={grab_point[2]:.1f}mm, 下限={tip_min_z:.1f}mm")
    if grab_point[2] < tip_min_z:
        raise RuntimeError(f"安全中止：尖端目标Z={grab_point[2]:.1f}mm 低于下限{tip_min_z:.1f}mm，"
                           f"再下降会碰桌面。请把 grasp_depth_mm 调小或重新标定抓取点。")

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
            # 阶段4：闭合（用抓取系反推独立核对尖端实际落点）
            q, m, tilt, z, xyz, abc = metrics(st)
            tcp_now = pose_from_xyz_abc(1000 * xyz, abc)
            tip_now = tip_from_tcp(tcp_now, t_grasp_tcp)
            say("下降到位 TCP [mm]:", (1000 * xyz).round(1).tolist())
            say("下降到位尖端 [mm]:", tip_now.round(1).tolist(),
                "距抓取点", round(float(np.linalg.norm(tip_now - grab_point)), 1), "mm")
            say("阶段4: 闭合夹爪")
            gripper.set_and_verify_opening(gripper.CLOSE)
            say("闭合后开度:", gripper.opening_percent(), "%")
            sleep(1.0)
            # 阶段5：抬升。低位抓取时 A4 逼近下限（曾余 0.7°），LIN 抬升会触发
            # Error.ASYNCHRONOUS_MOTION_ERROR 拒绝运动。改用关节 PTP 回到阶段0 的
            # SAFE 构型：姿态同为 27°倾角（不改变夹持方向，物体不易滑脱），TCP 抬到
            # 高位 Z≈571，且该构型各轴余量充足。抬升后再按需要 LIN 到放置位。
            say("阶段5: 关节 PTP 抬升回安全高位构型")
            mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
            mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "抬升关节速度 5%")
            ok, st, _ = joint_ptp(robot, np.radians(SAFE_JOINTS_DEG), "抬升回安全位")
            say("抬升", "完成" if ok else "失败", "最终 XYZ",
                (1000 * np.asarray(st["cartesian_position"])).round(1).tolist(),
                "error=", st["last_error"])
            say("抬升后开度:", gripper.opening_percent(), "%")
            say("抓取尝试结束（是否抓到以现场目视为准）")
            robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "try_grasp_once.log").write_text("\n".join(log), encoding="utf-8")
