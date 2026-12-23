"""高空安全分步摆正脚本：把 27° 倾斜的工具姿态平滑旋转到竖直顶抓（tool +Z = World -Z）。

为什么需要它
------------
现场 SAFE 构型相对竖直倾斜约 27.1°，导致 AG-95 全张开时左右两指天然相差约 43 mm 高度、
四连杆张开缩短引入斜向横移、夹持时产生翻转力矩易滑脱。

本脚本在安全高位（默认法兰 Z >= 350 mm，保证 200 mm 夹爪远离桌面）保持法兰 XYZ 不动，
用四元数球面插值（SLERP）按每步 <= max_step_deg（默认 5°）平滑消除倾角，保留当前腕部
yaw 避免无谓大角度扭腕；每步复核关节余量，默认只预览不下发，需 --execute 与 RUN 确认。
完成后打印可直接复制进 --home-joints 与 examples/demo_config.json 的竖直 SAFE 读数。
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import comm_guard  # noqa: E402
import grasp_run  # noqa: E402
import netwait  # noqa: E402
import statecheck  # noqa: E402
from grasp.pose import (euler_zyx, nearest_vertical_abc,  # noqa: E402
                        tilt_from_vertical_deg, tool_rotation)
from libiiwa import (ControlInterface, ControlMode, ExecutionType,  # noqa: E402
                     LibIiwa, MotionType)
from move_z_close_libiiwa import (PC_IP, PC_PORT, checked_state,  # noqa: E402
                                  require_accepted)
from netcfg import DOUBLE_PRECISION  # noqa: E402

MIN_ALIGN_Z_MM = 350.0
MIN_JOINT_MARGIN_DEG = 10.0
DEFAULT_MAX_STEP_DEG = 5.0
ALIGN_TOL_DEG = 0.5
STEP_TIMEOUT_S = 30.0


def plan_vertical_steps(state, max_step_deg=DEFAULT_MAX_STEP_DEG, yaw_deg=None,
                        min_z_mm=MIN_ALIGN_Z_MM):
    """基于当前状态规划分步摆正序列；不合法直接抛错，不发任何指令。"""
    if not np.isfinite(max_step_deg) or max_step_deg <= 0:
        raise ValueError("max_step_deg 必须是正数")
    if not np.isfinite(min_z_mm) or min_z_mm < 0:
        raise ValueError("min_z_mm 不能为负")
    problems = statecheck.problems(state)
    if problems:
        raise RuntimeError("当前状态未通过自检：" + "; ".join(problems))

    xyz_mm = (1000.0 * np.asarray(state["cartesian_position"], dtype=float)).tolist()
    if xyz_mm[2] < min_z_mm:
        raise RuntimeError(
            f"当前法兰高度 Z={xyz_mm[2]:.1f} mm 低于安全旋转高度 {min_z_mm:.0f} mm："
            "先抬升到高空再摆正，避免 200 mm 夹爪摆动碰桌")

    margins = grasp_run.joint_margins_deg(state)
    if min(margins) < MIN_JOINT_MARGIN_DEG:
        raise RuntimeError(f"当前关节余量仅 {min(margins):.1f}°，低于 {MIN_JOINT_MARGIN_DEG:g}° 安全下限")

    start_abc = [float(v) for v in state["cartesian_orientation"]]
    start_tilt = tilt_from_vertical_deg(start_abc)
    if yaw_deg is None:
        target_info = nearest_vertical_abc(start_abc)
        target_abc = target_info["abc_rad"]
        target_yaw = target_info["yaw_deg"]
        rotation_deg = target_info["rotation_deg"]
    else:
        if not np.isfinite(yaw_deg):
            raise ValueError("yaw_deg 必须是有限数值")
        r_start = Rotation.from_euler("ZYX", start_abc)
        r_target = Rotation.from_matrix(tool_rotation(float(yaw_deg)))
        target_abc = euler_zyx(r_target.as_matrix())
        target_yaw = float(yaw_deg)
        rotation_deg = float(np.degrees((r_start.inv() * r_target).magnitude()))

    if rotation_deg <= ALIGN_TOL_DEG:
        return {
            "xyz_mm": xyz_mm,
            "start_abc_rad": start_abc,
            "start_tilt_deg": round(start_tilt, 2),
            "target_abc_rad": target_abc,
            "target_yaw_deg": round(target_yaw, 2),
            "rotation_deg": round(rotation_deg, 2),
            "already_vertical": True,
            "steps": [],
        }

    num_steps = max(1, int(math.ceil(rotation_deg / float(max_step_deg))))
    r_start = Rotation.from_euler("ZYX", start_abc)
    r_target = Rotation.from_euler("ZYX", target_abc)
    slerp = Slerp([0.0, 1.0], Rotation.concatenate([r_start, r_target]))
    steps = []
    for idx in range(1, num_steps + 1):
        frac = idx / num_steps
        rot = slerp(frac)
        abc = euler_zyx(rot.as_matrix())
        steps.append({
            "step": idx,
            "abc_rad": abc,
            "tilt_deg": round(tilt_from_vertical_deg(abc), 2),
        })
    return {
        "xyz_mm": xyz_mm,
        "start_abc_rad": start_abc,
        "start_tilt_deg": round(start_tilt, 2),
        "target_abc_rad": target_abc,
        "target_yaw_deg": round(target_yaw, 2),
        "rotation_deg": round(rotation_deg, 2),
        "already_vertical": False,
        "steps": steps,
    }


def execute_alignment(robot, execute=False, tool_index=0, max_step_deg=DEFAULT_MAX_STEP_DEG,
                      yaw_deg=None, speed_mm_s=10.0, min_z_mm=MIN_ALIGN_Z_MM):
    """预览或执行分步摆正；返回最终状态字典（预览或取消时返回 None）。"""
    state = checked_state(robot)
    if state["has_active_motion"]:
        raise RuntimeError("机械臂正在运动")
    plan_info = plan_vertical_steps(
        state, max_step_deg=max_step_deg, yaw_deg=yaw_deg, min_z_mm=min_z_mm)

    print(f"当前法兰 XYZ [mm]: {[round(v, 1) for v in plan_info['xyz_mm']]}")
    print(f"当前姿态 ABC [rad]: {[round(v, 4) for v in plan_info['start_abc_rad']]} "
          f"(倾角 {plan_info['start_tilt_deg']:.2f}°)")
    print(f"目标竖直姿态 ABC [rad]: {[round(v, 4) for v in plan_info['target_abc_rad']]} "
          f"(yaw={plan_info['target_yaw_deg']:.2f}°, 总旋转 {plan_info['rotation_deg']:.2f}°)")

    if plan_info["already_vertical"]:
        print("当前姿态已在竖直顶抓容差内，无需旋转。")
        _print_ready_config(state)
        return state

    for item in plan_info["steps"]:
        print(f"  [{item['step']}/{len(plan_info['steps'])}] "
              f"ABC={[round(v, 4) for v in item['abc_rad']]}  倾角={item['tilt_deg']:.2f}°")

    if not execute:
        print("预览结束（未下发任何运动指令）。实机摆正请加 --execute 并输入 RUN。")
        return None

    if input("确认高空净空与运行模式后输入 RUN: ").strip().upper() != "RUN":
        print("已取消，未发送任何指令。")
        return None

    require_accepted(robot.set_tool(tool_index), "选择工具")
    require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "设置标准接口")
    require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "设置位置控制")
    require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "设置异步执行")
    require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "设置 LIN")
    require_accepted(robot.set_desired_cartesian_velocity(float(speed_mm_s) / 1000.0), "设置速度")

    xyz_m = np.asarray(plan_info["xyz_mm"], dtype=float) / 1000.0
    for item in plan_info["steps"]:
        step_abc = item["abc_rad"]
        try:
            require_accepted(
                robot.command_cartesian_pose(xyz_m, step_abc),
                f"下发摆正第 {item['step']}/{len(plan_info['steps'])} 步")
            state = grasp_run.wait_until(robot, xyz_m, step_abc, STEP_TIMEOUT_S)
            margins = grasp_run.joint_margins_deg(state)
            if min(margins) < MIN_JOINT_MARGIN_DEG:
                raise RuntimeError(
                    f"第 {item['step']} 步后关节余量仅 {min(margins):.1f}°，"
                    f"低于 {MIN_JOINT_MARGIN_DEG:g}° 下限，中止摆正")
        except (RuntimeError, KeyboardInterrupt):
            try:
                robot.command_stop()
            except Exception as error:
                print(f"停止请求未确认 {error}")
            raise

    print("摆正完成！")
    _print_ready_config(state)
    return state


def execute_joint_unwind(robot, target_joints_deg, execute=False, tool_index=0,
                         max_step_deg=10.0, min_z_mm=MIN_ALIGN_Z_MM):
    """高空分步关节 PTP 解开反折手腕并到位至竖直构型。"""
    state = checked_state(robot)
    if state["has_active_motion"]:
        raise RuntimeError("机械臂正在运动")
    problems = statecheck.problems(state)
    if problems:
        raise RuntimeError("当前状态未通过自检：" + "; ".join(problems))
    xyz_mm = (1000.0 * np.asarray(state["cartesian_position"], dtype=float)).tolist()
    if xyz_mm[2] < min_z_mm:
        raise RuntimeError(
            f"当前法兰高度 Z={xyz_mm[2]:.1f} mm 低于安全高度 {min_z_mm:.0f} mm，拒绝高空解腕")
    q0 = np.degrees(np.asarray(state["joint_position"], dtype=float))
    qt = np.asarray(target_joints_deg, dtype=float)
    deltas = qt - q0
    num_steps = max(1, int(math.ceil(float(np.max(np.abs(deltas))) / float(max_step_deg))))
    print(f"当前法兰 XYZ [mm]: {[round(v, 1) for v in xyz_mm]}")
    print(f"当前关节 [deg]: {np.round(q0, 2).tolist()}")
    print(f"目标关节 [deg]: {np.round(qt, 2).tolist()}")
    print(f"每轴变化 [deg]: {np.round(deltas, 2).tolist()} (按 <= {max_step_deg:g}°/步 分 {num_steps} 步，速度 5%)")

    if not execute:
        print("预览结束（未下发任何运动指令）。实机执行请加 --execute 并输入 RUN。")
        return None
    if input("确认高空净空、线束松弛与运行模式后输入 RUN: ").strip().upper() != "RUN":
        print("已取消，未发送任何指令。")
        return None

    require_accepted(robot.set_tool(tool_index), "选择工具")
    require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "设置标准接口")
    require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "设置位置控制")
    require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "设置异步执行")
    final_state = grasp_run.home_to_joints(robot, qt, max_step_deg=max_step_deg)
    print("高空分步关节摆正完成！")
    _print_ready_config(final_state)
    return final_state


def _print_ready_config(state):
    joints_deg = [round(float(v), 2) for v in np.degrees(state["joint_position"])]
    abc_rad = [round(float(v), 4) for v in state["cartesian_orientation"]]
    final_tilt = tilt_from_vertical_deg(abc_rad)
    nearest = nearest_vertical_abc(abc_rad)
    print(f"最终倾角: {final_tilt:.2f}°")
    print("可直接用于 grasp_run.py --home-joints:")
    print("  " + ",".join(f"{v:.2f}" for v in joints_deg))
    print("可直接填入 examples/demo_config.json:")
    print(f"  \"tool_abc_rad\": {abc_rad}  (或删掉 tool_abc_rad 并设 \"yaw_deg\": {nearest['yaw_deg']:.2f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="允许在 RUN 确认后实机分步摆正")
    parser.add_argument("--yaw-deg", type=float, default=None,
                        help="指定竖直顶抓后的绕 Z 偏航角（度）；不填则保留当前腕部朝向（最小旋转）")
    parser.add_argument("--joint-target", default=None,
                        help="改用高空分步关节 PTP 直接解开反折手腕到指定 7 轴角度（度，逗号分隔）")
    parser.add_argument("--max-step-deg", type=float, default=DEFAULT_MAX_STEP_DEG,
                        help=f"单步最大旋转角（度），默认 {DEFAULT_MAX_STEP_DEG:g}")
    parser.add_argument("--min-z-mm", type=float, default=MIN_ALIGN_Z_MM,
                        help=f"允许原地旋转的最低法兰高度（mm），默认 {MIN_ALIGN_Z_MM:g}")
    parser.add_argument("--speed", type=float, default=10.0,
                        help="笛卡尔速度上限（mm/s），默认 10")
    parser.add_argument("--tool", type=int, default=0, help="控制柜工具编号，默认 0")
    parser.add_argument("--ip", default=PC_IP, help=f"上位机 IPv4，默认 {PC_IP}")
    parser.add_argument("--port", type=int, default=PC_PORT, help=f"监听端口，默认 {PC_PORT}")
    parser.add_argument("--double", action="store_true", default=DOUBLE_PRECISION,
                        help="双精度通信开关，默认取 netcfg.DOUBLE_PRECISION")
    parser.add_argument("--connect-timeout", type=float, default=120.0,
                        help="等待柜内 LibIiwa 回连的秒数；<=0 表示一直等")
    args = parser.parse_args()

    print(f"等待 smartPAD 启动 LibIiwa，监听 {args.ip}:{args.port}", flush=True)
    timeout = args.connect_timeout if args.connect_timeout > 0 else None
    robot = None
    try:
        robot, waited = netwait.wait_for_connect(
            lambda: LibIiwa(ip=args.ip, port=args.port, double_precision=args.double),
            timeout=timeout, beat=10.0)
        if robot is None:
            raise RuntimeError(f"等待柜内 LibIiwa 回连超时（{waited:.0f} s）")
        print(f"回连耗时 {waited:.1f} s")
        robot._communication.set_timeout(2.5)
        comm_guard.install_exact_framing(robot)
        if args.joint_target is not None:
            joints = [float(v) for v in args.joint_target.replace(";", ",").split(",")]
            if len(joints) != 7:
                parser.exit(2, f"--joint-target 需要 7 个角度，实际 {len(joints)} 个\n")
            step_deg = args.max_step_deg if args.max_step_deg != DEFAULT_MAX_STEP_DEG else 10.0
            execute_joint_unwind(
                robot, joints, execute=args.execute, tool_index=args.tool,
                max_step_deg=step_deg, min_z_mm=args.min_z_mm)
        else:
            execute_alignment(
                robot, execute=args.execute, tool_index=args.tool,
                max_step_deg=args.max_step_deg, yaw_deg=args.yaw_deg,
                speed_mm_s=args.speed, min_z_mm=args.min_z_mm)
    finally:
        if robot is not None:
            robot.shutdown()


if __name__ == "__main__":
    main()
