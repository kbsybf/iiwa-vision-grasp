"""Execute the step plan produced by pipeline.py on the iiwa. Requires --execute and RUN."""

import argparse
import json
import math
import struct
import sys
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gripper import (OPENING_INDEX, gripper_request, opening_percent)  # noqa: E402
from libiiwa import (ControlInterface, ControlMode, ExecutionType, LibIiwa,  # noqa: E402
                     MotionType)
from move_z_close_libiiwa import (PC_IP, PC_PORT, checked_state, near_pose,  # noqa: E402
                                 require_accepted)
from netcfg import DOUBLE_PRECISION  # noqa: E402
import comm_guard  # noqa: E402
import netwait  # noqa: E402
import statecheck  # noqa: E402


# Same 14-byte frame as gripper.OPEN, with the opening byte free.
GRIPPER_FRAME = bytes.fromhex("FF FE FD FC 01 06 02 01 00 64 00 00 00 FB")
BASE_TIMEOUT_S = 45.0
# 12-23 现场实测：LIN 下降接近目标时 is_ready_to_move 会偶发单帧掉线
# （197 帧中仅 1 帧，同时 has_active_motion=False、last_error=NO_ERROR，随后立即恢复），
# 零容忍会把正在进行的抓放误判成"运动"失败。连续多帧掉线才判退出就绪；
# 致命错误与 fired_condition 仍由 checked_state 立即拒绝，不放宽。
READY_DROP_SAMPLES = 3
SETTLE_TOLERANCE = 5
# "稳定"的窗口：连续这么多次回读相同才算停住。窗口本身是时序猜测（0.25 s × 3
# ≈ 0.5 s），真机定档前不要当真；这条只保证"等于基线"的读数不会被当稳定。
SETTLE_SAMPLES = 3

# 起点姿态闸门。plan 的姿态是全程常数，控制柜在 LIN 里会自己插补到目标姿态，
# 所以起点姿态差得多时，第一条 pre_grasp 变成"边平移边大角度转向"的一次扫描：
# 路径没人预演过，而超时只按平移距离算。5° 的依据是 100 mm 预抓取净空下
# 100*tan(5°)≈8.7 mm 的横向偏移，已接近 20 mm 预算的一半。
ORIENT_GATE_DEG = 5.0
# 起点必须不低于抓取点高度：桌面抓取只能自上而下接近，起点在抓取面以下
# 说明工具已经在桌面/工件下面，此时去 pre_grasp 是先向上穿出来。0 是地板值，不是安全余量。
START_ABOVE_GRASP_MM = 0.0
# 自动回起点：RUN 后用关节 PTP 复位到现场验证过的高位安全构型（姿态与 plan 一致）。
# 关节空间各轴独立插值，避免笛卡尔 LIN 大角度转向触发未预演扫描；目标构型本身
# 必须余量充足，复位后再过原有 5° 起点闸门，不放宽闸门。
HOME_JOINT_MIN_MARGIN_DEG = 10.0
HOME_JOINT_SPEED_REL = 0.05
HOME_MAX_SPEED_REL = 0.35
HOME_JOINT_TIMEOUT_S = 60.0
HOME_JOINT_TOL_DEG = 0.5
HOME_POLL_S = 0.15
# 12-22 现场实测：一次 PTP 跨 47° 回 SAFE 会被柜侧拒绝，6 步插值（约 8°/步）稳定通过。
# 这里按最大单轴跨度自动分步，每步不超过 HOME_MAX_STEP_DEG；终步连续静止确认消除
# 到位后 has_active_motion 偶发回弹一帧导致的误中止。
HOME_MAX_STEP_DEG = 10.0
HOME_SETTLE_SAMPLES = 2


def joint_margins_deg(state):
    joints = np.degrees(np.asarray(state["joint_position"], dtype=float))
    return [limit - abs(value)
            for value, limit in zip(joints, statecheck.JOINT_LIMIT_DEG)]


def home_to_joints(robot, joints_deg, timeout_s=HOME_JOINT_TIMEOUT_S,
                   max_step_deg=HOME_MAX_STEP_DEG,
                   speed_rel=HOME_JOINT_SPEED_REL,
                   poll_s=HOME_POLL_S):
    """关节 PTP 把 7 轴带到给定安全构型（度），返回到位后的 state。

    目标角度本身就越限或余量不足时先拒绝，不下发任何指令；若当前关节距目标跨度
    较大（> max_step_deg），自动在关节空间均匀分步插值，避免大跨度一步 PTP 被
    控制柜拒绝；终步连续确认静止后再复核余量，异常/超时主动发 command_stop()。
    """
    target = np.radians(np.asarray(joints_deg, dtype=float))
    if target.shape != (7,) or not np.all(np.isfinite(target)):
        raise ValueError("home joints 必须是 7 个有限角度（度）")
    if not np.isfinite(max_step_deg) or max_step_deg <= 0:
        raise ValueError("max_step_deg 必须是正数")
    if not np.isfinite(speed_rel) or not (0.0 < float(speed_rel) <= HOME_MAX_SPEED_REL):
        raise ValueError(f"speed_rel={speed_rel} 超出安全范围 (0, {HOME_MAX_SPEED_REL:g}]")
    if not np.isfinite(poll_s) or float(poll_s) <= 0:
        raise ValueError("poll_s 必须是正数")
    for index, (value, limit) in enumerate(
            zip(np.degrees(target), statecheck.JOINT_LIMIT_DEG), 1):
        margin = limit - abs(value)
        if margin < HOME_JOINT_MIN_MARGIN_DEG:
            raise ValueError(f"复位目标 A{index}={value:.1f}° 余量仅 {margin:.1f}°，"
                             f"低于 {HOME_JOINT_MIN_MARGIN_DEG:g}° 下限")

    start = checked_state(robot)
    q0 = np.asarray(start["joint_position"], dtype=float)
    max_delta_deg = float(np.max(np.abs(np.degrees(target - q0))))
    num_steps = max(1, int(np.ceil(max_delta_deg / float(max_step_deg))))

    tolerance = np.radians(HOME_JOINT_TOL_DEG)
    require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "设置 PTP（复位）")
    require_accepted(robot.set_desired_joint_velocity_rel(float(speed_rel)), "设置关节速度")

    state = start
    settle_sleep_s = min(0.05, float(poll_s))
    move_sleep_s = float(poll_s)
    for step_idx in range(1, num_steps + 1):
        waypoint = q0 + (target - q0) * (step_idx / num_steps)
        label = (f"下发关节复位 ({step_idx}/{num_steps})"
                 if num_steps > 1 else "下发关节复位")
        needed_settled = HOME_SETTLE_SAMPLES if step_idx == num_steps else 1
        try:
            require_accepted(robot.command_joint_position(waypoint), label)
            deadline = monotonic() + timeout_s
            settled = 0
            arrived = False
            while monotonic() < deadline:
                state = checked_state(robot)
                if not state["is_ready_to_move"]:
                    raise RuntimeError("关节复位期间机械臂退出就绪状态")
                q = np.asarray(state["joint_position"], dtype=float)
                if not state["has_active_motion"] and np.max(np.abs(q - waypoint)) < tolerance:
                    settled += 1
                    if settled >= needed_settled:
                        arrived = True
                        break
                    sleep(settle_sleep_s)
                else:
                    settled = 0
                    sleep(move_sleep_s)
            if not arrived:
                raise RuntimeError(f"{timeout_s:.0f} 秒内未确认关节复位到位")
        except (RuntimeError, KeyboardInterrupt):
            try:
                robot.command_stop()
            except Exception as error:
                print(f"复位停止请求未确认 {error}")
            raise

    margins = joint_margins_deg(state)
    if min(margins) < HOME_JOINT_MIN_MARGIN_DEG:
        raise RuntimeError(f"复位后关节余量不足 {min(margins):.1f}°")
    return state


def orientation_error_deg(state_abc, plan_abc):
    """两个姿态的夹角（度）。约定与 pose.euler_zyx 一致：内禀 ZYX，与 libiiwa 同源。"""
    plan = Rotation.from_euler("ZYX", np.asarray(plan_abc, dtype=float))
    actual = Rotation.from_euler("ZYX", np.asarray(state_abc, dtype=float))
    return float(np.degrees((plan.inv() * actual).magnitude()))


def plan_a7_alignment(state, plan_abc, max_tilt_deg=5.0, max_tilt_diff_deg=2.0):
    """计算竖直顶抓姿态下仅转 A7 对齐 ``plan_abc`` 所需的目标 7 轴关节角（度）。

    当工具竖直朝下（+Z 沿 World -Z）时，绕 World +Z 增加 ``+delta_yaw`` 等价于
    ``A7`` 变化 ``-delta_yaw``（其余 6 轴不动，高位原地纯转腕）。若当前或目标姿态
    倾角超过 ``max_tilt_deg``，或二者差异不是纯绕 World Z 的偏航角，则抛出 ValueError。
    """
    r_now = Rotation.from_euler("ZYX", np.asarray(state["cartesian_orientation"], dtype=float))
    r_target = Rotation.from_euler("ZYX", np.asarray(plan_abc, dtype=float))
    world_down = np.array([0.0, 0.0, -1.0])
    for label, rot in (("当前姿态", r_now), ("目标姿态", r_target)):
        z_axis = rot.as_matrix()[:, 2]
        tilt = math.degrees(math.acos(float(np.clip(z_axis @ world_down, -1.0, 1.0))))
        if tilt > max_tilt_deg:
            raise ValueError(
                f"{label}相对竖直倾斜 {tilt:.1f}°（超过 {max_tilt_deg:g}° 上限），"
                "仅竖直顶抓允许单转 A7 对齐 yaw")
    rotvec = (r_target * r_now.inv()).as_rotvec()
    tilt_diff_deg = math.degrees(math.hypot(float(rotvec[0]), float(rotvec[1])))
    if tilt_diff_deg > max_tilt_diff_deg:
        raise ValueError(
            f"当前姿态与目标姿态存在 {tilt_diff_deg:.1f}° 倾斜差（超过 {max_tilt_diff_deg:g}°），"
            "不能仅靠单转 A7 对齐")
    delta_yaw_deg = math.degrees(float(rotvec[2]))
    joints_deg = np.degrees(np.asarray(state["joint_position"], dtype=float)).copy()
    if joints_deg.shape != (7,) or not np.all(np.isfinite(joints_deg)):
        raise ValueError("当前关节角不可用，拒绝计算 A7 对齐")
    joints_deg[6] -= delta_yaw_deg
    return {
        "delta_yaw_deg": float(delta_yaw_deg),
        "target_joints_deg": joints_deg.tolist(),
        "target_a7_deg": float(joints_deg[6]),
    }


def align_a7_to_plan(robot, plan_abc, max_tilt_deg=5.0, max_tilt_diff_deg=2.0,
                     timeout_s=HOME_JOINT_TIMEOUT_S, max_step_deg=HOME_MAX_STEP_DEG,
                     speed_rel=HOME_JOINT_SPEED_REL, poll_s=HOME_POLL_S):
    """高位原地仅转 A7，使当前竖直姿态的 yaw 对齐 ``plan_abc``。"""
    state = checked_state(robot)
    plan_info = plan_a7_alignment(state, plan_abc, max_tilt_deg=max_tilt_deg,
                                  max_tilt_diff_deg=max_tilt_diff_deg)
    if abs(plan_info["delta_yaw_deg"]) <= HOME_JOINT_TOL_DEG:
        return state
    print(f"A7 对齐：yaw 变化 {plan_info['delta_yaw_deg']:+.2f}°，"
          f"A7 → {plan_info['target_a7_deg']:.2f}° "
          f"(speed_rel={float(speed_rel):.2f}, max_step={float(max_step_deg):g}°)")
    return home_to_joints(robot, plan_info["target_joints_deg"],
                          timeout_s=timeout_s, max_step_deg=max_step_deg,
                          speed_rel=speed_rel, poll_s=poll_s)


def start_pose_problems(state, steps):
    """第一次下发运动指令之前的起点校验：返回问题列表，空列表才允许下发。

    这不是"再读一遍状态"。它挡的是三类在离线阶段看不见、在实机上等于白跑一次的
    情况：①这一帧状态本身是假的（单/双精度口径不一致时的全零或 1e38），②起点姿态
    与 plan 相差太大，③起点已经在抓取面以下。任何一条命中都必须一条指令都不发。
    """
    problems = []
    for message in statecheck.problems(state):
        problems.append(f"起点状态未通过自检：{message}")
    if problems:
        return problems  # 数不可信时，后面的角度/高度比较没有意义

    motion = [step for step in steps if step["motion"] != "gripper"]
    if not motion:
        return ["序列里没有运动步骤"]
    try:
        error = orientation_error_deg(state["cartesian_orientation"], motion[0]["abc_rad"])
    except (TypeError, ValueError) as problem:
        return [f"起点姿态无法换算（{problem}），拒绝下发"]
    if error > ORIENT_GATE_DEG:
        problems.append(
            f"起点姿态与 plan 相差 {error:.1f}°，超过 {ORIENT_GATE_DEG:g}° 闸门："
            f"第一条 LIN 会边平移边转向，路径未预演且超时不覆盖转向；"
            f"先把工具摆到 plan 姿态再跑")

    descend = next((step for step in motion if step["name"] == "descend"), None)
    if descend is not None:
        start_z_mm = 1000.0 * float(state["cartesian_position"][2])
        grasp_z_mm = float(descend["target_mm"][2])
        if start_z_mm < grasp_z_mm + START_ABOVE_GRASP_MM:
            problems.append(
                f"起点 Z={start_z_mm:.1f} mm 低于抓取点 Z={grasp_z_mm:.1f} mm："
                f"桌面抓取只能自上而下接近，本轮起点不合法")
    return problems


def opening_frame(percent):
    if not 0 <= percent <= 100:
        raise ValueError("gripper opening must be within 0-100")
    frame = bytearray(GRIPPER_FRAME)
    frame[OPENING_INDEX] = percent
    return bytes(frame)


def move_gripper(percent, timeout_s=6.0):
    """Drive the gripper and return the opening it actually reaches.

    A closed command cannot reach 0% while an object is between the fingers, so
    equality with the target is not the success condition. Reaching the target
    (empty grasp) or holding a stable opening away from the pre-command one
    (object grasped) both count as settled.

    指令前的开度必须先读，它是"夹爪到底动没动"的唯一参照。帧发出到机械动作起来
    之间有一段静止，这段静止与"夹住不动"在回读上完全一样；把"连续三次读数相同"
    直接当稳定，就等于允许"还没动"被判 settled——合爪会以原开度报成功（指间
    其实空着），抬升时掉件，失败被记成掉落而不是夹持。所以：等于基线的读数
    绝不构成稳定。
    """
    frame = opening_frame(percent)
    before = opening_percent()
    if gripper_request(frame) != frame:
        raise RuntimeError("夹爪动作指令已发送，应答未确认，请在现场检查")
    deadline = monotonic() + timeout_s
    window = []
    while monotonic() < deadline:
        value = opening_percent()
        if value == percent:
            return value
        if value == before:
            window.clear()          # 回到基线 = 没动或已退回，不算稳定
        else:
            window.append(value)
            if len(window) >= SETTLE_SAMPLES and len(set(window[-SETTLE_SAMPLES:])) == 1:
                return value
        sleep(0.25)
    raise RuntimeError(
        f"夹爪 {timeout_s:g} 秒内既未到 {percent}%，也未在非基线开度上稳定"
        f"（指令前 {before}%）")


def motion_constant(motion):
    return MotionType.MOTION_TYPE_LIN if motion == "lin" else MotionType.MOTION_TYPE_PTP


def _state_brief(state):
    """把一帧状态压成单行现场读数，随运动中止信息一起打印。

    12-23 随机试抓的运动失败只留下「移动期间机械臂退出就绪状态」，没有当时的
    last_error/关节/末端位置/active_motion，无法区分安全、使能、通信抖动还是
    控制柜状态；这里只增加异常信息，不改变等待与判定逻辑。
    """
    def numbers(values, scale=1.0, spec="{:.2f}"):
        try:
            return "[" + ", ".join(spec.format(float(v) * scale) for v in values) + "]"
        except (TypeError, ValueError):
            return str(values)

    error = state.get("last_error")
    name = getattr(error, "name", error)
    return (f"last_error={name} ready={state.get('is_ready_to_move')} "
            f"active={state.get('has_active_motion')} "
            f"fired={state.get('has_fired_condition')} "
            f"joints={numbers(state.get('joint_position'), math.degrees(1.0))}deg "
            f"tcp={numbers(state.get('cartesian_position'), 1000.0)}mm "
            f"abc={numbers(state.get('cartesian_orientation'), 1.0, '{:.3f}')}rad")


def wait_until(robot, target_m, abc, timeout_s):
    deadline = monotonic() + timeout_s
    not_ready = 0
    last_state = None
    while monotonic() < deadline:
        state = checked_state(robot)
        last_state = state
        if not state["is_ready_to_move"]:
            not_ready += 1
            if not_ready >= READY_DROP_SAMPLES:
                raise RuntimeError(
                    f"移动期间机械臂退出就绪状态（连续 {not_ready} 帧；{_state_brief(state)}）")
            sleep(0.15)
            continue
        not_ready = 0
        if not state["has_active_motion"] and near_pose(state, target_m, abc):
            return state
        sleep(0.15)
    detail = f"；最后状态：{_state_brief(last_state)}" if last_state is not None else "；未读到状态帧"
    raise RuntimeError(f"{timeout_s:.0f} 秒内未确认到位，流程终止{detail}")


FAILURE_CLASSES = ("感知", "标定定位", "运动", "夹持", "掉落放置", "通信")
# 通信层异常的现场来源：recv 超时（socket.timeout 即 TimeoutError）、回连断开
# （ConnectionResetError/BrokenPipeError 等 ConnectionError）、短包或对端关闭导致
# struct.unpack 长度不足（struct.error，12-16 运动中实测偶发）。
COMMUNICATION_ERRORS = (TimeoutError, ConnectionError, struct.error)


class FailureAbort(RuntimeError):
    """中止且失败类别可由代码自身判定的异常（例如开度变化证实的滑脱）。"""

    def __init__(self, message, failure_class):
        if failure_class not in FAILURE_CLASSES:
            raise ValueError(f"unknown failure class: {failure_class}")
        super().__init__(message)
        self.failure_class = failure_class


def failure_class(error):
    """把执行异常落到六类之一。显式类别优先；超时/断连/短包记通信；夹爪指令异常记夹持；
    其余按现场归因约定兜底记运动。"""
    explicit = getattr(error, "failure_class", None)
    if explicit in FAILURE_CLASSES:
        return explicit
    if isinstance(error, COMMUNICATION_ERRORS):
        return "通信"
    return "夹持" if "夹爪" in str(error) else "运动"


def execute_plan(robot, steps, execute, tool_index=0, readback=None, home_joints=None,
                 abort_empty_grasp=False, align_a7=False):
    """Return (completed, note). readback is filled in place so a mid-run failure keeps
    whatever was already measured — that is what makes failure attribution possible."""
    if readback is None:
        readback = {}
    if checked_state(robot)["has_active_motion"]:
        raise RuntimeError("机械臂正在运动")
    require_accepted(robot.set_tool(tool_index), "选择工具")
    for index, step in enumerate(steps, 1):
        if step["motion"] == "gripper":
            print(f"[{index}/{len(steps)}] {step['name']}: 夹爪到 {step['gripper_percent']}%")
        else:
            print(f"[{index}/{len(steps)}] {step['name']}: "
                  f"XYZ [mm] {np.round(step['target_mm'], 2).tolist()} "
                  f"{step['motion'].upper()} {step['speed_mm_s']:g} mm/s")
    motion_steps = [step for step in steps if step["motion"] != "gripper"]
    if not motion_steps:
        raise RuntimeError("序列里没有运动步骤")
    abc = motion_steps[0]["abc_rad"]
    if not all(np.allclose(step["abc_rad"], abc, atol=1e-6) for step in motion_steps):
        raise RuntimeError("步骤姿态不一致，本脚本只做保持姿态的平移；姿态变化需另行验证")

    def gate(current):
        """起点校验：打印测量值，返回问题列表。实机路径上过两次——RUN 之前给操作员看，
        设完模式后再过一次，因为 RUN 到下发之间人可能手动动过臂。"""
        found = start_pose_problems(current, steps)
        if found and found[0].startswith("起点状态未通过自检"):
            print("起点姿态偏差：状态帧不可信，不换算")  # 假数上算角度只会给人错觉
        else:
            try:
                error = orientation_error_deg(current["cartesian_orientation"], abc)
                print(f"起点姿态偏差 {error:.1f}°（闸门 {ORIENT_GATE_DEG:g}°）")
            except (KeyError, TypeError, ValueError):
                print("起点姿态偏差：无法换算")
        for message in found:
            print(f"  [起点校验] {message}")
        if not found:
            print("  起点校验通过")
        return found

    # 预览也过一遍闸门：人在预览阶段就知道"这个起点实机会被拒"，而不是敲完 RUN 才被拒。
    # 这里只读状态、不要求"就绪"——预览的价值就在于还没上使能时先把路径看清楚。
    state = checked_state(robot)
    problems = gate(state)
    if not execute:
        if home_joints is not None:
            print(f"  已启用自动复位：执行时输入 RUN 后先关节 PTP 复位到 {home_joints}° 再过起点闸门")
        if align_a7:
            print("  已启用高位 A7 自动对齐：执行时输入 RUN 后先原地单转 A7 对齐 plan yaw 再过起点闸门")
        print("预览结束。实机执行请加 --execute 并输入 RUN。")
        return False, ""
    if problems and home_joints is None and not align_a7:
        raise RuntimeError("起点校验未通过，未下发任何运动指令")

    if input("确认运行模式、路径与夹口净空后输入 RUN: ").strip().upper() != "RUN":
        print("已取消，未发送任何指令。")
        return False, ""

    require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "设置标准接口")
    require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "设置位置控制")
    require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "设置异步执行")

    if home_joints is not None:
        print(f"自动复位：关节 PTP 到 {home_joints}°（现场验证的安全起点构型）")
        home_to_joints(robot, home_joints)

    if align_a7:
        pre_state = checked_state(robot)
        descend = next((step for step in motion_steps if step["name"] == "descend"), None)
        if descend is not None:
            start_z_mm = 1000.0 * float(pre_state["cartesian_position"][2])
            grasp_z_mm = float(descend["target_mm"][2])
            if start_z_mm < grasp_z_mm + START_ABOVE_GRASP_MM:
                raise RuntimeError(
                    f"A7 对齐前起点 Z={start_z_mm:.1f} mm 低于抓取点 Z={grasp_z_mm:.1f} mm，拒绝转腕")
        align_a7_to_plan(robot, abc)

    state = checked_state(robot)
    if state["has_active_motion"] or not state["is_ready_to_move"]:
        raise RuntimeError("机械臂未就绪")
    if gate(state):
        raise RuntimeError("起点校验未通过，未下发任何运动指令")

    notes, held = [], None
    for step in steps:
        if step["motion"] == "gripper":
            value = move_gripper(step["gripper_percent"])
            print(f"夹爪回读开度 {value}%")
            if step["name"] == "close":
                held = value
                readback["opening_after_close"] = value
                if value > step["gripper_percent"] + SETTLE_TOLERANCE:
                    print(f"  夹爪停在 {value}%，说明指间有物体")
                else:
                    readback["empty_grasp_suspect"] = True
                    print(f"  夹爪合到 {value}%，指间可能是空的，需目视确认")
                    if abort_empty_grasp:
                        message = (f"合爪回读 {value}% <= 目标 {step['gripper_percent']}% + "
                                   f"{SETTLE_TOLERANCE}%，判定疑似空夹")
                        print(f"警告：{message}，中止后续抬升与转移")
                        raise FailureAbort(message + "，记夹持", "夹持")
            continue
        require_accepted(robot.set_motion_type(motion_constant(step["motion"])), f"设置 {step['motion']}")
        require_accepted(robot.set_desired_cartesian_velocity(step["speed_mm_s"] / 1000.0), "设置速度")
        target_m = np.asarray(step["target_mm"], dtype=float) / 1000.0
        distance_mm = float(np.linalg.norm(target_m - state["cartesian_position"])) * 1000.0
        timeout_s = max(BASE_TIMEOUT_S, distance_mm / step["speed_mm_s"] * 2 + 15)
        try:
            require_accepted(robot.command_cartesian_pose(target_m, abc), f"下发 {step['name']}")
            state = wait_until(robot, target_m, abc, timeout_s)
        except (RuntimeError, KeyboardInterrupt):
            try:
                robot.command_stop()
            except Exception as error:
                print(f"停止请求未确认 {error}")
            raise
        if step["name"] == "descend":
            arrived = np.round(1000 * np.asarray(state["cartesian_position"], dtype=float), 1).tolist()
            readback["tcp_grasp_mm"] = arrived
            notes.append(f"TCP@抓取={arrived}")
        if step["name"] == "lift" and held is not None:
            after = opening_percent()
            readback["opening_after_lift"] = after
            notes.append(f"抬升后开度={after}%")
            if abs(after - held) > SETTLE_TOLERANCE:
                readback["slip"] = True
                message = (f"抬升后开度由 {held}% 变为 {after}%"
                           f"（变化 > {SETTLE_TOLERANCE}%），判定滑脱")
                print(f"警告：{message}，中止后续转移")
                raise FailureAbort(message + "，记掉落放置", "掉落放置")
    print(f"序列完成，夹爪开度 {opening_percent()}%")
    return True, " ".join(notes)


def log_attempt(path, grasp_xyz, readback, group, duration_s, ok, failure, note):
    """Write one row with the readbacks summarize() actually needs.

    Without actual_* and error_mm the trial table cannot produce error_mean_mm at all,
    so the row has to carry them from the moment of the run — they cannot be recovered
    afterwards. trial is left blank on purpose and filled by append_attempt.
    """
    from trials import append_attempt, pose_error_mm
    actual = list(readback.get("tcp_grasp_mm") or [])
    error = pose_error_mm(grasp_xyz, actual)
    extras = []
    if readback.get("opening_after_lift") is not None:
        lift_tag = f"抬升后开度={readback['opening_after_lift']}%"
        if lift_tag not in note:
            extras.append(lift_tag)
    if readback.get("empty_grasp_suspect") and "疑似空夹" not in note:
        extras.append("疑似空夹")
    if readback.get("slip") and "抬升中开度变化>5%" not in note:
        extras.append("抬升中开度变化>5%")
    append_attempt(path, {
        "time": datetime.now().isoformat(timespec="seconds"),
        "group": group, "pose": readback.get("frame_id", ""),
        "target_x_mm": grasp_xyz[0] if grasp_xyz else "",
        "target_y_mm": grasp_xyz[1] if grasp_xyz else "",
        "target_z_mm": grasp_xyz[2] if grasp_xyz else "",
        "actual_x_mm": actual[0] if len(actual) == 3 else "",
        "actual_y_mm": actual[1] if len(actual) == 3 else "",
        "actual_z_mm": actual[2] if len(actual) == 3 else "",
        "error_mm": error if error is not None else "",
        "opening_percent": readback.get("opening_after_close", ""),
        "duration_s": round(duration_s, 1), "result": "成功" if ok else "失败",
        "failure": "无" if ok else failure,
        "note": " ".join(part for part in [note] + extras if part),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="pipeline.py 输出的 JSON")
    parser.add_argument("--execute", action="store_true", help="允许在 RUN 确认后实机运动")
    parser.add_argument("--tool", type=int, default=0, help="控制柜工具数据编号，默认 0 即 Gripper /Tcp1")
    parser.add_argument("--ip", default=PC_IP, help=f"上位机自己的 IPv4，默认取自联调包 {PC_IP}")
    parser.add_argument("--port", type=int, default=PC_PORT, help=f"监听端口，默认 {PC_PORT}")
    parser.add_argument("--double", action="store_true", default=DOUBLE_PRECISION,
                        help="柜内 LibIiwa 按双精度通信时才加；默认取 netcfg.DOUBLE_PRECISION")
    parser.add_argument("--log", type=Path, help="追加试次记录 CSV")
    parser.add_argument("--group", choices=("固定", "随机"), help="写日志时必填：本轮属于固定点还是随机摆位")
    parser.add_argument("--note", default="", help="写入记录的备注")
    parser.add_argument("--connect-timeout", type=float, default=120.0,
                        help="等待柜内 LibIiwa 回连的秒数；<=0 表示一直等")
    parser.add_argument("--home-joints", default=None,
                        help="RUN 确认后先用关节 PTP 复位到 7 个角度（度，逗号分隔）的安全起点构型，"
                             "再过 5° 起点闸门；不填则要求起点已在 plan 姿态")
    parser.add_argument("--abort-empty-grasp", action="store_true",
                        help="合爪开度 <= 目标开度+5%% 时判定空夹并中止后续抬升/转移，记为失败/夹持"
                             "（适合刚性木块连测，防空夹记成成功）")
    parser.add_argument("--align-a7", action="store_true",
                        help="RUN 确认后在高位仅转 A7 对齐竖直 plan 的 yaw（配合 pipeline auto_yaw），"
                             "随后仍须通过原有 5° 起点闸门")
    args = parser.parse_args()
    if args.log and not args.group:
        parser.exit(2, "写试次记录必须用 --group 说明是固定点还是随机摆位\n")
    home_joints = None
    if args.home_joints is not None:
        try:
            home_joints = [float(v) for v in args.home_joints.replace(";", ",").split(",")]
        except ValueError:
            parser.exit(2, "--home-joints 需要 7 个逗号分隔的角度（度）\n")
        if len(home_joints) != 7:
            parser.exit(2, f"--home-joints 需要 7 个角度（度），实际 {len(home_joints)} 个\n")

    payload = json.loads(args.target.read_text(encoding="utf-8-sig"))
    grasp = payload.get("grasp") or {}
    if grasp.get("status") != "ok":
        parser.exit(2, f"位姿未就绪：{grasp.get('reason', 'unknown')} {grasp.get('detail', '')}\n")
    steps = (payload.get("plan") or {}).get("steps")
    if not steps:
        parser.exit(2, "JSON 中没有 plan.steps，先用 pipeline.py 生成\n")
    for warning in (payload.get("plan") or {}).get("warnings", []):
        print(f"[警告] {warning}")

    print(f"等待 smartPAD 启动 LibIiwa，监听 {args.ip}:{args.port}"
          f"（{'双' if args.double else '单'}精度，须与柜侧过程数据页一致）", flush=True)
    started = monotonic()
    # 单次循环耗时（验收 ≤30 s）从回连完成后起算：等 smartPAD 启动 LibIiwa 与
    # accept 的十几秒不是抓取动作，混进 duration_s 会把固定组耗时凭空前推 ~13-15 s，
    # 且与随机连续会话（run_trial 内、连上之后才起表）口径不一致，两组无法比较。
    # 回连阶段失败没有循环可计，保留从进程开始等待起的耗时（就是这段等待时长）。
    cycle_started = None
    readback = {"frame_id": payload.get("frame_id", "")}
    robot = None
    try:
        try:
            # accept() 没有超时：柜子不连时进程一直挂着且终端一片安静，现场分不清
            # "卡死"和"等柜子"。netwait 把等待放进后台线程，主线程按秒报时，
            # 超时按通信类失败记一行 CSV（拒抓也计入总试次）。
            timeout = args.connect_timeout if args.connect_timeout > 0 else None
            robot, waited = netwait.wait_for_connect(
                lambda: LibIiwa(ip=args.ip, port=args.port, double_precision=args.double),
                timeout=timeout, beat=10.0)
            if robot is None:
                raise FailureAbort(
                    f"等待柜内 LibIiwa 回连超时（{waited:.0f} s）："
                    "确认 smartPAD 上 LibIiwa 应用已启动后重试", "通信")
            print(f"回连耗时 {waited:.1f} s")
            robot._communication.set_timeout(2.5)
            comm_guard.install_exact_framing(robot)
            cycle_started = monotonic()
        except FailureAbort:
            raise
        except Exception as error:
            # 回连阶段（bind 失败、等 accept 出错、设超时失败）与运动中通信异常同属通信层。
            # 放在 try 之外时这一轮既没有 CSV 行也没有归类：拒抓不计入总试次（验收要求计），
            # 30 次连续统计的通信失败被静默漏掉，成功率被高估。
            raise FailureAbort(f"回连阶段失败：{error}", "通信") from error
        extra_kwargs = {}
        if home_joints is not None:
            extra_kwargs["home_joints"] = home_joints
        if args.abort_empty_grasp:
            extra_kwargs["abort_empty_grasp"] = True
        if args.align_a7:
            extra_kwargs["align_a7"] = True
        completed, readback_note = execute_plan(robot, steps, args.execute, args.tool,
                                                readback, **extra_kwargs)
    except Exception as error:
        category = failure_class(error)
        print(f"执行中止：{error}（失败类别记为 {category}；现场目视不符请更正 CSV）")
        if args.log:
            elapsed_from = started if cycle_started is None else cycle_started
            log_attempt(args.log, grasp.get("xyz_mm"), readback, args.group,
                        monotonic() - elapsed_from, False, category, args.note)
        raise
    finally:
        if robot is not None:
            robot.shutdown()
    if completed and args.log:
        elapsed_from = started if cycle_started is None else cycle_started
        log_attempt(args.log, grasp.get("xyz_mm"), readback, args.group,
                    monotonic() - elapsed_from, True, "无",
                    " ".join(part for part in (args.note, readback_note) if part))


if __name__ == "__main__":
    main()
