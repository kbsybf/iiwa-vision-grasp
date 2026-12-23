"""一次连接完成：分步关节 PTP 复位到 SAFE 起点 → 过 5° 闸门 → 主链路 6 步抓放 → 写 CSV。

复用 grasp_run.execute_plan / log_attempt，保证与台账口径一致。
一步 PTP 到 SAFE 被控制柜拒绝（当前构型与 SAFE 最大差 47°），故按 6 步插值。
"""
import argparse
import io
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

import numpy as np

ROOT = Path(r"d:/iiwa-vision-grasp")
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))
sys.path.insert(0, str(ROOT))
import grasp_run  # noqa: E402
import move_z_close_libiiwa as mz  # noqa: E402
from libiiwa import (ControlInterface, ControlMode, ExecutionType,  # noqa: E402
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION  # noqa: E402
import comm_guard  # noqa: E402
import netwait  # noqa: E402
import statecheck  # noqa: E402

HERE = ROOT / "captures" / "run02"
SAFE_JOINTS_DEG = np.array([125.38, 16.67, 0.0, -82.68, 0.0, 80.64, 80.38])
HOME_STEPS = 6
TOL_DEG = 0.5
TARGET = HERE / "target.json"
DEFAULT_LOG = ROOT / "trials.csv"
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def wait_joints(robot, target_rad, timeout_s=20.0):
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        s = robot.get_state(refresh=True)
        if s["last_error"].name != "NO_ERROR":
            return False, s, f"报错 {s['last_error']}"
        q = np.asarray(s["joint_position"], dtype=float)
        if not s["has_active_motion"] and np.max(np.abs(np.degrees(q - target_rad))) < TOL_DEG:
            return True, s, "到位"
        sleep(0.12)
    return False, s, "超时"


def home_stepped(robot):
    def describe(st):
        return (f"last_error={st['last_error']} fired={st['has_fired_condition']} "
                f"ready={st['is_ready_to_move']} active={st['has_active_motion']} "
                f"joints={np.degrees(st['joint_position']).round(1).tolist()} "
                f"statecheck={statecheck.problems(st)}")

    st = robot.get_state(refresh=True)
    say("连上首帧:", describe(st))
    if st["last_error"].name != "NO_ERROR":
        try:
            robot.get_last_error(clear_after_read=True)
            sleep(0.3)
            st = robot.get_state(refresh=True)
            say("清错误后:", describe(st))
        except Exception as error:
            say("清错误失败:", error)
    for i in range(60):
        if st["last_error"].name == "NO_ERROR" and not st["has_fired_condition"] \
                and not st["has_active_motion"] and st["is_ready_to_move"] \
                and not statecheck.problems(st):
            break
        if i % 10 == 9:
            say(f"等待就绪 {i + 1}/60:", describe(st))
        sleep(0.5)
        st = robot.get_state(refresh=True)
    problems = statecheck.problems(st)
    if problems:
        raise RuntimeError(f"状态自检未通过: {problems}")
    if st["last_error"].name != "NO_ERROR" or st["has_fired_condition"]:
        raise RuntimeError(f"柜侧异常 {st['last_error']} fired={st['has_fired_condition']}")
    if st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError(f"机器人未就绪静止: {describe(st)}")

    q0 = np.asarray(st["joint_position"], dtype=float)
    say("复位起点关节 [deg]:", np.degrees(q0).round(2).tolist())
    say("复位目标关节 [deg]:", SAFE_JOINTS_DEG.tolist())
    say("每轴差 [deg]:", (SAFE_JOINTS_DEG - np.degrees(q0)).round(2).tolist())
    if np.max(np.abs(np.degrees(q0) - SAFE_JOINTS_DEG)) < TOL_DEG:
        say("已在 SAFE 起点，无需复位")
        return

    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.10), "关节速度 10%")

    for i in range(1, HOME_STEPS + 1):
        q_deg = np.degrees(q0) + (SAFE_JOINTS_DEG - np.degrees(q0)) * (i / HOME_STEPS)
        qt = np.radians(q_deg)
        ok = robot.command_joint_position(qt)
        s = robot.get_state(refresh=True)
        comm_state = getattr(robot._communication, "_state", None)
        ack = float(np.asarray(comm_state)[0]) if comm_state is not None else float("nan")
        say(f"[复位 {i}/{HOME_STEPS}] accepted={ok} ack={ack:.1f} "
            f"last_error={s['last_error']} "
            f"关节余量={[round(m, 1) for m in grasp_run.joint_margins_deg(s)]}")
        if not ok:
            raise RuntimeError(f"复位第 {i}/{HOME_STEPS} 步下发被柜侧拒绝")
        arrived, s2, msg = wait_joints(robot, qt)
        say(f"[复位 {i}/{HOME_STEPS}] {msg} 关节={np.degrees(s2['joint_position']).round(1).tolist()}")
        if not arrived:
            raise RuntimeError(f"复位第 {i}/{HOME_STEPS} 步未到位: {msg}")


parser = argparse.ArgumentParser()
parser.add_argument("--group", choices=("固定", "随机"), default="随机")
parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
parser.add_argument("--note", default="12-23_16:01新外参;0度竖直顶抓;顶面选点")
parser.add_argument("--return-home", action="store_true",
                    help="抓放结束后先竖直抬离 60 mm 再同连接复位回 SAFE，省去单独复位连接")
args = parser.parse_args()
LOG = args.log

payload = json.loads(TARGET.read_text(encoding="utf-8-sig"))
grasp = payload.get("grasp") or {}
steps = (payload.get("plan") or {}).get("steps")
robot = None
started = monotonic()
trial_duration_s = None
readback = {"frame_id": payload.get("frame_id", "")}
ok = False
failure = "无"
state_trace = []
try:
    say("=== 主链路全自动闭环（分步复位 + 抓放）===")
    robot, waited = netwait.wait_for_connect(
        lambda: LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION),
        timeout=300.0, beat=10.0)
    if robot is None:
        raise grasp_run.FailureAbort("等待柜内 LibIiwa 回连超时", "通信")
    robot._communication.set_timeout(10.0)
    comm_guard.install_exact_framing(robot)
    say(f"回连耗时 {waited:.1f} s")
    started = monotonic()  # 节拍从连上开始执行计，不混入等人工点 smartPAD 的等待时长

    home_stepped(robot)
    # 复位到位后 has_active_motion 偶尔回弹一帧，等连续稳定为静止再进 execute_plan
    settled = 0
    for _ in range(20):
        state = mz.checked_state(robot)
        if not state["has_active_motion"] and state["is_ready_to_move"]:
            settled += 1
            if settled >= 3:
                break
        else:
            settled = 0
        sleep(0.15)
    problems = grasp_run.start_pose_problems(state, steps)
    say("复位后起点姿态偏差 "
        f"{grasp_run.orientation_error_deg(state['cartesian_orientation'], steps[0]['abc_rad']):.2f}°"
        f"（闸门 {grasp_run.ORIENT_GATE_DEG:g}°）")
    if problems:
        raise RuntimeError("复位后起点校验未通过: " + "; ".join(problems))

    # 只做状态记录，不改变控制逻辑：定位 wait_until 退出就绪发生在哪一步、当时柜侧状态
    orig_checked_state = grasp_run.checked_state
    orig_wait_until = grasp_run.wait_until

    def traced_checked_state(r):
        s = orig_checked_state(r)
        state_trace.append({
            "t": round(monotonic() - started, 2),
            "ready": bool(s["is_ready_to_move"]),
            "active": bool(s["has_active_motion"]),
            "error": str(s["last_error"]),
            "fired": bool(s["has_fired_condition"]),
            "xyz": [round(v, 1) for v in (1000 * np.asarray(s["cartesian_position"], float))],
        })
        return s

    def traced_wait_until(r, target_m, abc, timeout_s):
        say("wait_until 目标[mm]", np.round(1000 * np.asarray(target_m), 1).tolist(),
            "timeout", timeout_s)
        return orig_wait_until(r, target_m, abc, timeout_s)

    grasp_run.checked_state = traced_checked_state
    grasp_run.wait_until = traced_wait_until

    # execute_plan 内含一次 RUN 二次确认；驱动自动喂 RUN（现场手扶保护由用户负责）
    saved_stdin = sys.stdin
    sys.stdin = io.StringIO("RUN\n")
    try:
        say(">>> 起点校验通过，发送 RUN 确认并执行抓放")
        completed, note = grasp_run.execute_plan(
            robot, steps, True, 0, readback, abort_empty_grasp=True)
    finally:
        sys.stdin = saved_stdin
    ok = completed
    trial_duration_s = monotonic() - started
    if ok and args.return_home:
        say(">>> 放件完成：先竖直抬离 60 mm，再同连接复位回 SAFE 让出视野")
        st_end = mz.checked_state(robot)
        clear_xyz = np.asarray(st_end["cartesian_position"], dtype=float) + np.array([0.0, 0.0, 0.060])
        clear_abc = list(st_end["cartesian_orientation"])
        mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "抬离 LIN")
        mz.require_accepted(robot.set_desired_cartesian_velocity(0.100), "抬离速度 100 mm/s")
        mz.require_accepted(robot.command_cartesian_pose(clear_xyz, clear_abc), "放后抬离 60 mm")
        orig_wait_until(robot, clear_xyz, clear_abc, 30.0)
        home_stepped(robot)
except Exception as error:
    failure = grasp_run.failure_class(error)
    say("执行中止:", error, "（失败类别", failure, "）")
    bad = [x for x in state_trace if not x["ready"]]
    say("状态轨迹总帧数", len(state_trace), "ready=False 帧数", len(bad))
    for x in bad[:5]:
        say("  掉就绪帧:", x)
    say("  末 8 帧:", state_trace[-8:])
    say(traceback.format_exc())
finally:
    if robot is not None:
        robot.shutdown()
    elapsed = trial_duration_s if trial_duration_s is not None else (monotonic() - started)
    grasp_run.log_attempt(LOG, grasp.get("xyz_mm"), readback, args.group,
                          elapsed, ok, failure,
                          f"{args.group}单次连接抓放;{args.note}")
    say(f"台账已写入 {LOG} result={'成功' if ok else '失败'} failure={failure}")
    (HERE / "_auto_grasp.log").write_text("\n".join(log), encoding="utf-8")
