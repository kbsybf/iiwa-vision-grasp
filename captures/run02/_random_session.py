"""随机摆位连续试次会话：一次连接，循环等待新识别结果并执行抓放。

配合流程（每轮）：
  1. 现场随机摆好物块；
  2. 主控采当前帧 + pipeline 识别，写好 target.json 与 _trial_request.json；
  3. 本进程检测到请求后自动分步复位到 SAFE 起点 → 过闸门 → 6 步抓放 → 写台账(group=随机)。

每轮都做分步 PTP 复位（与 12-22 第 15 行成功流程同口径），不依赖上一轮停机位置。
机器人在整个会话期间保持连接，不 shutdown。
"""
import io
import json
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np

ROOT = Path(r"d:/iiwa-vision-grasp")
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))
import grasp_run  # noqa: E402
import move_z_close_libiiwa as mz  # noqa: E402
from libiiwa import (ControlInterface, ControlMode, ExecutionType,  # noqa: E402
                     LibIiwa, MotionType)
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION  # noqa: E402
import comm_guard  # noqa: E402
import netwait  # noqa: E402
import statecheck  # noqa: E402

HERE = ROOT / "captures" / "run02"
TARGET = HERE / "target.json"
REQUEST = HERE / "_trial_request.json"
STOP = HERE / "_stop_session"
STATUS = HERE / "_random_session.log"
LOG = ROOT / "trials.csv"
SAFE_JOINTS_DEG = np.array([125.38, 16.67, 0.0, -82.68, 0.0, 80.64, 80.38])
HOME_STEPS = 6
TOL_DEG = 0.5
IDLE_TIMEOUT_S = 1800.0

log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)
    STATUS.write_text("\n".join(log), encoding="utf-8")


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
    st = robot.get_state(refresh=True)
    for _ in range(40):
        if st["last_error"].name == "NO_ERROR" and not st["has_fired_condition"] \
                and not st["has_active_motion"] and st["is_ready_to_move"] \
                and not statecheck.problems(st):
            break
        sleep(0.5)
        st = robot.get_state(refresh=True)
    if statecheck.problems(st) or st["last_error"].name != "NO_ERROR" \
            or st["has_fired_condition"] or st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError(f"复位前未就绪: last_error={st['last_error']} ready={st['is_ready_to_move']}")

    q0 = np.asarray(st["joint_position"], dtype=float)
    if np.max(np.abs(np.degrees(q0) - SAFE_JOINTS_DEG)) < TOL_DEG:
        say("已在 SAFE 起点，无需复位")
        return
    mz.require_accepted(robot.set_tool(0), "选择 Gripper")
    mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
    mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
    mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
    mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_PTP), "PTP")
    mz.require_accepted(robot.set_desired_joint_velocity_rel(0.05), "关节速度 5%")
    for i in range(1, HOME_STEPS + 1):
        q_deg = np.degrees(q0) + (SAFE_JOINTS_DEG - np.degrees(q0)) * (i / HOME_STEPS)
        qt = np.radians(q_deg)
        if not robot.command_joint_position(qt):
            raise RuntimeError(f"复位第 {i}/{HOME_STEPS} 步下发被拒")
        arrived, s2, msg = wait_joints(robot, qt)
        if not arrived:
            raise RuntimeError(f"复位第 {i}/{HOME_STEPS} 步未到位: {msg}")
    say("分步复位完成 → SAFE 起点")


def run_trial(robot, trial_no):
    payload = json.loads(TARGET.read_text(encoding="utf-8-sig"))
    grasp = payload.get("grasp") or {}
    steps = (payload.get("plan") or {}).get("steps")
    if not steps:
        raise RuntimeError("target.json 无 plan.steps")
    started = monotonic()
    readback = {"frame_id": payload.get("frame_id", "")}
    ok = False
    failure = "无"
    try:
        home_stepped(robot)
        # 复位到位后 has_active_motion 偶尔回弹一帧，等它连续稳定为静止再进 execute_plan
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
        if problems:
            raise RuntimeError("起点校验未通过: " + "; ".join(problems))
        err = grasp_run.orientation_error_deg(state["cartesian_orientation"], steps[0]["abc_rad"])
        say(f"[{trial_no}] 起点姿态偏差 {err:.2f}°，闸门通过，发送 RUN")
        saved_stdin = sys.stdin
        sys.stdin = io.StringIO("RUN\n")
        try:
            completed, note = grasp_run.execute_plan(robot, steps, True, 0, readback)
        finally:
            sys.stdin = saved_stdin
        ok = completed
    except Exception as error:
        failure = grasp_run.failure_class(error)
        say(f"[{trial_no}] 中止:", error, "（失败类别", failure, "）")
        try:
            robot.command_stop()
        except Exception:
            pass
    finally:
        grasp_run.log_attempt(
            LOG, grasp.get("xyz_mm"), readback, "随机",
            monotonic() - started, ok, failure,
            f"随机摆位#{trial_no};15:43冻结外参;0度竖直顶抓;顶面选点;分步复位")
        say(f"[{trial_no}] 台账已写入 result={'成功' if ok else '失败'} failure={failure}")


robot = None
try:
    say("=== 随机摆位连续试次会话启动 ===")
    robot, waited = netwait.wait_for_connect(
        lambda: LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION),
        timeout=600.0, beat=10.0)
    if robot is None:
        raise RuntimeError("回连超时")
    robot._communication.set_timeout(10.0)
    comm_guard.install_exact_framing(robot)
    say(f"回连耗时 {waited:.1f} s，先复位到 SAFE 起点让机械臂离开视野")
    home_stepped(robot)
    say("已复位到 SAFE，等待逐轮请求")
    trial_no = 0
    last_activity = monotonic()
    while True:
        if STOP.exists():
            say("收到停止标志，会话结束")
            break
        if REQUEST.exists():
            try:
                req = json.loads(REQUEST.read_text(encoding="utf-8"))
            except Exception:
                req = {}
            REQUEST.unlink(missing_ok=True)
            trial_no += 1
            last_activity = monotonic()
            try:
                run_trial(robot, trial_no)
            except Exception:
                say("试次异常:", traceback.format_exc())
        if monotonic() - last_activity > IDLE_TIMEOUT_S:
            say("空闲超时，会话结束")
            break
        sleep(0.4)
except Exception:
    say("会话异常:", traceback.format_exc())
finally:
    if robot is not None:
        robot.shutdown()
    say("会话已结束，连接已释放")
