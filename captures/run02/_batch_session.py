"""长连接保活连续试次会话：一次启动 LibIiwa，连跑多轮抓放并自动回 SAFE。

特性：
  - 接入 comm_guard.install_exact_framing 防止 TCP 拆包/EOF 误报；
  - 空闲等摆件期间每 0.5 s 读一次 get_state(refresh=True) 保活不断连；
  - 收到 _trial_request.json 后立刻跑 6 步抓放（开启 abort_empty_grasp=True），
    记录纯执行耗时到 --log CSV，放件后先竖直抬离 60 mm 再 10% 速度 6 步回 SAFE；
  - 每轮结束写 _trial_done.json 供外部立即读取结果；收到 _stop_session 后优雅退出。
"""
import argparse
import io
import json
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import numpy as np

ROOT = Path(r"d:/iiwa-vision-grasp")
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))
sys.path.insert(0, str(ROOT))
import comm_guard  # noqa: E402
import grasp_run  # noqa: E402
import move_z_close_libiiwa as mz  # noqa: E402
from libiiwa import (ControlInterface, ControlMode, ExecutionType,  # noqa: E402
                     LibIiwa, MotionType)
from netcfg import DOUBLE_PRECISION, PC_IP, PC_PORT  # noqa: E402
import netwait  # noqa: E402
import statecheck  # noqa: E402

HERE = ROOT / "captures" / "run02"
TARGET = HERE / "target.json"
REQUEST = HERE / "_trial_request.json"
DONE = HERE / "_trial_done.json"
STOP = HERE / "_stop_session"
STATUS = HERE / "_batch_session.log"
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
        sleep(0.10)
    return False, s, "超时"


def home_stepped(robot):
    st = robot.get_state(refresh=True)
    for _ in range(40):
        if st["last_error"].name == "NO_ERROR" and not st["has_fired_condition"] \
                and not st["has_active_motion"] and st["is_ready_to_move"] \
                and not statecheck.problems(st):
            break
        sleep(0.25)
        st = robot.get_state(refresh=True)
    if statecheck.problems(st) or st["last_error"].name != "NO_ERROR" \
            or st["has_fired_condition"] or st["has_active_motion"] or not st["is_ready_to_move"]:
        raise RuntimeError(f"复位前未就绪: last_error={st['last_error']} ready={st['is_ready_to_move']}")

    q0 = np.asarray(st["joint_position"], dtype=float)
    if np.max(np.abs(np.degrees(q0) - SAFE_JOINTS_DEG)) < TOL_DEG:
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
        if not robot.command_joint_position(qt):
            raise RuntimeError(f"复位第 {i}/{HOME_STEPS} 步下发被拒")
        arrived, _, msg = wait_joints(robot, qt)
        if not arrived:
            raise RuntimeError(f"复位第 {i}/{HOME_STEPS} 步未到位: {msg}")
    say("已 6 步回高位 SAFE")


def ensure_gripper_open():
    try:
        opening = grasp_run.opening_percent()
        if opening < 95:
            say(f"当前夹爪开度 {opening}%，先张开到 100%")
            grasp_run.move_gripper(100)
    except Exception as err:
        say(f"检查/张开夹爪失败: {err}")
        raise


def lift_and_home_safe(robot):
    """低位先张爪并竖直抬高 80 mm 避开物块，再 6 步回高位 SAFE。"""
    st = mz.checked_state(robot)
    z_m = float(st["cartesian_position"][2])
    if z_m < 0.40:
        ensure_gripper_open()
        clear_xyz = np.asarray(st["cartesian_position"], dtype=float) + np.array([0.0, 0.0, 0.080])
        clear_abc = list(st["cartesian_orientation"])
        mz.require_accepted(robot.set_tool(0), "选择 Gripper")
        mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
        mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
        mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
        mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "抬离 LIN")
        mz.require_accepted(robot.set_desired_cartesian_velocity(0.060), "抬离 60 mm/s")
        mz.require_accepted(robot.command_cartesian_pose(clear_xyz, clear_abc), "低位先竖直抬离 80 mm")
        grasp_run.wait_until(robot, clear_xyz, clear_abc, 30.0)
        say(f"已从低位 Z={z_m*1000:.1f} mm 竖直抬离 80 mm")
    home_stepped(robot)


def run_trial(robot, req, log_path, default_group, default_note):
    payload = json.loads(TARGET.read_text(encoding="utf-8-sig"))
    grasp = payload.get("grasp") or {}
    steps = (payload.get("plan") or {}).get("steps")
    if not steps:
        raise RuntimeError("target.json 无 plan.steps")
    group = req.get("group") or default_group
    note_tag = req.get("note") or default_note
    started = monotonic()
    trial_duration_s = None
    readback = {"frame_id": payload.get("frame_id", "")}
    ok = False
    failure = "无"
    err_msg = ""
    try:
        home_stepped(robot)
        ensure_gripper_open()
        auto_yaw = grasp.get("auto_yaw") or {}
        if req.get("align_a7") or auto_yaw.get("applied"):
            mz.require_accepted(robot.set_tool(0), "选择 Gripper")
            mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
            mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
            mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
            say(f"[{note_tag}] A7 对齐: delta_yaw={auto_yaw.get('delta_yaw_deg')}° -> target_a7={auto_yaw.get('target_a7_deg')}°")
            grasp_run.align_a7_to_plan(robot, steps[0]["abc_rad"])
        settled = 0
        for _ in range(20):
            state = mz.checked_state(robot)
            if not state["has_active_motion"] and state["is_ready_to_move"]:
                settled += 1
                if settled >= 2:
                    break
            else:
                settled = 0
            sleep(0.10)
        problems = grasp_run.start_pose_problems(state, steps)
        if problems:
            raise RuntimeError("起点校验未通过: " + "; ".join(problems))
        err = grasp_run.orientation_error_deg(state["cartesian_orientation"], steps[0]["abc_rad"])
        say(f"[{note_tag}] 起点偏差 {err:.2f}°，执行 6 步抓放")
        saved_stdin = sys.stdin
        sys.stdin = io.StringIO("RUN\n")
        try:
            completed, _ = grasp_run.execute_plan(
                robot, steps, True, 0, readback, abort_empty_grasp=True)
        finally:
            sys.stdin = saved_stdin
        ok = completed
        trial_duration_s = monotonic() - started
        if ok:
            st_end = mz.checked_state(robot)
            clear_xyz = np.asarray(st_end["cartesian_position"], dtype=float) + np.array([0.0, 0.0, 0.060])
            clear_abc = list(st_end["cartesian_orientation"])
            mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "抬离 LIN")
            mz.require_accepted(robot.set_desired_cartesian_velocity(0.100), "抬离 100 mm/s")
            mz.require_accepted(robot.command_cartesian_pose(clear_xyz, clear_abc), "放后抬离 60 mm")
            grasp_run.wait_until(robot, clear_xyz, clear_abc, 30.0)
            home_stepped(robot)
    except Exception as error:
        failure = grasp_run.failure_class(error)
        err_msg = str(error)
        say(f"[{note_tag}] 中止: {error}（失败类别 {failure}）")
        try:
            robot.command_stop()
        except Exception:
            pass
        try:
            sleep(0.3)
            lift_and_home_safe(robot)
        except Exception as rec_err:
            say(f"[{note_tag}] 失败后自动抬离回 SAFE 失败: {rec_err}")
    finally:
        elapsed = trial_duration_s if trial_duration_s is not None else (monotonic() - started)
        grasp_run.log_attempt(
            log_path, grasp.get("xyz_mm"), readback, group,
            elapsed, ok, failure, f"{group}长连接抓放;{note_tag}")
        done_info = {
            "frame_id": payload.get("frame_id", ""),
            "note": note_tag,
            "ok": ok,
            "failure": failure,
            "error": err_msg,
            "duration_s": round(elapsed, 1),
            "opening_after_close": readback.get("opening_after_close"),
            "opening_after_lift": readback.get("opening_after_lift"),
            "tcp_grasp_mm": readback.get("tcp_grasp_mm"),
        }
        DONE.write_text(json.dumps(done_info, ensure_ascii=False, indent=2), encoding="utf-8")
        say(f"[{note_tag}] 已写台账 result={'成功' if ok else '失败'} failure={failure} "
            f"t={elapsed:.1f}s open={readback.get('opening_after_close')}%->{readback.get('opening_after_lift')}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("固定", "随机"), default="固定")
    parser.add_argument("--log", type=Path, default=ROOT / "logs" / "fixed_10_20261223.csv")
    parser.add_argument("--note", default="12-23_16:01新外参;提速20/100")
    args = parser.parse_args()

    STOP.unlink(missing_ok=True)
    DONE.unlink(missing_ok=True)
    robot = None
    try:
        say(f"=== 长连接保活批量会话启动 ({args.group} -> {args.log}) ===")
        robot, waited = netwait.wait_for_connect(
            lambda: LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION),
            timeout=600.0, beat=10.0)
        if robot is None:
            raise RuntimeError("回连超时")
        robot._communication.set_timeout(10.0)
        comm_guard.install_exact_framing(robot)
        say(f"回连耗时 {waited:.1f} s，确认 SAFE 起点")
        lift_and_home_safe(robot)
        say("CONNECTED_READY: 已就绪在 SAFE，保持 0.5 s 心跳等待逐轮请求")
        last_activity = monotonic()
        last_hb = monotonic()
        while True:
            if STOP.exists():
                say("收到停止标志，会话正常结束")
                break
            if REQUEST.exists():
                try:
                    req = json.loads(REQUEST.read_text(encoding="utf-8-sig"))
                except Exception:
                    req = {}
                REQUEST.unlink(missing_ok=True)
                DONE.unlink(missing_ok=True)
                last_activity = monotonic()
                if req.get("action") == "home":
                    lift_and_home_safe(robot)
                    DONE.write_text(json.dumps({"action": "home", "ok": True}, ensure_ascii=False), encoding="utf-8")
                else:
                    run_trial(robot, req, args.log, args.group, args.note)
                last_hb = monotonic()
                continue
            if monotonic() - last_activity > IDLE_TIMEOUT_S:
                say("空闲超时，会话结束")
                break
            if monotonic() - last_hb >= 0.5:
                st = robot.get_state(refresh=True)
                if st["last_error"].name != "NO_ERROR":
                    say(f"心跳发现柜侧状态异常: {st['last_error']}")
                last_hb = monotonic()
            sleep(0.10)
    except Exception:
        say("会话异常:", traceback.format_exc())
    finally:
        if robot is not None:
            robot.shutdown()
        say("会话已结束，连接已释放")


if __name__ == "__main__":
    main()
