"""用新识别的 target.json 抓放：一次连接，先只读状态，满足闸门才发 RUN。"""
import io
import json
import sys
import traceback
from pathlib import Path
from time import monotonic

import numpy as np

ROOT = Path(r"d:/iiwa-vision-grasp")
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))
import grasp_run  # noqa: E402
import move_z_close_libiiwa as mz  # noqa: E402
from libiiwa import LibIiwa  # noqa: E402
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION  # noqa: E402
import netwait  # noqa: E402

HERE = ROOT / "captures" / "run02"
TARGET = HERE / "target.json"
LOG = ROOT / "trials.csv"
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


payload = json.loads(TARGET.read_text(encoding="utf-8-sig"))
grasp = payload.get("grasp") or {}
steps = (payload.get("plan") or {}).get("steps")
robot = None
started = monotonic()
readback = {"frame_id": payload.get("frame_id", "")}
ok = False
failure = "无"
try:
    say("=== 新识别 target 抓放 ===")
    robot, waited = netwait.wait_for_connect(
        lambda: LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION),
        timeout=180.0, beat=10.0)
    if robot is None:
        raise grasp_run.FailureAbort("等待柜内 LibIiwa 回连超时", "通信")
    robot._communication.set_timeout(10.0)
    say(f"回连耗时 {waited:.1f} s")

    state = mz.checked_state(robot)
    say(f"last_error={state['last_error']} fired={state['has_fired_condition']} "
        f"ready={state['is_ready_to_move']} active={state['has_active_motion']}")
    say(f"关节[deg]={np.degrees(state['joint_position']).round(2).tolist()}")
    err = grasp_run.orientation_error_deg(state["cartesian_orientation"], steps[0]["abc_rad"])
    say(f"起点姿态与 plan 夹角={err:.2f}°（闸门 {grasp_run.ORIENT_GATE_DEG:g}°）")
    problems = grasp_run.start_pose_problems(state, steps)
    if problems:
        say("起点校验未通过，未下发任何运动指令:", "; ".join(problems))
        raise RuntimeError("起点校验未通过：" + "; ".join(problems))

    saved_stdin = sys.stdin
    sys.stdin = io.StringIO("RUN\n")
    try:
        say(">>> 起点校验通过，发送 RUN 确认执行抓放")
        completed, note = grasp_run.execute_plan(robot, steps, True, 0, readback)
    finally:
        sys.stdin = saved_stdin
    ok = completed
except Exception as error:
    failure = grasp_run.failure_class(error)
    say("执行中止:", error, "（失败类别", failure, "）")
finally:
    if robot is not None:
        robot.shutdown()
    grasp_run.log_attempt(LOG, grasp.get("xyz_mm"), readback, "固定",
                          monotonic() - started, ok, failure,
                          "重新识别物块后抓放;27度实测姿态;provisional外参")
    say(f"台账已写入 result={'成功' if ok else '失败'} failure={failure}")
    (HERE / "_grasp_new_target.log").write_text("\n".join(log), encoding="utf-8")
