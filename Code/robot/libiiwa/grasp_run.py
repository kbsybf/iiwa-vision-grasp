"""Execute the step plan produced by app.pipeline on the iiwa. Requires --execute and RUN."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gripper import OPENING_INDEX, opening_percent, set_and_verify_opening  # noqa: E402
from libiiwa import (ControlInterface, ControlMode, ExecutionType, LibIiwa,  # noqa: E402
                     MotionType)
from move_z_close_libiiwa import (PC_IP, PC_PORT, checked_state, near_pose,  # noqa: E402
                                  require_accepted)

# Same 14-byte frame as gripper.OPEN, with the opening byte free.
GRIPPER_FRAME = bytes.fromhex("FF FE FD FC 01 06 02 01 00 64 00 00 00 FB")
BASE_TIMEOUT_S = 45.0


def opening_frame(percent):
    if not 0 <= percent <= 100:
        raise ValueError("gripper opening must be within 0-100")
    frame = bytearray(GRIPPER_FRAME)
    frame[OPENING_INDEX] = percent
    return bytes(frame)


def motion_constant(motion):
    return MotionType.MOTION_TYPE_LIN if motion == "lin" else MotionType.MOTION_TYPE_PTP


def wait_until(robot, target_m, abc, timeout_s):
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        state = checked_state(robot)
        if not state["is_ready_to_move"]:
            raise RuntimeError("移动期间机械臂退出就绪状态")
        if not state["has_active_motion"] and near_pose(state, target_m, abc):
            return state
        sleep(0.15)
    raise RuntimeError(f"{timeout_s:.0f} 秒内未确认到位，流程终止")


def execute_plan(robot, steps, execute, tool_index=0):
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
    if not execute:
        print("预览结束。实机执行请加 --execute 并输入 RUN。")
        return False
    if input("确认运行模式、路径与夹口净空后输入 RUN: ").strip().upper() != "RUN":
        print("已取消，未发送任何指令。")
        return False

    require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "设置标准接口")
    require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "设置位置控制")
    require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "设置异步执行")

    state = checked_state(robot)
    if state["has_active_motion"] or not state["is_ready_to_move"]:
        raise RuntimeError("机械臂未就绪")
    motion_steps = [step for step in steps if step["motion"] != "gripper"]
    if not motion_steps:
        raise RuntimeError("序列里没有运动步骤")
    abc = motion_steps[0]["abc_rad"]
    if not all(np.allclose(step["abc_rad"], abc, atol=1e-6) for step in motion_steps):
        raise RuntimeError("步骤姿态不一致，本脚本只做保持姿态的平移；姿态变化需另行验证")

    for step in steps:
        if step["motion"] == "gripper":
            print(f"夹爪回读开度 {set_and_verify_opening(opening_frame(step['gripper_percent']))}%")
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
    print(f"序列完成，夹爪开度 {opening_percent()}%")
    return True


def log_attempt(path, target, duration_s, ok, failure, note):
    from app.attempts import append_attempt
    xyz = target.get("xyz_mm") if target else None
    append_attempt(path, {
        "trial": "", "time": datetime.now().isoformat(timespec="seconds"),
        "group": "随机", "pose": target.get("pose", "") if target else "",
        "target_x_mm": xyz[0] if xyz else "", "target_y_mm": xyz[1] if xyz else "",
        "target_z_mm": xyz[2] if xyz else "",
        "duration_s": round(duration_s, 1), "result": "成功" if ok else "失败",
        "failure": "无" if ok else failure, "note": note,
    })


TOOL_INDEX = 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="app.pipeline 输出的 JSON")
    parser.add_argument("--execute", action="store_true", help="允许在 RUN 确认后实机运动")
    parser.add_argument("--tool", type=int, default=0, help="控制柜工具数据编号，默认 0 即 Gripper /Tcp1")
    parser.add_argument("--log", type=Path, help="追加试次记录 CSV")
    parser.add_argument("--note", default="", help="写入记录的备注")
    args = parser.parse_args()

    payload = json.loads(args.target.read_text(encoding="utf-8-sig"))
    grasp = payload.get("grasp") or {}
    if grasp.get("status") != "ok":
        parser.exit(2, f"位姿未就绪：{grasp.get('reason', 'unknown')} {grasp.get('detail', '')}\n")
    steps = (payload.get("plan") or {}).get("steps")
    if not steps:
        parser.exit(2, "JSON 中没有 plan.steps，先用 app.pipeline 生成\n")
    for warning in (payload.get("plan") or {}).get("warnings", []):
        print(f"[警告] {warning}")

    print(f"等待 smartPAD 启动 LibIiwa，监听 {PC_IP}:{PC_PORT}", flush=True)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    started = monotonic()
    try:
        robot._communication.set_timeout(2.5)
        completed = execute_plan(robot, steps, args.execute, args.tool)
    except Exception as error:
        print(f"执行中止：{error}，失败类别需现场复核后填写")
        if args.log:
            log_attempt(args.log, {"xyz_mm": grasp.get("xyz_mm")}, monotonic() - started,
                        False, "夹持" if "夹爪" in str(error) else "运动", args.note)
        raise
    finally:
        robot.shutdown()
    if completed and args.log:
        log_attempt(args.log, {"xyz_mm": grasp.get("xyz_mm")}, monotonic() - started,
                    True, "无", args.note)
