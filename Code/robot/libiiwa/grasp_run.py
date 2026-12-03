"""Execute the step plan produced by pipeline.py on the iiwa. Requires --execute and RUN."""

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

from gripper import (OPENING_INDEX, gripper_request, opening_percent)  # noqa: E402
from libiiwa import (ControlInterface, ControlMode, ExecutionType, LibIiwa,  # noqa: E402
                     MotionType)
from move_z_close_libiiwa import (PC_IP, PC_PORT, checked_state, near_pose,  # noqa: E402
                                  require_accepted)

# Same 14-byte frame as gripper.OPEN, with the opening byte free.
GRIPPER_FRAME = bytes.fromhex("FF FE FD FC 01 06 02 01 00 64 00 00 00 FB")
BASE_TIMEOUT_S = 45.0
SETTLE_TOLERANCE = 5


def opening_frame(percent):
    if not 0 <= percent <= 100:
        raise ValueError("gripper opening must be within 0-100")
    frame = bytearray(GRIPPER_FRAME)
    frame[OPENING_INDEX] = percent
    return bytes(frame)


def move_gripper(percent, timeout_s=6.0):
    """Drive the gripper and return the opening it actually reaches.

    A closed command cannot reach 0% while a toy is between the fingers, so equality
    with the target is not the success condition. Reaching the target (empty grasp) or
    holding a stable non-target opening (object grasped) both count as settled.
    """
    frame = opening_frame(percent)
    if gripper_request(frame) != frame:
        raise RuntimeError("夹爪动作指令已发送，应答未确认，请在现场检查")
    deadline = monotonic() + timeout_s
    history = []
    while monotonic() < deadline:
        value = opening_percent()
        if value == percent:
            return value
        history.append(value)
        if len(history) >= 3 and len(set(history[-3:])) == 1:
            return value
        sleep(0.25)
    raise RuntimeError(f"夹爪 {timeout_s:g} 秒内既未到 {percent}% 也未稳定")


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
    """Return (completed, note). note carries the readbacks worth keeping in the log."""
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
        return False, ""
    if input("确认运行模式、路径与夹口净空后输入 RUN: ").strip().upper() != "RUN":
        print("已取消，未发送任何指令。")
        return False, ""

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

    notes, held = [], None
    for step in steps:
        if step["motion"] == "gripper":
            value = move_gripper(step["gripper_percent"])
            print(f"夹爪回读开度 {value}%")
            if step["name"] == "close":
                held = value
                if value > step["gripper_percent"] + SETTLE_TOLERANCE:
                    print(f"  夹爪停在 {value}%，说明指间有物体")
                else:
                    print(f"  夹爪合到 {value}%，指间可能是空的，需目视确认")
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
            notes.append(f"TCP@抓取={np.round(1000 * state['cartesian_position'], 1).tolist()}")
        if step["name"] == "lift" and held is not None:
            after = opening_percent()
            notes.append(f"抬升后开度={after}%")
            if abs(after - held) > SETTLE_TOLERANCE:
                print(f"警告：开度由 {held}% 变为 {after}%，可能滑脱")
    print(f"序列完成，夹爪开度 {opening_percent()}%")
    return True, " ".join(notes)


def log_attempt(path, xyz, pose, group, duration_s, ok, failure, note):
    from trials import append_attempt
    append_attempt(path, {
        "trial": "", "time": datetime.now().isoformat(timespec="seconds"),
        "group": group, "pose": pose,
        "target_x_mm": xyz[0] if xyz else "", "target_y_mm": xyz[1] if xyz else "",
        "target_z_mm": xyz[2] if xyz else "",
        "duration_s": round(duration_s, 1), "result": "成功" if ok else "失败",
        "failure": "无" if ok else failure, "note": note,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="pipeline.py 输出的 JSON")
    parser.add_argument("--execute", action="store_true", help="允许在 RUN 确认后实机运动")
    parser.add_argument("--tool", type=int, default=0, help="控制柜工具数据编号，默认 0 即 Gripper /Tcp1")
    parser.add_argument("--ip", default=PC_IP, help=f"上位机自己的 IPv4，默认取自联调包 {PC_IP}")
    parser.add_argument("--port", type=int, default=PC_PORT, help=f"监听端口，默认 {PC_PORT}")
    parser.add_argument("--log", type=Path, help="追加试次记录 CSV")
    parser.add_argument("--group", choices=("固定", "随机"), help="写日志时必填：本轮属于固定点还是随机摆位")
    parser.add_argument("--note", default="", help="写入记录的备注")
    args = parser.parse_args()
    if args.log and not args.group:
        parser.exit(2, "写试次记录必须用 --group 说明是固定点还是随机摆位\n")

    payload = json.loads(args.target.read_text(encoding="utf-8-sig"))
    grasp = payload.get("grasp") or {}
    if grasp.get("status") != "ok":
        parser.exit(2, f"位姿未就绪：{grasp.get('reason', 'unknown')} {grasp.get('detail', '')}\n")
    steps = (payload.get("plan") or {}).get("steps")
    if not steps:
        parser.exit(2, "JSON 中没有 plan.steps，先用 pipeline.py 生成\n")
    for warning in (payload.get("plan") or {}).get("warnings", []):
        print(f"[警告] {warning}")

    print(f"等待 smartPAD 启动 LibIiwa，监听 {args.ip}:{args.port}", flush=True)
    robot = LibIiwa(ip=args.ip, port=args.port)
    started = monotonic()
    try:
        robot._communication.set_timeout(2.5)
        completed, readback = execute_plan(robot, steps, args.execute, args.tool)
    except Exception as error:
        print(f"执行中止：{error}，失败类别需现场复核后填写")
        if args.log:
            log_attempt(args.log, grasp.get("xyz_mm"), payload.get("frame_id", ""), args.group,
                        monotonic() - started, False,
                        "夹持" if "夹爪" in str(error) else "运动", args.note)
        raise
    finally:
        robot.shutdown()
    if completed and args.log:
        log_attempt(args.log, grasp.get("xyz_mm"), payload.get("frame_id", ""), args.group,
                    monotonic() - started, True, "无",
                    " ".join(part for part in (args.note, readback) if part))
