import sys
import traceback
from pathlib import Path
from time import sleep

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
from libiiwa import LibIiwa, ControlInterface, ControlMode, MotionType, ExecutionType
from netcfg import PC_IP, PC_PORT

HERE = Path(__file__).resolve().parent
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def status(robot, label):
    s = robot.get_state(refresh=True)
    say(f"{label}: error={s['last_error']} ready={s['is_ready_to_move']} "
        f"active={s['has_active_motion']}")
    return s


try:
    say("连接中", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)
    status(robot, "刚连接")

    for i in range(3):
        sleep(0.5)
        status(robot, f"等待 {i}")

    say("--- 逐项设置，每步后读状态 ---")
    say("set_tool:", robot.set_tool(0))
    status(robot, "set_tool 后")

    say("set_control_interface:",
        robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD))
    status(robot, "set_control_interface 后")

    say("set_control_mode:",
        robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION))
    status(robot, "set_control_mode 后")

    say("set_motion_type:", robot.set_motion_type(MotionType.MOTION_TYPE_LIN))
    status(robot, "set_motion_type 后")

    say("set_execution_type:",
        robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS))
    status(robot, "set_execution_type 后")

    say("set_desired_cartesian_velocity:", robot.set_desired_cartesian_velocity(0.005))
    status(robot, "set_velocity 后")

    say("--- 不清除、不下发，再观察 3 次 ---")
    for i in range(3):
        sleep(0.5)
        status(robot, f"稳定观察 {i}")

    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "diagnose.log").write_text("\n".join(log), encoding="utf-8")
