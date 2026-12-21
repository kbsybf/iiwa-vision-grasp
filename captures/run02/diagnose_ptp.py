"""只读探测：set_motion_type(PTP) 是否触发 ASYNCHRONOUS_MOTION_ERROR。不下发运动。"""
import sys
import traceback
from pathlib import Path
from time import sleep

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
from libiiwa import LibIiwa, MotionType
from netcfg import PC_IP, PC_PORT

HERE = Path(__file__).resolve().parent
log = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    log.append(line)


def status(robot, label):
    s = robot.get_state(refresh=True)
    say(f"{label}: error={s['last_error']}")
    return s


try:
    say("连接")
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)
    status(robot, "刚连接")

    say("set_motion_type(LIN):", robot.set_motion_type(MotionType.MOTION_TYPE_LIN))
    status(robot, "LIN 后")

    say("set_motion_type(PTP):", robot.set_motion_type(MotionType.MOTION_TYPE_PTP))
    status(robot, "PTP 后")
    sleep(1)
    status(robot, "PTP 后 1s")

    say("set_motion_type(LIN) 再切回:", robot.set_motion_type(MotionType.MOTION_TYPE_LIN))
    status(robot, "切回 LIN 后")
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "diagnose_ptp.log").write_text("\n".join(log), encoding="utf-8")
