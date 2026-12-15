import sys
import traceback
from pathlib import Path

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
from libiiwa import LibIiwa
from netcfg import PC_IP, PC_PORT

HERE = Path(__file__).resolve().parent
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


def status(robot, label):
    s = robot.get_state(refresh=True)
    say(f"{label}: error={s['last_error']} ready={s['is_ready_to_move']}")
    return s


try:
    say("连接中")
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)
    status(robot, "刚连接")

    say("调用 get_last_error(clear_after_read=True)")
    err = robot.get_last_error(clear_after_read=True)
    say("返回:", err)
    status(robot, "clear 后")
    status(robot, "clear 后再读")

    say("调用 get_last_error(clear_after_read=False)")
    err = robot.get_last_error(clear_after_read=False)
    say("返回:", err)
    status(robot, "no-clear 后")

    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    (HERE / "diagnose_clear.log").write_text("\n".join(log), encoding="utf-8")
