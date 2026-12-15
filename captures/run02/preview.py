import sys
import json
import traceback
from pathlib import Path

sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import grasp_run as g
from libiiwa import LibIiwa
from netcfg import PC_IP, PC_PORT

out = Path(__file__).resolve().parent / "preview.log"
log = []


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    log.append(line)


try:
    target = json.loads((Path(__file__).resolve().parent / "target.json").read_text(encoding="utf-8"))
    say("=== 目标序列 ===")
    say("grasp xyz_mm:", [round(x, 1) for x in target["grasp"]["xyz_mm"]])
    for step in target["plan"]["steps"]:
        say(" ", step["name"], step["motion"], step.get("target_mm"), step.get("gripper_percent", ""))

    say("等待 smartPAD 启动 LibIiwa，监听", PC_IP, PC_PORT)
    robot = LibIiwa(ip=PC_IP, port=PC_PORT)
    robot._communication.set_timeout(10.0)
    state = robot.get_state(refresh=True)
    say("柜子已连上")
    say("当前 TCP mm:", [round(x * 1000, 1) for x in state["cartesian_position"]])
    say("错误码:", state["last_error"])

    steps = target["plan"]["steps"]
    start = steps[0]
    import numpy as np
    current_mm = np.asarray(state["cartesian_position"]) * 1000
    target_mm = np.asarray(start["target_mm"])
    distance = float(np.linalg.norm(current_mm - target_mm))
    say("起点到 pre_grasp 距离:", round(distance, 1), "mm")

    problems = g.start_pose_problems(state, steps)
    say("起点校验:", "通过" if not problems else problems)
    robot.shutdown()
except Exception:
    say("ERROR:", traceback.format_exc())
finally:
    out.write_text("\n".join(log), encoding="utf-8")
