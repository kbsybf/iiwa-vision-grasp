"""只读一次当前状态：就绪位 + 关节角 + 姿态 + 与 plan 的夹角。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"d:/iiwa-vision-grasp")
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))
from libiiwa import LibIiwa  # noqa: E402
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION  # noqa: E402
import netwait  # noqa: E402
import statecheck  # noqa: E402

PLAN_ABC = np.array([-2.278, 0.471, -3.105])

robot, waited = netwait.wait_for_connect(
    lambda: LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION),
    timeout=120.0, beat=10.0)
if robot is None:
    print("回连超时")
else:
    robot._communication.set_timeout(10.0)
    s = robot.get_state(refresh=True)
    print(f"回连 {waited:.1f}s")
    print(f"last_error={s['last_error']} fired={s['has_fired_condition']} "
          f"ready={s['is_ready_to_move']} active={s['has_active_motion']}")
    print(f"joints[deg]={np.degrees(s['joint_position']).round(2).tolist()}")
    print(f"XYZ[mm]={(1000*np.asarray(s['cartesian_position'])).round(1).tolist()}")
    print(f"ABC[deg]={np.degrees(s['cartesian_orientation']).round(2).tolist()}")
    from scipy.spatial.transform import Rotation
    err = np.degrees((Rotation.from_euler('ZYX', PLAN_ABC).inv()
                      * Rotation.from_euler('ZYX', s['cartesian_orientation'])).magnitude())
    print(f"与 plan 姿态夹角={err:.2f}° (闸门 5°)")
    print(f"statecheck={statecheck.problems(s)}")
    robot.shutdown()
