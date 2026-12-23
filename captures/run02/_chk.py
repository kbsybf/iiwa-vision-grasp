import sys
sys.path.insert(0, r"d:\iiwa-vision-grasp")
sys.path.insert(0, r"d:\iiwa-vision-grasp\Code\robot\libiiwa")
import numpy as np
from libiiwa import LibIiwa
from netcfg import PC_IP, PC_PORT, DOUBLE_PRECISION
import gripper
import statecheck

robot = LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION)
robot._communication.set_timeout(15.0)
s = robot.get_state(refresh=True)
q = np.degrees(np.asarray(s["joint_position"], float))
margins = [statecheck.JOINT_LIMIT_DEG[i] - abs(q[i]) for i in range(7)]
print("TCP mm:", (1000 * np.asarray(s["cartesian_position"], float)).round(1).tolist())
print("ABC rad:", np.asarray(s["cartesian_orientation"], float).round(3).tolist())
print("Joint deg:", q.round(1).tolist())
print("Joint margins:", [round(x, 1) for x in margins])
print("Error:", s["last_error"])
print("Ready:", s["is_ready_to_move"], "Active:", s["has_active_motion"], "Condition:", s["has_fired_condition"])
print("Gripper:", gripper.opening_percent(), "%")
robot.shutdown()
