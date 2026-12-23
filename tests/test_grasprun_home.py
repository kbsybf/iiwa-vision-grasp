"""自动回起点（--home-joints）的安全性质测试。

现场事实：起点姿态闸门 5° 会拒绝"姿态不对就开抓"，但允许先关节 PTP 复位到
现场验证过的高位安全构型（SAFE_JOINTS_DEG，姿态与 plan 一致、各轴余量充足）
再过闸门。这批测试锁住：
  - 目标构型越限/余量不足时一条指令都不发；
  - 复位确实下发 command_joint_position，且到位后才进入抓取序列；
  - 复位后姿态仍不过闸门照样拒绝，不放宽 5° 闸门；
  - --home-joints 参数校验（7 个角度，逗号/分号分隔）。
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))

import grasp_run  # noqa: E402
from grasp.pose import tool_rotation  # noqa: E402
from grasp.sequence import plan  # noqa: E402
from libiiwa import Error  # noqa: E402

# 12-22 现场 try_grasp_once.py 阶段0 已多次实测的安全构型（度）：
# 复位后 TCP [-298.2, 420.1, 571.3]、tilt 27.1°、最小余量 19.7°。
SAFE_JOINTS_DEG = [125.91, 16.28, 7.48, -85.36, 150.25, -79.18, -90.0]
# 该构型对应的笛卡尔姿态（plan 的 tool_abc_rad，与 5° 闸门一致）
SAFE_ABC = [-2.278, 0.471, -3.105]
# 38.6° 偏差的"当前姿态"（12-22 重抓被拒时的实测读数，度）
OFF_ABC_DEG = [-152.75, 10.67, 146.51]

GRASP = np.eye(4)
GRASP[:3, :3] = tool_rotation(0)
# 12-22 真实抓取 TCP Z≈202.35 mm，SAFE 复位后 TCP Z=571.3 mm 高于抓取点
GRASP[:3, 3] = [300, 100, 202.35]
STEPS = plan(GRASP)["steps"]
# 12-22 主链路 plan 的 abc_rad 就是 SAFE 构型的实测 27° 姿态，
# 让闸门目标与该构型一致（否则垂直顶抓 [0,0,π] 与 27° 实测姿态本身差 27°）。
for _step in STEPS:
    if _step["motion"] != "gripper":
        _step["abc_rad"] = list(SAFE_ABC)


def state_at(abc_rad=None, xyz_mm=(300.0, 100.0, 800.0), joints_deg=None):
    return {
        "joint_position": np.radians(joints_deg if joints_deg is not None else SAFE_JOINTS_DEG).tolist(),
        "cartesian_position": [v / 1000.0 for v in xyz_mm],
        "cartesian_orientation": list(abc_rad if abc_rad is not None else SAFE_ABC),
        "last_error": Error.NO_ERROR,
        "has_fired_condition": False,
        "has_active_motion": False,
        "is_ready_to_move": True,
    }


class HomeRobot:
    """模拟 PTP 复位：command_joint_position 把关节与姿态一起带到安全构型。"""

    def __init__(self, state, arrives=True, reject_joint=False, jog_after_home=None,
                 bounce_once_after_arrive=False):
        self.state = state
        self.commands = []
        self.joint_targets = []
        self.arrives = arrives
        self.reject_joint = reject_joint
        self.jog_after_home = jog_after_home
        self.bounce_once_after_arrive = bounce_once_after_arrive
        self._bounced = False

    def get_state(self, refresh=False):
        if self.bounce_once_after_arrive and self.joint_targets and not self._bounced:
            # 模拟实机到位后先回一帧静止、紧接着回弹一帧 has_active_motion=True
            if not hasattr(self, "_poll_after_move"):
                self._poll_after_move = 0
            self._poll_after_move += 1
            if self._poll_after_move == 2:
                self._bounced = True
                bounced = dict(self.state)
                bounced["has_active_motion"] = True
                return bounced
        return self.state

    def set_tool(self, index):
        self.commands.append("set_tool")
        return True

    def set_control_interface(self, value):
        self.commands.append("set_control_interface")
        return True

    def set_control_mode(self, value):
        self.commands.append("set_control_mode")
        return True

    def set_execution_type(self, value):
        self.commands.append("set_execution_type")
        return True

    def set_motion_type(self, value):
        self.commands.append("set_motion_type")
        return True

    def set_desired_cartesian_velocity(self, value):
        self.commands.append("set_velocity")
        return True

    def set_desired_joint_velocity_rel(self, value):
        self.commands.append("set_joint_velocity")
        return True

    def command_joint_position(self, q):
        self.commands.append("joint_move")
        self.joint_targets.append(np.degrees(np.asarray(q, dtype=float)).tolist())
        if self.reject_joint or not self.arrives:
            return not self.reject_joint
        self.state["joint_position"] = [float(v) for v in q]
        if self.jog_after_home is not None:
            self.state["cartesian_orientation"] = list(self.jog_after_home)
        else:
            self.state["cartesian_orientation"] = list(SAFE_ABC)
        self.state["cartesian_position"] = [-0.2982, 0.4201, 0.5713]
        return True

    def command_cartesian_pose(self, xyz, abc):
        self.commands.append("move")
        self.state["cartesian_position"] = [float(v) for v in xyz]
        self.state["cartesian_orientation"] = [float(v) for v in abc]
        return True

    def command_stop(self):
        self.commands.append("stop")
        return True


class HomeToJointsTests(unittest.TestCase):
    def test_safe_target_passes_and_moves_joints(self):
        robot = HomeRobot(state_at(abc_rad=np.radians(OFF_ABC_DEG).tolist()))
        state = grasp_run.home_to_joints(robot, SAFE_JOINTS_DEG, timeout_s=1.0)
        self.assertIn("joint_move", robot.commands)
        self.assertIn("set_joint_velocity", robot.commands)
        self.assertEqual(grasp_run.start_pose_problems(state, STEPS), [])

    def test_target_with_insufficient_margin_is_rejected_before_any_command(self):
        robot = HomeRobot(state_at())
        # A4 标称 ±120°，填 115° 余量仅 5° < 10° 下限
        bad = list(SAFE_JOINTS_DEG)
        bad[3] = 115.0
        with self.assertRaises(ValueError) as caught:
            grasp_run.home_to_joints(robot, bad, timeout_s=1.0)
        self.assertIn("余量", str(caught.exception))
        self.assertEqual(robot.commands, [])

    def test_non_seven_angles_is_rejected(self):
        robot = HomeRobot(state_at())
        with self.assertRaises(ValueError):
            grasp_run.home_to_joints(robot, SAFE_JOINTS_DEG[:6], timeout_s=1.0)
        self.assertEqual(robot.commands, [])

    def test_controller_rejecting_joint_move_raises(self):
        robot = HomeRobot(state_at(), reject_joint=True)
        with self.assertRaises(RuntimeError) as caught:
            grasp_run.home_to_joints(robot, SAFE_JOINTS_DEG, timeout_s=1.0)
        self.assertIn("拒绝", str(caught.exception))

    def test_timeout_when_joints_never_arrive(self):
        # 起始关节远离目标且 command_joint_position 不更新关节，模拟下发后一直没到位
        robot = HomeRobot(state_at(joints_deg=[0.0] * 7), arrives=False)
        with self.assertRaises(RuntimeError) as caught:
            grasp_run.home_to_joints(robot, SAFE_JOINTS_DEG, timeout_s=0.05)
        self.assertIn("未确认", str(caught.exception))
        self.assertIn("stop", robot.commands)

    def test_large_joint_delta_is_automatically_stepped(self):
        # 12-22 实测放件后停机构型与 SAFE 最大差 ~47°：自动按 <=10°/步 拆成 5 步
        post_place = [134.59, 37.44, 7.49, -116.88, 128.35, -41.72, -44.14]
        robot = HomeRobot(state_at(joints_deg=post_place, abc_rad=np.radians(OFF_ABC_DEG).tolist()))
        state = grasp_run.home_to_joints(robot, SAFE_JOINTS_DEG, timeout_s=1.0, max_step_deg=10.0)
        self.assertEqual(len(robot.joint_targets), 5)
        prev = np.asarray(post_place)
        for waypoint in robot.joint_targets:
            step_delta = float(np.max(np.abs(np.asarray(waypoint) - prev)))
            self.assertLessEqual(step_delta, 10.0 + 1e-6)
            prev = np.asarray(waypoint)
        np.testing.assert_allclose(np.degrees(state["joint_position"]), SAFE_JOINTS_DEG, atol=1e-4)

    def test_single_frame_motion_bounce_after_home_is_absorbed(self):
        robot = HomeRobot(state_at(abc_rad=np.radians(OFF_ABC_DEG).tolist()),
                          bounce_once_after_arrive=True)
        state = grasp_run.home_to_joints(robot, SAFE_JOINTS_DEG, timeout_s=1.0)
        self.assertFalse(state["has_active_motion"])
        self.assertTrue(robot._bounced)


class ExecutePlanWithHomeTests(unittest.TestCase):
    def run_plan(self, robot, home_joints=None):
        buffer = io.StringIO()
        with mock.patch.object(grasp_run, "move_gripper", return_value=0), \
                mock.patch.object(grasp_run, "opening_percent", return_value=0), \
                mock.patch("builtins.input", return_value="RUN"), \
                contextlib.redirect_stdout(buffer):
            grasp_run.execute_plan(robot, STEPS, True, readback={}, home_joints=home_joints)
        return buffer.getvalue()

    def test_off_pose_is_homed_then_grasp_proceeds(self):
        off = np.radians(OFF_ABC_DEG).tolist()
        robot = HomeRobot(state_at(abc_rad=off))
        with self.assertRaises(RuntimeError) as caught:
            self.run_plan(robot)  # 不带 --home-joints：被闸门拒
        self.assertIn("起点校验未通过", str(caught.exception))
        self.assertNotIn("joint_move", robot.commands)

        robot2 = HomeRobot(state_at(abc_rad=off))
        self.run_plan(robot2, home_joints=SAFE_JOINTS_DEG)
        self.assertIn("joint_move", robot2.commands)
        self.assertIn("move", robot2.commands)

    def test_still_off_pose_after_home_is_still_rejected(self):
        off = np.radians(OFF_ABC_DEG).tolist()
        robot = HomeRobot(state_at(abc_rad=off), jog_after_home=off)
        with self.assertRaises(RuntimeError) as caught:
            self.run_plan(robot, home_joints=SAFE_JOINTS_DEG)
        self.assertIn("起点校验未通过", str(caught.exception))
        self.assertNotIn("move", robot.commands)

    def test_preview_with_home_mentions_auto_reset_and_sends_nothing(self):
        off = np.radians(OFF_ABC_DEG).tolist()
        robot = HomeRobot(state_at(abc_rad=off))
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            result = grasp_run.execute_plan(robot, STEPS, False, home_joints=SAFE_JOINTS_DEG)
        self.assertEqual(result, (False, ""))
        self.assertIn("自动复位", buffer.getvalue())
        self.assertNotIn("joint_move", robot.commands)
        self.assertNotIn("move", robot.commands)


class HomeJointsArgTests(unittest.TestCase):
    def run_main_home(self, raw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "target.json"
        target.write_text(json.dumps({
            "frame_id": "home-arg",
            "grasp": {"status": "ok", "xyz_mm": [300.0, 100.0, 650.0]},
            "plan": {"steps": STEPS, "warnings": []},
        }), encoding="utf-8")
        saved_argv = sys.argv
        argv = ["grasp_run.py", "--target", str(target),
                "--home-joints", raw]
        captured = {}
        with mock.patch.object(grasp_run.netwait, "wait_for_connect",
                               side_effect=SystemExit(99)), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            sys.argv = argv
            try:
                grasp_run.main()
            except SystemExit as error:
                captured["code"] = error.code
            finally:
                sys.argv = saved_argv
        return captured.get("code")

    def test_seven_angles_accepted(self):
        # 过参数校验后会进入回连（此处用 SystemExit(99) 标记）
        self.assertEqual(self.run_main_home(",".join(str(v) for v in SAFE_JOINTS_DEG)), 99)

    def test_wrong_count_rejected_with_code_2(self):
        self.assertEqual(self.run_main_home("1,2,3"), 2)

    def test_non_numeric_rejected_with_code_2(self):
        self.assertEqual(self.run_main_home("125,,7,-85,150,-79,-90"), 2)


if __name__ == "__main__":
    unittest.main()
