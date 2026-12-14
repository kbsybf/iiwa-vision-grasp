"""首个接触自检的判据测试。

覆盖的错误形态都来自同一条真实失效链：柜内 LibIiwa 与 PC 侧的单/双精度口径
不一致时，libiiwa 的 unpack 不抛异常，只是给出另一组数。这些数长什么样是未知的，
所以判据必须能抓住"明显不是位姿"的几种：全零、1e38 量级、NaN、超限位、超伸展、
以及以度为单位的姿态。
"""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "Code" / "robot" / "libiiwa"
sys.path.insert(0, str(ROBOT_DIR))

import statecheck  # noqa: E402


def good_state():
    return {
        "joint_position": [0.0, -0.30, 0.0, -1.90, 0.0, 1.50, 0.0],
        "cartesian_position": [0.50, 0.10, 0.30],
        "cartesian_orientation": [0.0, 1.50, 0.0],
    }


def with_field(key, value):
    state = good_state()
    state[key] = value
    return state


class GoodStateTests(unittest.TestCase):
    def test_typical_pose_passes(self):
        self.assertEqual(statecheck.problems(good_state()), [])

    def test_joint_limit_boundary_is_inclusive(self):
        # 标称限位本身不算超限：A2 = -120° 就地合法，只有明显越过才报。
        state = with_field("joint_position", [0, math.radians(-120), 0, 0, 0, 0, 0])
        self.assertEqual(statecheck.problems(state), [])

    def test_describe_reports_units(self):
        text = "\n".join(statecheck.describe(good_state()))
        self.assertIn("[deg]", text)
        self.assertIn("[mm]", text)
        self.assertIn("500.0", text)  # 0.50 m 必须显示成 500.0 mm


class StructuralFailureTests(unittest.TestCase):
    def test_all_zero_is_rejected(self):
        # run_without_communication=True 时 libiiwa 正好返回全零，这条同时守住那个分支。
        state = {"joint_position": [0.0] * 7,
                 "cartesian_position": [0.0] * 3,
                 "cartesian_orientation": [0.0] * 3}
        found = statecheck.problems(state)
        self.assertEqual(len(found), 1)
        self.assertIn("全为 0", found[0])

    def test_absurd_magnitude_points_at_precision(self):
        state = with_field("cartesian_position", [3.4e38, 0.0, 0.0])
        found = statecheck.problems(state)
        self.assertEqual(len(found), 1)
        self.assertIn("double_precision", found[0])

    def test_nan_is_rejected(self):
        state = with_field("joint_position", [0, 0, 0, float("nan"), 0, 0, 0])
        self.assertIn("NaN", statecheck.problems(state)[0])

    def test_missing_field_is_rejected(self):
        state = good_state()
        del state["cartesian_orientation"]
        self.assertIn("cartesian_orientation", statecheck.problems(state)[0])

    def test_wrong_length_is_rejected(self):
        state = with_field("joint_position", [0.0] * 6)
        self.assertIn("长度应为 7", statecheck.problems(state)[0])


class ValueFailureTests(unittest.TestCase):
    def test_joint_over_limit_names_the_axis(self):
        state = with_field("joint_position", [0, math.radians(143), 0, 0, 0, 0, 0])
        found = statecheck.problems(state)
        self.assertEqual(len(found), 1)
        self.assertIn("A2", found[0])

    def test_position_beyond_reach_is_rejected(self):
        state = with_field("cartesian_position", [3.0, 0.0, 0.0])
        self.assertIn("伸展", statecheck.problems(state)[0])

    def test_position_too_close_to_base_is_rejected(self):
        state = with_field("cartesian_position", [0.01, 0.0, 0.0])
        self.assertIn("小于", statecheck.problems(state)[0])

    def test_degrees_in_radians_slot_is_rejected(self):
        # 姿态若以度上报，B 会是 90 这种数，而 libiiwa 走线约定是弧度。
        state = with_field("cartesian_orientation", [0.0, 90.0, 0.0])
        found = statecheck.problems(state)
        self.assertEqual(len(found), 1)
        self.assertIn("度", found[0])


BAD_STATE = {"joint_position": [0.0] * 7,
             "cartesian_position": [3.4e38, 0.0, 0.0],
             "cartesian_orientation": [0.0] * 3}

# read_iiwa 在真正建连之前会 bind 一次（监听前置自检），所以跑 main() 就必须给
# 一个本机动得了的地址。这里用回环 + 端口 0（交给系统分配），把"这台机器此刻
# 是否在机器人网段"这个变量从被测行为里剔掉；本文件测的是状态判据，不是网卡。
# 自检本身有没有拦住错误地址，由 test_netpreflight 用真实网卡地址负责。
LOOPBACK_ARGS = ("--ip", "127.0.0.1", "--port", "0")


class ScriptBehaviourTests(unittest.TestCase):
    """脚本必须真的因为自检失败而收工，不是"算了但没管"。

    只检查源码里出现 `problems(state)` 和 `sys.exit(2)` 是不够的：把判断条件写成
    `if False:` 之后这两行都还在，测试照样通过（本文件第一版就是这样，被变异验证
    抓出来了）。所以这里注入假机器人、真跑 main()，用退出码和 stdout 判断行为。
    """

    def run_main(self, state, argv=()):
        """跑一遍 main()，返回 (退出码, 输出, 构造参数, 是否关了连接)。"""
        import contextlib
        import io

        import read_iiwa

        record = {"kwargs": {}, "closed": False}

        class FakeRobot:
            def __init__(self, **kwargs):
                record["kwargs"] = kwargs

            def get_state(self, refresh=False):
                return state

            def shutdown(self):
                record["closed"] = True

        original = read_iiwa.LibIiwa
        read_iiwa.LibIiwa = FakeRobot
        buffer = io.StringIO()
        saved = sys.argv
        sys.argv = ["read_iiwa.py", *LOOPBACK_ARGS, *argv]
        code = None
        try:
            with contextlib.redirect_stdout(buffer):
                read_iiwa.main()
        except SystemExit as exit_error:
            code = exit_error.code
        finally:
            sys.argv = saved
            read_iiwa.LibIiwa = original
        return code, buffer.getvalue(), record["kwargs"], record["closed"]

    def test_bad_state_exits_with_2(self):
        code, _, _, _ = self.run_main(BAD_STATE)
        self.assertEqual(code, 2)

    def test_bad_state_output_names_the_precision_knob(self):
        _, output, _, _ = self.run_main(BAD_STATE)
        self.assertIn("FAIL", output)
        self.assertIn("double_precision", output)

    def test_good_state_does_not_exit(self):
        code, output, kwargs, _ = self.run_main(good_state())
        self.assertIsNone(code)
        self.assertIn("PASS", output)
        self.assertFalse(kwargs["double_precision"])

    def test_double_flag_reaches_the_constructor(self):
        _, _, kwargs, _ = self.run_main(good_state(), argv=("--double",))
        self.assertTrue(kwargs["double_precision"])

    def test_connection_is_closed_even_on_failure(self):
        # 单连接、无重连：漏掉 shutdown，下一次运行就得去 smartPAD 重启应用。
        code, _, _, closed = self.run_main(BAD_STATE)
        self.assertEqual(code, 2)
        self.assertTrue(closed)

    def test_behaviour_tests_do_not_depend_on_the_local_nic(self):
        """把 netcfg 里的地址换成一台不存在的机器，本文件的行为判据不许跟着变。

        2026-12-11 之前这里漏了：run_main() 用 read_iiwa 的默认 --ip，前置自检
        会真的 bind PC_IP，于是笔记本一离开机器人网段（以太网 Disconnected、
        地址落在 169.254.x），这 5 项就恒红，退出码统一是 3。恒红的套件比没有
        测试更糟——它把真回归也一起染成红色，没人再分辨。
        这条守卫的判据是行为级的：改掉默认地址，结论必须不变。
        """
        from unittest import mock

        import read_iiwa

        with mock.patch.object(read_iiwa, "PC_IP", "203.0.113.7"):
            code, _, _, _ = self.run_main(BAD_STATE)
        self.assertEqual(code, 2, "状态判据不该因为本机网卡地址变了而改变")


if __name__ == "__main__":
    unittest.main()
