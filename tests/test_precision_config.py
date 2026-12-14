"""单/双精度口径的单一来源测试。

为什么单独一个文件：libiiwa 只按"每个值几字节"拆状态帧。柜侧按双精度发、PC 侧按
单精度解，状态侧**不抛异常**、只给一组假数（形态由 statecheck 兜），命令侧才报错。
2026-12-08 从柜侧「站点 / 过程数据」页读出 `Use double precision = false`，但那个值
此前只活在 `read_iiwa --double` 的帮助文本里：两个会真的驱动机器人的入口
（`grasp_run` / `move_z_close_libiiwa`）都不传这个参数，于是"改了一处、忘了另一处"
必然发生。今天把口径收到 `netcfg.DOUBLE_PRECISION` 一处。

用例全是行为判据：注入假 LibIiwa 断言构造参数，不连机器人、不发任何指令。
另一层守卫是常量同一性——某个脚本若又把 `False` 写死回构造函数，这里的 `assertIs`
会红，而不是等现场从假位姿里猜。
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "Code" / "robot" / "libiiwa"
sys.path.insert(0, str(ROBOT_DIR))

import grasp_run  # noqa: E402
import move_z_close_libiiwa  # noqa: E402
import netcfg  # noqa: E402
import read_iiwa  # noqa: E402

TARGET = {
    "frame_id": "precision-test",
    "grasp": {"status": "ok", "xyz_mm": [300.0, 100.0, 650.0]},
    "plan": {
        "steps": [
            {"name": "pre_grasp", "motion": "lin", "target_mm": [300.0, 100.0, 750.0],
             "abc_rad": [0.0, 3.141592653589793, 0.0], "speed_mm_s": 5.0},
        ],
        "warnings": [],
    },
}


class RecordingRobot:
    """只记录构造参数与 shutdown，不做任何通信。"""

    def __init__(self, record, **kwargs):
        self._communication = mock.Mock()
        record.update(kwargs)

    def shutdown(self):
        pass


class PrecisionSourceTests(unittest.TestCase):
    def test_constant_records_the_cabinet_reading(self):
        # 12-08 柜侧过程数据页 = false。现场改成 true 时这里会红，提醒同步改注释与日报，
        # 而不是让某个脚本悄悄按旧口径连上去。
        self.assertIs(netcfg.DOUBLE_PRECISION, False)

    def test_every_entry_binds_the_same_constant(self):
        # 不是"值相等"就够：assertIs 挡的是"脚本里又写了一份 False"。
        self.assertIs(grasp_run.DOUBLE_PRECISION, netcfg.DOUBLE_PRECISION)
        self.assertIs(move_z_close_libiiwa.DOUBLE_PRECISION, netcfg.DOUBLE_PRECISION)
        self.assertIs(read_iiwa.DOUBLE_PRECISION, netcfg.DOUBLE_PRECISION)


class GraspRunPrecisionTests(unittest.TestCase):
    def setUp(self):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(TARGET, handle)
        handle.close()
        self.target = handle.name
        self.addCleanup(lambda: Path(self.target).unlink(missing_ok=True))

    def run_main(self, argv=()):
        """真跑 main()，只把 LibIiwa 与 execute_plan 换成假的。"""
        record = {}
        saved_argv = sys.argv
        original_robot, original_exec = grasp_run.LibIiwa, grasp_run.execute_plan
        grasp_run.LibIiwa = lambda **kwargs: RecordingRobot(record, **kwargs)
        grasp_run.execute_plan = lambda *args, **kwargs: (False, "")
        buffer = io.StringIO()
        sys.argv = ["grasp_run.py", "--target", self.target, *argv]
        try:
            with contextlib.redirect_stdout(buffer):
                grasp_run.main()
        finally:
            sys.argv = saved_argv
            grasp_run.LibIiwa = original_robot
            grasp_run.execute_plan = original_exec
        return record, buffer.getvalue()

    def test_default_is_single_precision(self):
        # 改前：LibIiwa 只拿到 ip/port，double_precision 用上游默认值，跟 netcfg 无关。
        record, _ = self.run_main()
        self.assertIs(record["double_precision"], False)

    def test_double_flag_reaches_the_constructor(self):
        record, _ = self.run_main(("--double",))
        self.assertIs(record["double_precision"], True)

    def test_default_follows_the_constant(self):
        # 现场把 netcfg 改成 true 之后，不带参数就必须是双精度——否则"改一处"是假的。
        with mock.patch.object(grasp_run, "DOUBLE_PRECISION", True):
            record, _ = self.run_main()
        self.assertIs(record["double_precision"], True)

    def test_operator_sees_the_precision_it_connected_with(self):
        # 口径错了，状态侧是静默的。连接那行必须把当前口径印出来，人才有机会对一眼。
        _, output = self.run_main()
        self.assertIn("单精度", output)
        _, output = self.run_main(("--double",))
        self.assertIn("双精度", output)


class MoveZPrecisionTests(unittest.TestCase):
    def run_main(self, argv=()):
        record = {}
        saved_argv = sys.argv
        original_robot, original_run = move_z_close_libiiwa.LibIiwa, move_z_close_libiiwa.run
        move_z_close_libiiwa.LibIiwa = lambda **kwargs: RecordingRobot(record, **kwargs)
        move_z_close_libiiwa.run = lambda *args, **kwargs: None
        sys.argv = ["move_z_close_libiiwa.py", *argv]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                move_z_close_libiiwa.main()
        finally:
            sys.argv = saved_argv
            move_z_close_libiiwa.LibIiwa = original_robot
            move_z_close_libiiwa.run = original_run
        return record

    def test_d1_script_uses_the_constant(self):
        # D1 的 -Z 50 mm 就是这个脚本跑的：它若按单精度连、柜子已改双精度，
        # 第一条直线运动的起点就是假位姿。改前它只传 ip/port。
        record = self.run_main()
        self.assertIs(record["double_precision"], netcfg.DOUBLE_PRECISION)

    def test_default_follows_the_constant(self):
        with mock.patch.object(move_z_close_libiiwa, "DOUBLE_PRECISION", True):
            record = self.run_main()
        self.assertIs(record["double_precision"], True)


if __name__ == "__main__":
    unittest.main()
