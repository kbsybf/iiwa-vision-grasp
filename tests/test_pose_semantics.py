"""位姿语义归因的判据测试。

这些用例都来自同一条现场问题：示教器的法兰读数与 `read_iiwa` 打印的 XYZ/ABC 不一致。
不一致的成因分两大类——语义（差一个恒定刚体变换）与抄写（单位、角度顺序）。
两类处理方式完全不同，所以测试的重点不是"能不能算出一个残差"，而是
**在给定数据下，工具会不会给出正确的那一类结论，以及数据不够时肯不肯说不够**。

最关键的一条在 SingleSampleTests：只有一个位姿时，左乘与右乘数学上不可分，
工具必须拒绝归因。这条如果被改坏，后面所有手眼数据都会带着一个未定性的偏移。
"""
import io
import math
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "Code" / "robot" / "libiiwa"
sys.path.insert(0, str(ROBOT_DIR))

import pose_semantics as ps  # noqa: E402

DEG = ps.DEG
# 现场实测过的姿态，用它作合成数据的基准，避免凭空编一个位姿
BASE = [53.0, 5.0, -164.0]
XYZ = [-140.0, 586.0, 553.0]


def pose(xyz=None, abc_deg=None):
    return ps.pose_matrix(xyz or XYZ, [(v if abc_deg is None else abc_deg[i]) * DEG
                                       for i, v in enumerate(BASE)])


def sample_of(pendant_matrix, base_matrix, label="pos1"):
    return ps.Sample(label,
                     pendant_matrix[:3, 3], ps.euler_deg(pendant_matrix[:3, :3]),
                     base_matrix[:3, 3], ps.euler_deg(base_matrix[:3, :3]))


def two_poses():
    """两个姿态明显不同（相对旋转约 40°）的法兰位姿。"""
    first = pose()
    second = ps.pose_matrix([-60.0, 520.0, 470.0], [40.0 * DEG, 18.0 * DEG, -120.0 * DEG])
    return first, second


class IdenticalTests(unittest.TestCase):
    def test_same_reading_passes(self):
        code, lines = ps.analyse([sample_of(pose(), pose())])
        self.assertEqual(code, "identical")
        self.assertTrue(any("一致" in line for line in lines))


class ToolOffsetTests(unittest.TestCase):
    """右乘恒定平移 = 法兰与 TCP 的差别。"""

    def test_tool_offset_is_attributed_to_tool_side(self):
        first, second = two_poses()
        tool = ps.pose_matrix([0.0, 0.0, 120.0], [0.0, 0.0, 0.0])
        samples = [sample_of(first @ tool, first), sample_of(second @ tool, second)]
        code, lines = ps.analyse(samples)
        self.assertEqual(code, "tool")
        text = "\n".join(lines)
        self.assertIn("TCP", text)
        self.assertIn("120.00", text)

    def test_tool_offset_alone_is_not_trusted_from_one_sample(self):
        first, _ = two_poses()
        tool = ps.pose_matrix([0.0, 0.0, 120.0], [0.0, 0.0, 0.0])
        code, _ = ps.analyse([sample_of(first @ tool, first)])
        self.assertEqual(code, "insufficient")


class WorldOffsetTests(unittest.TestCase):
    """左乘恒定变换 = World 原点偏移 / 底座偏置。"""

    def test_world_offset_is_attributed_to_world_side(self):
        first, second = two_poses()
        world = ps.pose_matrix([-30.0, 12.0, 45.0], [1.0 * DEG, -2.0 * DEG, 3.0 * DEG])
        samples = [sample_of(world @ first, first), sample_of(world @ second, second)]
        code, lines = ps.analyse(samples)
        self.assertEqual(code, "world")
        self.assertIn("World", "\n".join(lines))

    def test_two_models_are_actually_separable(self):
        # 同一条数据，换一种"真值"就换个结论——证明不是哪种都往 tool 上靠
        first, second = two_poses()
        tool = ps.pose_matrix([0.0, 0.0, 120.0], [0.0, 0.0, 0.0])
        tool_code, _ = ps.analyse([sample_of(first @ tool, first), sample_of(second @ tool, second)])
        world = ps.pose_matrix([-30.0, 12.0, 45.0], [1.0 * DEG, -2.0 * DEG, 3.0 * DEG])
        world_code, _ = ps.analyse([sample_of(world @ first, first), sample_of(world @ second, second)])
        self.assertNotEqual(tool_code, world_code)


class SingleSampleTests(unittest.TestCase):
    """单点不可分，工具必须说不分。"""

    def test_single_sample_refuses_attribution(self):
        first, _ = two_poses()
        world = ps.pose_matrix([-30.0, 12.0, 45.0], [1.0 * DEG, -2.0 * DEG, 3.0 * DEG])
        code, lines = ps.analyse([sample_of(world @ first, first)])
        self.assertEqual(code, "insufficient")
        text = "\n".join(lines)
        self.assertIn("不可分", text)
        # 不许给一个像结论的东西
        self.assertNotIn("结论：`read_iiwa` 报的是 TCP", text)
        self.assertNotIn("只有「左乘」是恒定的", text)

    def test_single_sample_asks_for_a_second_pose(self):
        first, _ = two_poses()
        code, lines = ps.analyse([sample_of(first, first), sample_of(first, first)])
        self.assertEqual(code, "identical")
        world = ps.pose_matrix([-30.0, 12.0, 45.0], [1.0 * DEG, -2.0 * DEG, 3.0 * DEG])
        _, lines = ps.analyse([sample_of(world @ first, first)])
        self.assertTrue(any("再取一个姿态" in line or "至少再取" in line for line in lines))


class ConventionTests(unittest.TestCase):
    def test_swapped_abc_is_attributed_to_convention(self):
        angles = ps.euler_deg(pose()[:3, :3])
        swapped = [angles[2], angles[1], angles[0]]
        sample = ps.Sample("pos1", XYZ, swapped, XYZ, angles)
        code, lines = ps.analyse([sample])
        self.assertEqual(code, "convention")
        self.assertIn("A↔C", "\n".join(lines))

    def test_convention_residual_is_reported(self):
        angles = ps.euler_deg(pose()[:3, :3])
        sample = ps.Sample("pos1", XYZ, [angles[2], angles[1], angles[0]], XYZ, angles)
        _, lines = ps.analyse([sample])
        self.assertTrue(any("残差" in line and "°" in line for line in lines))


class UnitTests(unittest.TestCase):
    def test_radians_copied_as_degrees_is_named(self):
        radians_as_degrees = [v * DEG for v in BASE]
        sample = ps.Sample("pos1", XYZ, radians_as_degrees, XYZ, BASE)
        code, lines = ps.analyse([sample])
        self.assertEqual(code, "unit")
        self.assertIn("单位", "\n".join(lines))

    def test_similar_scale_is_not_called_a_unit_error(self):
        # 姿态真的差 10°，不是 57 倍的关系，不能误判成单位问题
        sample = ps.Sample("pos1", XYZ, [BASE[0] + 10.0, BASE[1], BASE[2]], XYZ, BASE)
        code, _ = ps.analyse([sample])
        self.assertNotEqual(code, "unit")


class DataProblemTests(unittest.TestCase):
    def test_two_inconsistent_samples_are_rejected(self):
        first, second = two_poses()
        noisy_a = ps.pose_matrix([XYZ[0] + 40.0, XYZ[1] + 14.0, XYZ[2] + 7.0], BASE)
        noisy_b = ps.pose_matrix([-55.0, 515.0, 475.0], [35.0 * DEG, 20.0 * DEG, -125.0 * DEG])
        samples = [sample_of(noisy_a, first), sample_of(noisy_b, second)]
        code, lines = ps.analyse(samples)
        self.assertEqual(code, "data")
        self.assertIn("同一台机器同一时刻", "\n".join(lines))


class ConditioningTests(unittest.TestCase):
    def test_rotation_about_tool_z_cannot_separate_models(self):
        first, _ = two_poses()
        second = np.eye(4)
        second[:3, :3] = first[:3, :3] @ ps._rot_z(8.0 * DEG)
        second[:3, 3] = first[:3, 3]
        tool = ps.pose_matrix([0.0, 0.0, 120.0], [0.0, 0.0, 0.0])
        samples = [sample_of(first @ tool, first), sample_of(second @ tool, second)]
        code, lines = ps.analyse(samples)
        self.assertEqual(code, "ambiguous")
        self.assertTrue(any("相对旋转" in line for line in lines))


class InputTests(unittest.TestCase):
    def test_parse_pair_reads_five_segments(self):
        sample = ps.parse_pair("pos1|-140,586,553|53,5,-164|-140,586,553|53,5,-164")
        self.assertEqual(sample.label, "pos1")
        self.assertEqual(sample.pendant_xyz, [-140.0, 586.0, 553.0])
        self.assertAlmostEqual(sample.residual_mm(), 0.0, places=6)

    def test_parse_pair_rejects_short_input(self):
        with self.assertRaises(ValueError):
            ps.parse_pair("pos1|-140,586,553|53,5,-164")

    def test_parse_pair_rejects_non_numbers(self):
        with self.assertRaises(ValueError):
            ps.parse_pair("pos1|-140,abc,553|53,5,-164|-140,586,553|53,5,-164")

    def test_empty_input_is_an_error(self):
        with self.assertRaises(ValueError):
            ps.analyse([])


class CliTests(unittest.TestCase):
    def run_main(self, argv):
        buffer = io.StringIO()
        previous = sys.argv
        sys.argv = ["pose_semantics.py"] + argv
        try:
            with redirect_stdout(buffer):
                code = ps.main()
        finally:
            sys.argv = previous
        return code, buffer.getvalue()

    def test_demo_covers_three_outcomes(self):
        code, text = self.run_main(["--demo"])
        self.assertEqual(code, 0)
        for expected in ("tool", "world", "insufficient"):
            self.assertIn(f"判定 code = {expected}", text)

    def test_demo_has_no_negative_zero(self):
        # "-0.00" 在现场会被读成"方向反了"，实际只是浮点残差
        _, text = self.run_main(["--demo"])
        self.assertNotIn("-0.00", text)

    def test_single_pair_returns_nonzero(self):
        # 单样本不是"通过"，退出码非 0 让脚本化调用不会误判成成功
        code, text = self.run_main(["--pair", "p1|-140,586,553|53,5,-164|-100,586,553|53,5,-164"])
        self.assertEqual(code, 3)
        self.assertIn("insufficient", text)

    def test_no_arguments_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.run_main([])


if __name__ == "__main__":
    unittest.main()
