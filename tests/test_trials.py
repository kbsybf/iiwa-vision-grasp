import tempfile
import unittest
from pathlib import Path

from trials import append_attempt, next_trial_number, pose_error_mm, read_attempts, summarize


def row(group="固定", result="成功", failure="无", error=3.0, **extra):
    base = {"trial": "1", "time": "2026-12-10T10:00:00", "group": group, "pose": "坐",
            "target_x_mm": 300, "target_y_mm": 100, "target_z_mm": 650,
            "opening_percent": 0, "duration_s": 22, "result": result,
            "failure": failure, "error_mm": error}
    base.update(extra)
    return base


class AttemptLogTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "trials.csv"
        self.addCleanup(self.dir.cleanup)

    def test_round_trip(self):
        append_attempt(self.path, row())
        append_attempt(self.path, row(group="随机", result="失败", failure="夹持", error=""))
        rows = read_attempts(self.path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["result"], "成功")
        self.assertEqual(float(rows[0]["error_mm"]), 3.0)

    def test_six_failure_classes(self):
        for failure in ("感知", "标定定位", "运动", "夹持", "掉落放置", "通信"):
            append_attempt(self.path, row(group="随机", result="失败", failure=failure, error=""))
        summary = summarize(read_attempts(self.path))
        self.assertEqual(len(summary["随机"]["failures"]), 6)
        self.assertEqual(summary["随机"]["rate"], 0.0)

    def test_groups_are_summarized_separately(self):
        for _ in range(10):
            append_attempt(self.path, row())
        for _ in range(30):
            append_attempt(self.path, row(group="随机", error=8.0))
        summary = summarize(read_attempts(self.path))
        self.assertTrue(summary["固定"]["pass"])
        self.assertEqual(summary["随机"]["trials"], 30)
        self.assertEqual(summary["随机"]["error_mean_mm"], 8.0)
        self.assertGreater(summary["随机"]["error_mean_mm"], summary["固定"]["error_mean_mm"])

    def test_insufficient_trials_do_not_pass(self):
        for _ in range(5):
            append_attempt(self.path, row(group="随机"))
        summary = summarize(read_attempts(self.path))
        self.assertFalse(summary["随机"]["pass"])
        self.assertFalse(summary["随机"]["enough_trials"])

    def test_rejects_contradictory_rows(self):
        with self.assertRaises(ValueError):
            append_attempt(self.path, row(result="失败", failure="无"))
        with self.assertRaises(ValueError):
            append_attempt(self.path, row(result="成功", failure="运动"))
        with self.assertRaises(ValueError):
            append_attempt(self.path, row(group="其他"))
        with self.assertRaises(ValueError):
            append_attempt(self.path, row(error="abc"))

    def test_trial_number_fills_itself(self):
        for _ in range(3):
            blank = {key: value for key, value in row().items() if key != "trial"}
            append_attempt(self.path, blank)
        self.assertEqual([record["trial"] for record in read_attempts(self.path)], ["1", "2", "3"])
        self.assertEqual(next_trial_number(self.path), 4)

    def test_explicit_trial_number_is_kept(self):
        append_attempt(self.path, row(trial="7"))
        append_attempt(self.path, {key: value for key, value in row().items() if key != "trial"})
        self.assertEqual([record["trial"] for record in read_attempts(self.path)], ["7", "8"])

    def test_pose_error_needs_both_sides(self):
        self.assertEqual(pose_error_mm([0, 0, 0], [3, 4, 0]), 5.0)
        self.assertEqual(pose_error_mm([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertIsNone(pose_error_mm(None, [1, 2, 3]))
        self.assertIsNone(pose_error_mm([1, 2, 3], []))
        self.assertIsNone(pose_error_mm([1, 2], [1, 2, 3]))

    def test_success_duration_is_not_diluted_by_fast_failures(self):
        # 复现 12-23 随机组：4 次快速失败（0–0.8 s）把全试次均值拉低到 13.5 s，
        # 但唯一一次成功试次真实耗时 66.0 s；success_duration_* 只统计成功试次。
        for d in (0.8, 0.6, 0.0, 0.0):
            append_attempt(self.path, row(group="随机", result="失败", failure="通信",
                                          error="", duration_s=d))
        append_attempt(self.path, row(group="随机", result="成功", failure="无",
                                      error=0.03, duration_s=66.0))
        summary = summarize(read_attempts(self.path))["随机"]
        self.assertEqual(summary["duration_mean_s"], 13.5)
        self.assertEqual(summary["success_duration_mean_s"], 66.0)
        self.assertEqual(summary["success_duration_max_s"], 66.0)

    def test_success_duration_is_none_when_no_successes(self):
        append_attempt(self.path, row(group="固定", result="失败", failure="运动",
                                      error="", duration_s=5.0))
        summary = summarize(read_attempts(self.path))["固定"]
        self.assertIsNone(summary["success_duration_mean_s"])
        self.assertIsNone(summary["success_duration_max_s"])


if __name__ == "__main__":
    unittest.main()
