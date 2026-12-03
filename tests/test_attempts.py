import tempfile
import unittest
from pathlib import Path

from app.attempts import append_attempt, read_attempts, summarize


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


if __name__ == "__main__":
    unittest.main()
