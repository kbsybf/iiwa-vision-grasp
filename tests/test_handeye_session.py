"""手眼采集会话（grasp.handeye_session）的测试。

覆盖：demo 真值经 tcp xyz/abc 往返后仍能被 grasp.handeye 精确解出；样本不足与
单轴退化给出进度告警而不是假 ready；重复 id / 非法样本拒绝；append_sample 与 CLI
的端到端行为。
"""
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from grasp import handeye, handeye_session as sess
from grasp.pose import euler_zyx, pose_from_xyz_abc


def demo_session(count=20):
    data, truth = handeye.demo(count=count)
    samples = []
    for pose in data["poses"]:
        matrix = np.asarray(pose["T_world_tcp"], dtype=float)
        abc = [math.degrees(v) for v in euler_zyx(matrix[:3, :3])]
        samples.append({"id": pose["id"], "tcp_xyz_mm": matrix[:3, 3].tolist(),
                        "tcp_abc_deg": abc, "T_camera_target": pose["T_camera_target"],
                        "reprojection_px": 0.2})
    return {"source": "synthetic", "samples": samples}, truth


class SessionCheckTests(unittest.TestCase):
    def test_ready_when_enough_diverse_poses(self):
        session, _ = demo_session()
        report = sess.check_session(session)
        self.assertEqual(report["samples"], 20)
        self.assertTrue(report["sufficient_poses"])
        self.assertFalse(report["spread"]["degenerate"])
        self.assertTrue(report["ready"])
        self.assertEqual(report["reprojection_warnings"], [])

    def test_insufficient_poses_report_the_gap(self):
        session, _ = demo_session()
        session["samples"] = session["samples"][:3]
        report = sess.check_session(session)
        self.assertFalse(report["ready"])
        self.assertFalse(report["sufficient_poses"])
        self.assertTrue(any("还差 3 个" in line for line in report["advice"]))
        with self.assertRaisesRegex(ValueError, "至少需要 6"):
            sess.to_handeye(session)

    def test_single_rotation_axis_is_not_ready(self):
        samples = []
        for index in range(8):
            samples.append({"id": f"s{index}", "tcp_xyz_mm": [400 + 5 * index, 60, 330],
                            "tcp_abc_deg": [0, 0, 0],
                            "T_camera_target": [[1, 0, 0, 10 * index], [0, 1, 0, 0],
                                                [0, 0, 1, 700], [0, 0, 0, 1]]})
        report = sess.check_session({"samples": samples})
        self.assertFalse(report["ready"])
        self.assertTrue(report["spread"]["degenerate"])
        self.assertTrue(report["spread"]["warnings"])

    def test_duplicate_id_and_malformed_samples_are_rejected(self):
        session, _ = demo_session(6)
        duplicated = {"samples": session["samples"] + [dict(session["samples"][0])]}
        with self.assertRaisesRegex(ValueError, "重复"):
            sess.check_session(duplicated)
        with self.assertRaisesRegex(ValueError, "重复"):
            sess.to_handeye(duplicated)

        broken = json.loads(json.dumps(session))
        del broken["samples"][0]["tcp_xyz_mm"]
        with self.assertRaises(ValueError):
            sess.check_session(broken)
        broken = json.loads(json.dumps(session))
        broken["samples"][0]["tcp_abc_deg"][0] = float("nan")
        with self.assertRaises(ValueError):
            sess.check_session(broken)
        broken = json.loads(json.dumps(session))
        broken["samples"][0]["T_camera_target"] = np.diag([1.0, 1.0, -1.0, 1.0]).tolist()
        with self.assertRaises(ValueError):
            sess.check_session(broken)
        broken = json.loads(json.dumps(session))
        broken["samples"][0]["reprojection_px"] = -1.0
        with self.assertRaises(ValueError):
            sess.check_session(broken)

    def test_reprojection_warning_is_reported(self):
        session, _ = demo_session(8)
        session["samples"][2]["reprojection_px"] = 1.5
        report = sess.check_session(session)
        self.assertTrue(report["reprojection_warnings"])
        self.assertIn("p03", report["reprojection_warnings"][0])

    def test_unknown_split_is_rejected_not_silently_trained(self):
        for bad in ("val", "Validation", "train ", 1, True):
            session, _ = demo_session(10)
            session["samples"][0]["split"] = bad
            with self.subTest(split=bad):
                with self.assertRaisesRegex(ValueError, "split 非法"):
                    sess.check_session(session)
                with self.assertRaisesRegex(ValueError, "split 非法"):
                    sess.to_handeye(session)

    def test_cli_refuses_bad_split_before_writing_handeye(self):
        session, _ = demo_session(10)
        session["samples"][-1]["split"] = "val"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "handeye.json"
            handeye_path = Path(tmp) / "handeye_input.json"
            path.write_text(json.dumps(session), encoding="utf-8")
            with self.assertRaises(SystemExit) as caught:
                sess.main(["--session", str(path), "--write-handeye", str(handeye_path)])
            self.assertEqual(caught.exception.code, 2)
            self.assertFalse(handeye_path.exists())


class SolveRoundTripTests(unittest.TestCase):
    def test_xyz_abc_roundtrip_still_solves_demo_truth(self):
        session, truth = demo_session()
        data = sess.to_handeye(session)
        self.assertEqual(data["source"], "synthetic")
        report = handeye.evaluate(data)
        self.assertEqual(report["status"], "ok")
        error = handeye._inverse(np.asarray(report["T_world_camera"])) @ truth
        self.assertLess(float(np.linalg.norm(error[:3, 3])), 1e-6)
        self.assertLess(float(np.linalg.norm(error[:3, :3] - np.eye(3))), 1e-8)

    def test_to_handeye_keeps_board_split_and_skips_excluded(self):
        session, _ = demo_session(16)
        session["source"] = "synthetic"
        session["board"] = {"cols": 10, "rows": 7, "square_mm": 20.0}
        for sample in session["samples"][-3:]:
            sample["split"] = "validation"
        session["samples"][0]["split"] = "excluded"
        data = sess.to_handeye(session)
        self.assertEqual(data["board"], session["board"])
        self.assertEqual(len(data["poses"]), 15)
        self.assertEqual(sum(p.get("split") == "validation" for p in data["poses"]), 3)
        report = handeye.evaluate(data)
        self.assertEqual(report["poses_train"], 12)
        self.assertEqual(report["poses_validation"], 3)
        self.assertTrue(report["acceptance"]["freezable"])

    def test_explicit_train_and_absent_split_stay_train(self):
        session, _ = demo_session(8)
        session["samples"][0]["split"] = "train"
        data = sess.to_handeye(session)
        self.assertEqual(data["poses"][0]["split"], "train")
        self.assertNotIn("split", data["poses"][1])


class AppendAndCliTests(unittest.TestCase):
    def test_parse_tcp_accepts_comma_or_space(self):
        self.assertEqual(sess.parse_tcp("10,20,30,40,50,60"),
                         {"tcp_xyz_mm": [10.0, 20.0, 30.0], "tcp_abc_deg": [40.0, 50.0, 60.0]})
        self.assertEqual(sess.parse_tcp("10 20 30 40 50 60")["tcp_abc_deg"], [40.0, 50.0, 60.0])
        for bad in ("1,2,3", "1,2,3,4,5,6,7", "1,2,3,4,5,nan", "a,b,c,d,e,f"):
            with self.assertRaises(ValueError):
                sess.parse_tcp(bad)

    def test_append_sample_creates_validates_and_persists(self):
        target = {"T_camera_target": pose_from_xyz_abc([0, 0, 700], [0, 0, 0]).tolist(),
                  "reprojection_rms_px": 0.31,
                  "board": {"cols": 9, "rows": 6, "square_mm": 20.0}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions" / "handeye.json"
            sess.append_sample(path, "p01", "10,20,30,40,50,60", target)
            session = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(session["source"], "physical")
            self.assertEqual(session["board"], {"cols": 9, "rows": 6, "square_mm": 20.0})
            self.assertEqual(len(session["samples"]), 1)
            self.assertEqual(session["samples"][0]["reprojection_px"], 0.31)
            sess.append_sample(path, "p02", "11,21,31,41,51,61", target)
            self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))["samples"]), 2)
            before = path.read_text(encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "重复"):
                sess.append_sample(path, "p01", "10,20,30,40,50,60", target)
            self.assertEqual(path.read_text(encoding="utf-8"), before)
            with self.assertRaises(ValueError):
                sess.append_sample(path, "p03", "10,20,30,40,50,60", {"nope": 1})

    def test_cli_check_write_and_solve(self):
        session, truth = demo_session(10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "handeye.json"
            path.write_text(json.dumps(session), encoding="utf-8")
            handeye_path = Path(tmp) / "handeye_input.json"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                sess.main(["--session", str(path), "--write-handeye", str(handeye_path)])
            check = json.loads(buffer.getvalue())
            self.assertTrue(check["ready"])
            data = json.loads(handeye_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data["poses"]), 10)
            self.assertIn("T_world_tcp", data["poses"][0])

            buffer = io.StringIO()
            with redirect_stdout(buffer):
                sess.main(["--session", str(path), "--solve"])
            report = json.loads(buffer.getvalue())
            self.assertEqual(report["status"], "ok")
            error = handeye._inverse(np.asarray(report["T_world_camera"])) @ truth
            self.assertLess(float(np.linalg.norm(error[:3, 3])), 1e-6)

    def test_cli_add_from_target_file(self):
        session, _ = demo_session(2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "handeye.json"
            target_file = Path(tmp) / "target.json"
            first = session["samples"][0]
            target_file.write_text(json.dumps({"T_camera_target": first["T_camera_target"],
                                               "reprojection_rms_px": 0.25}), encoding="utf-8")
            tcp = ",".join(f"{v:.6f}" for v in first["tcp_xyz_mm"] + first["tcp_abc_deg"])
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                sess.main(["--session", str(path), "--add", "p01", "--tcp", tcp,
                           "--target-file", str(target_file)])
            check = json.loads(buffer.getvalue())
            self.assertEqual(check["samples"], 1)
            self.assertEqual(check["required_min"], 6)
            saved = json.loads(path.read_text(encoding="utf-8"))
            expected = pose_from_xyz_abc(first["tcp_xyz_mm"],
                                         [math.radians(v) for v in first["tcp_abc_deg"]])
            np.testing.assert_allclose(saved["samples"][0]["T_camera_target"],
                                       first["T_camera_target"], atol=1e-9)
            self.assertTrue(np.allclose(expected[:3, 3], first["tcp_xyz_mm"]))


if __name__ == "__main__":
    unittest.main()
