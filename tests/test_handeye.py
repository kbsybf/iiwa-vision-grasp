import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from grasp.handeye import (_inverse, _pose, demo, evaluate, leave_one_out,
                           rigidity)


def _tcp(rotation, translation):
    return _pose(rotation, translation).tolist()


def _with_validation(count=15, validation=3, board=True):
    data, _ = demo(count=count)
    items = [dict(item) for item in data["poses"]]
    for item in items[-validation:]:
        item["split"] = "validation"
    data = dict(data, poses=items)
    if board:
        data["board"] = {"cols": 10, "rows": 7, "square_mm": 20.0}
    return data


class HandEyeSolverTests(unittest.TestCase):
    def test_recovers_known_answer_on_clean_data(self):
        data, truth = demo()
        report = evaluate(data)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["poses_dropped"], [])
        error = _inverse(np.asarray(report["T_world_camera"])) @ truth
        self.assertLess(float(np.linalg.norm(error[:3, 3])), 1e-6)
        self.assertLess(float(Rotation.from_matrix(error[:3, :3]).magnitude()), 1e-6)
        self.assertEqual(len(report["residual"]["table"]), report["poses_total"])

    def test_drops_the_injected_gross_error_only(self):
        data, truth = demo(1.5, 0.3, (5, 60.0))
        report = evaluate(data)
        self.assertEqual([row["id"] for row in report["poses_dropped"]], ["p06"])
        self.assertEqual(report["status"], "ok")
        self.assertLess(report["residual"]["max_mm"], report["residual"]["fit_limit_mm"])
        self.assertEqual(len(report["poses_used"]), report["poses_total"] - 1)
        error = _inverse(np.asarray(report["T_world_camera"])) @ truth
        self.assertLess(float(np.linalg.norm(error[:3, 3])), 20.0)

    def test_keeps_consistent_noise_without_whittling(self):
        data, _ = demo(1.5, 0.3)
        report = evaluate(data)
        self.assertEqual(report["poses_dropped"], [])
        self.assertEqual(len(report["poses_used"]), report["poses_total"])

    def test_pure_translation_is_rejected_as_degenerate(self):
        data, _ = demo()
        poses = [dict(item, T_world_tcp=_tcp(np.eye(3), np.asarray(item["T_world_tcp"])[:3, 3]))
                 for item in data["poses"][:8]]
        report = evaluate({"poses": poses})
        self.assertEqual(report["status"], "degenerate")
        self.assertNotIn("T_world_camera", report)
        self.assertTrue(report["spread"]["degenerate"])

    def test_single_axis_is_rejected_as_degenerate(self):
        data, _ = demo()
        poses = [{"id": f"s{index}",
                  "T_world_tcp": _tcp(Rotation.from_rotvec(
                      [0.0, 0.0, math.radians(10 + 3 * index)]).as_matrix(),
                      [400 + 5 * index, 60, 330]),
                  "T_camera_target": data["poses"][0]["T_camera_target"]}
                 for index in range(8)]
        report = evaluate({"poses": poses})
        self.assertEqual(report["status"], "degenerate")
        self.assertIn("旋转轴", " ".join(report["spread"]["warnings"]))

    def test_input_validation(self):
        data, _ = demo()
        with self.assertRaises(ValueError):
            evaluate({"poses": data["poses"][:5]})
        duplicate = data["poses"][:8] + [dict(data["poses"][0])]
        with self.assertRaises(ValueError):
            evaluate({"poses": duplicate})
        broken = [dict(item) for item in data["poses"]]
        broken[0].pop("T_camera_target")
        with self.assertRaises(ValueError):
            evaluate({"poses": broken})
        mirrored = [dict(item) for item in data["poses"]]
        mirrored[0]["T_world_tcp"] = np.diag([1.0, 1.0, -1.0, 1.0]).tolist()
        with self.assertRaises(ValueError):
            evaluate({"poses": mirrored})
        with self.assertRaises(ValueError):
            evaluate(data, sigma=0)


class HandEyeFreezeGateTests(unittest.TestCase):
    """冻结闸门：闭合、旋转刚性、留一、留出 validation 四项全过才允许写外参。"""

    def test_clean_train_and_validation_is_freezable(self):
        report = evaluate(_with_validation())
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["poses_train"], 12)
        self.assertEqual(report["poses_validation"], 3)
        gate = report["acceptance"]
        self.assertTrue(gate["freezable"])
        self.assertEqual(gate["failed"], [])
        self.assertTrue(gate["rigidity"]["ok"])
        self.assertLess(gate["rigidity"]["max_deg"], 0.01)
        self.assertTrue(gate["leave_one_out"]["ok"])
        self.assertLess(gate["leave_one_out"]["max_mm"], 0.01)
        self.assertTrue(gate["validation"]["ok"])
        self.assertGreaterEqual(gate["validation"]["poses"], 3)
        self.assertIsNotNone(gate["validation"]["max_corner_mm"])
        self.assertLess(gate["validation"]["max_corner_mm"], 0.01)
        self.assertEqual(gate["notes"], [])

    def test_missing_validation_blocks_freeze(self):
        data, _ = demo(count=15)
        report = evaluate(dict(data, board={"cols": 10, "rows": 7, "square_mm": 20.0}))
        gate = report["acceptance"]
        self.assertEqual(report["status"], "ok")
        self.assertFalse(gate["freezable"])
        self.assertIn("validation", gate["failed"])
        self.assertFalse(gate["validation"]["ok"])

    def test_corrupted_validation_pose_blocks_freeze(self):
        data = _with_validation()
        bad = data["poses"][-1]
        matrix = np.asarray(bad["T_camera_target"], dtype=float)
        matrix[:3, 3] += [30.0, 0.0, 0.0]
        bad["T_camera_target"] = matrix.tolist()
        gate = evaluate(data)["acceptance"]
        self.assertFalse(gate["freezable"])
        self.assertIn("validation", gate["failed"])
        self.assertFalse(gate["validation"]["ok"])
        self.assertGreater(gate["validation"]["max_corner_mm"], 20.0)

    def test_board_micromotion_is_caught_by_rigidity(self):
        data = _with_validation()
        moved = data["poses"][0]
        matrix = np.asarray(moved["T_camera_target"], dtype=float)
        rotation = Rotation.from_euler("Z", 1.0, degrees=True).as_matrix()
        matrix[:3, :3] = matrix[:3, :3] @ rotation
        moved["T_camera_target"] = matrix.tolist()
        report = evaluate(data)
        gate = report["acceptance"]
        self.assertFalse(gate["rigidity"]["ok"])
        self.assertGreater(gate["rigidity"]["max_deg"], 0.3)
        self.assertLess(gate["rigidity"]["max_deg"], 1.05)
        self.assertIn("刚性", gate["failed"])
        self.assertFalse(gate["freezable"])

    def test_leave_one_out_reports_drift_per_pose(self):
        data, _ = demo(count=12)
        from grasp.handeye import load_poses
        result = leave_one_out(load_poses(data))
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["table"]), 12)
        self.assertLess(result["max_mm"], 0.01)
        self.assertIn("worst_id", result)

    def test_excluded_and_bad_split_handling(self):
        data = _with_validation()
        data["poses"][0]["split"] = "excluded"
        report = evaluate(data)
        self.assertEqual(report["poses_train"], 11)
        self.assertEqual(report["poses_validation"], 3)
        self.assertEqual(report["poses_total"], 15)
        bad = _with_validation()
        bad["poses"][0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "split"):
            evaluate(bad)
        short = _with_validation(count=8, validation=3)
        with self.assertRaisesRegex(ValueError, "训练位姿至少"):
            evaluate(short)


if __name__ == "__main__":
    unittest.main()
