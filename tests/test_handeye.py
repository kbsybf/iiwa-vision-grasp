import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from grasp.handeye import _inverse, _pose, demo, evaluate


def _tcp(rotation, translation):
    return _pose(rotation, translation).tolist()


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


if __name__ == "__main__":
    unittest.main()
