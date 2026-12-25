import unittest

import numpy as np

from grasp.pose import tool_rotation, translate
from grasp.sequence import plan

GRASP = np.eye(4)
GRASP[:3, :3] = tool_rotation(0)
GRASP[:3, 3] = [300, 100, 650]


class SequenceTests(unittest.TestCase):
    def test_partial_plan_stops_after_lift(self):
        result = plan(GRASP)
        self.assertEqual([step["name"] for step in result["steps"]],
                         ["pre_grasp", "descend", "close", "lift"])
        self.assertFalse(result["complete"])
        self.assertFalse(any(step["motion"] == "gripper" and step["name"] == "open"
                             for step in result["steps"]))

    def test_clearance_and_speed(self):
        result = plan(GRASP, params={"pre_grasp_mm": 120})
        pre, descend, close, lift = result["steps"]
        self.assertAlmostEqual(pre["target_mm"][2] - descend["target_mm"][2], 120)
        self.assertAlmostEqual(lift["target_mm"][2] - descend["target_mm"][2], 60)
        self.assertLess(descend["speed_mm_s"], pre["speed_mm_s"])
        self.assertEqual(close["gripper_percent"], 0)

    def test_full_plan_with_place(self):
        result = plan(GRASP, place_mm=[400, -200, 700])
        names = [step["name"] for step in result["steps"]]
        self.assertEqual(names[-2:], ["transfer", "open"])
        transfer = result["steps"][-2]
        np.testing.assert_allclose(transfer["target_mm"], [400, -200, 700])
        # Orientation is kept from the grasp pose; only the translation changes.
        np.testing.assert_allclose(transfer["abc_rad"], result["steps"][1]["abc_rad"])
        self.assertTrue(result["complete"])

    def test_cycle_budget_covers_every_phase(self):
        result = plan(GRASP, place_mm=[400, -200, 700],
                      params={"perception_s": 1.0}, from_pose_mm=[300, 100, 850])
        phases = result["budget"]["phases"]
        self.assertEqual([p["name"] for p in phases],
                         ["perceive", "approach", "descend", "close", "lift", "transfer", "open"])
        # 逐相位之和必须等于上报的总数，不许有相位被默默丢掉
        self.assertAlmostEqual(sum(p["s"] for p in phases), result["budget"]["known_s"], delta=0.3)
        self.assertAlmostEqual(result["budget"]["known_s"], result["estimated_s"], delta=0.05)
        self.assertEqual(result["budget"]["gaps"], [])
        self.assertFalse(result["estimated_s_is_lower_bound"])

    def test_missing_phases_block_the_verdict(self):
        fast = {"descend_mm_s": 20.0, "transfer_mm_s": 50.0}
        result = plan(GRASP, place_mm=[400, -200, 700], params=fast)
        self.assertLess(result["estimated_s"], 30)
        # 缺采图与空行程，已知部分再小也不能判"合窗"
        self.assertIsNone(result["within_cycle_target"])
        self.assertEqual(result["cycle_decision"], "unknown")
        self.assertTrue(result["estimated_s_is_lower_bound"])
        self.assertEqual(result["budget"]["gaps"], ["perceive", "approach"])
        text = " ".join(result["warnings"])
        self.assertIn("perception_s", text)
        self.assertIn("from_pose_mm", text)

    def test_over_target_is_definite_even_with_gaps(self):
        result = plan(GRASP, place_mm=[400, -200, 700])
        self.assertGreater(result["estimated_s"], 30)
        # 缺口只会让真实耗时更长，所以"已超"是确定结论，不是 unknown
        self.assertFalse(result["within_cycle_target"])
        self.assertEqual(result["cycle_decision"], "over")
        self.assertTrue(any("已超" in w for w in result["warnings"]))

    def test_approach_time_follows_from_pose(self):
        # pre_grasp 在抓取点正上方 100 mm，即 z=750；两个起点只差 500 mm
        base = plan(GRASP, place_mm=[400, -200, 700], params={"perception_s": 1.0},
                    from_pose_mm=[300, 100, 750])
        far = plan(GRASP, place_mm=[400, -200, 700], params={"perception_s": 1.0},
                   from_pose_mm=[300, 100, 1250])
        approach = {p["name"]: p["s"] for p in far["budget"]["phases"]}["approach"]
        self.assertAlmostEqual(approach, 500 / 50.0, delta=0.05)
        self.assertAlmostEqual({p["name"]: p["s"] for p in base["budget"]["phases"]}["approach"],
                               0.0, delta=0.05)
        self.assertAlmostEqual(far["estimated_s"] - base["estimated_s"], 10.0, delta=0.2)
        self.assertEqual(base["budget"]["gaps"], [])

    def test_fast_plan_fits_when_nothing_is_missing(self):
        result = plan(GRASP, place_mm=[400, -200, 700],
                      params={"descend_mm_s": 20.0, "perception_s": 1.0},
                      from_pose_mm=[300, 100, 850])
        self.assertTrue(result["within_cycle_target"])
        self.assertEqual(result["cycle_decision"], "fits")

    def test_descend_speed_is_the_only_variable(self):
        slow = plan(GRASP, place_mm=[400, -200, 700], params={"perception_s": 1.0},
                    from_pose_mm=[300, 100, 850])
        fast = plan(GRASP, place_mm=[400, -200, 700],
                    params={"perception_s": 1.0, "descend_mm_s": 10.0},
                    from_pose_mm=[300, 100, 850])
        phases = {p["name"]: p["s"] for p in fast["budget"]["phases"]}
        self.assertAlmostEqual(phases["descend"], 10.0, delta=0.05)
        self.assertAlmostEqual(phases["lift"], 6.0, delta=0.05)
        # descend_mm_s 同时管下降与抬升两段：20+12=32 → 10+6=16，总数应差 16 s
        self.assertAlmostEqual(slow["estimated_s"] - fast["estimated_s"], 16.0, delta=0.3)

    def test_partial_plan_reports_partial_scope(self):
        result = plan(GRASP, params={"perception_s": 1.0}, from_pose_mm=[300, 100, 850])
        self.assertFalse(result["complete"])
        self.assertIn("partial", result["budget"]["scope"])
        self.assertEqual(result["cycle_target_s"], 30)

    def test_bad_timing_inputs_rejected(self):
        with self.assertRaises(ValueError):
            plan(GRASP, params={"perception_s": -0.5})
        with self.assertRaises(ValueError):
            plan(GRASP, from_pose_mm=[1, 2])
        with self.assertRaises(ValueError):
            plan(GRASP, from_pose_mm=[1, 2, float("nan")])

    def test_nonzero_a7_alignment_blocks_fits_verdict(self):
        # 不转腕且各相位齐全时本可判 fits；需转 A7 时必须挂缺失相位，不得误判合窗。
        base_params = {"descend_mm_s": 20.0, "perception_s": 1.0}
        baseline = plan(GRASP, place_mm=[400, -200, 700], params=base_params,
                        from_pose_mm=[300, 100, 850])
        self.assertEqual(baseline["cycle_decision"], "fits")
        self.assertEqual(baseline["budget"]["gaps"], [])
        self.assertIsNone(baseline["budget"]["a7_align_deg"])

        aligned = plan(GRASP, place_mm=[400, -200, 700], params=base_params,
                       from_pose_mm=[300, 100, 850], a7_align_deg=12.5)
        self.assertEqual([p["name"] for p in aligned["budget"]["phases"]],
                         ["perceive", "align_a7", "approach", "descend", "close",
                          "lift", "transfer", "open"])
        phase = aligned["budget"]["phases"][1]
        self.assertIsNone(phase["s"])
        self.assertIn("A7", phase["basis"])
        self.assertEqual(aligned["budget"]["gaps"], ["align_a7"])
        self.assertEqual(aligned["budget"]["a7_align_deg"], 12.5)
        self.assertEqual(aligned["cycle_decision"], "unknown")
        self.assertIsNone(aligned["within_cycle_target"])
        self.assertTrue(any("A7 对齐" in w for w in aligned["warnings"]))
        # 未实测相位不贡献秒数，known_s 与不含转腕时相同
        self.assertAlmostEqual(aligned["estimated_s"], baseline["estimated_s"], delta=0.05)

    def test_tiny_a7_alignment_is_not_a_phase(self):
        result = plan(GRASP, place_mm=[400, -200, 700],
                      params={"descend_mm_s": 20.0, "perception_s": 1.0},
                      from_pose_mm=[300, 100, 850], a7_align_deg=0.4)
        self.assertEqual(result["cycle_decision"], "fits")
        self.assertNotIn("align_a7", [p["name"] for p in result["budget"]["phases"]])
        self.assertEqual(result["budget"]["gaps"], [])
        self.assertEqual(result["budget"]["a7_align_deg"], 0.4)

    def test_bad_a7_alignment_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                plan(GRASP, a7_align_deg=value)

    def test_clearance_outside_band_warns(self):
        # 节拍缺口警告恒在，这里只查"净空越界"这一条
        def band_warn(result):
            return [w for w in result["warnings"] if "超出方案" in w]

        self.assertTrue(band_warn(plan(GRASP, params={"pre_grasp_mm": 200})))
        self.assertFalse(band_warn(plan(GRASP, params={"pre_grasp_mm": 100})))

    def test_ptp_transfer_warns(self):
        result = plan(GRASP, place_mm=[0, 0, 700], params={"transfer_motion": "ptp"})
        self.assertEqual(result["steps"][-2]["motion"], "ptp")
        self.assertTrue(any("PTP" in warning for warning in result["warnings"]))

    def test_bad_params_rejected(self):
        for params in ({"descend_mm_s": 0}, {"close_percent": 120},
                       {"transfer_motion": "spline"}, {"lift_mm": -1}):
            with self.assertRaises(ValueError):
                plan(GRASP, params=params)
        with self.assertRaises(ValueError):
            plan(np.diag([-1.0, 1, 1, 1]))

    def test_pre_grasp_uses_tool_axis(self):
        yawed = GRASP @ translate([0, 0, 0])
        yawed[:3, :3] = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])  # tool Z along World -X
        result = plan(yawed, params={"pre_grasp_mm": 100})
        pre = np.asarray(result["steps"][0]["target_mm"])
        np.testing.assert_allclose(pre - [300, 100, 650], [100, 0, 0], atol=1e-9)

    def test_place_tcp_override_wins(self):
        result = plan(GRASP, place_mm=[400, -200, 700], place_tcp_mm=[410, -190, 720])
        transfer = result["steps"][-2]
        np.testing.assert_allclose(transfer["target_mm"], [410, -190, 720])
        np.testing.assert_allclose(transfer["abc_rad"], result["steps"][1]["abc_rad"])
        self.assertTrue(result["complete"])

    def test_bad_place_tcp_rejected(self):
        with self.assertRaises(ValueError):
            plan(GRASP, place_mm=[400, -200, 700], place_tcp_mm=[1, 2])
        with self.assertRaises(ValueError):
            plan(GRASP, place_mm=[400, -200, 700], place_tcp_mm=[1, 2, float("nan")])

    def test_world_z_approach_mode_keeps_pre_grasp_and_lift_vertical(self):
        tilted = GRASP.copy()
        tilted[:3, :3] = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        result = plan(tilted, params={"pre_grasp_mm": 100, "lift_mm": 60, "approach_mode": "world_z"})
        pre, descend, _, lift = result["steps"]
        np.testing.assert_allclose(np.asarray(pre["target_mm"]) - descend["target_mm"],
                                   [0.0, 0.0, 100.0], atol=1e-9)
        np.testing.assert_allclose(np.asarray(lift["target_mm"]) - descend["target_mm"],
                                   [0.0, 0.0, 60.0], atol=1e-9)
        with self.assertRaises(ValueError):
            plan(GRASP, params={"approach_mode": "diagonal"})


if __name__ == "__main__":
    unittest.main()
