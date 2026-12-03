import unittest
import numpy as np
from app.pipeline import DEMO_CONFIG, demo, replay


class PlushReplayTests(unittest.TestCase):
    def test_candidate_world_and_units(self):
        t = np.eye(4)
        t[:3, 3] = [10, -5, 20]
        r = replay(*demo(), dict(DEMO_CONFIG, T_world_camera=t))
        self.assertEqual(r["status"], "candidate")
        self.assertEqual(r["camera_mm"][2], 650)
        np.testing.assert_allclose(np.subtract(r["world_surface_mm"], r["camera_mm"]), [10,-5,20])

    def test_empty_and_missing(self):
        bg, _ = demo()
        self.assertEqual(replay(bg, bg, DEMO_CONFIG)["reason"], "empty")
        self.assertEqual(replay(bg*0, bg, DEMO_CONFIG)["reason"], "table_fit")

    def test_multiple_and_hole(self):
        bg, z = demo()
        z[4:14, 4:14] = 650
        self.assertEqual(replay(bg, z, DEMO_CONFIG)["reason"], "multiple_targets")
        bg, z = demo()
        z[30:35, 38:43] = 0
        r = replay(bg, z, DEMO_CONFIG)
        u, v = r["uv_px"]
        self.assertTrue(np.all(z[v-2:v+3, u-2:u+3] > 0))

    def test_reject_reflection(self):
        with self.assertRaises(ValueError):
            replay(*demo(), dict(DEMO_CONFIG, T_world_camera=np.diag([-1,1,1,1])))
