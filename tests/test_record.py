"""相机原始帧 → record 的转换测试。

这层最容易犯的错是"裁了图没移主点"：程序不报错，回放也跑得下去，只是整幅点云
绕错了光轴，最后表现为"手眼标定不准"。所以主点平移单独钉一个用例，ROI 退化成
0 偏移时用同一个期望值会掩盖错误，这里必须用非零裁剪。
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception import record  # noqa: E402
from pipeline import replay  # noqa: E402

MATRIX = [[150.0, 0.0, 40.0], [0.0, 150.0, 32.0], [0.0, 0.0, 1.0]]


def synthetic_desk(height=65, width=81, table=700.0, object_mm=650.0):
    """一块桌面 + 一个椭圆目标，形状与 pipeline.demo 同源，便于直接比状态。"""
    v, u = np.indices((height, width))
    background = np.full((height, width), table, dtype=np.uint16)
    current = background.copy()
    body = ((u - 40) / 13) ** 2 + ((v - 32) / 16) ** 2 <= 1
    current[body] = np.uint16(object_mm)
    return background, current


def write_raw(path, depth, metadata):
    np.savez_compressed(path, depth_raw=depth.astype(np.uint16),
                        metadata_json=np.array(json.dumps(metadata)))


class CropAndIntrinsicsTests(unittest.TestCase):
    def test_crop_takes_the_window(self):
        depth = np.arange(20, dtype=np.float32).reshape(4, 5)
        window, x0, y0 = record.crop_window(depth, (1, 2, 3, 2))
        self.assertEqual((x0, y0), (1, 2))
        self.assertEqual(window.shape, (2, 3))
        np.testing.assert_array_equal(window, depth[2:4, 1:4])

    def test_roi_out_of_bounds_is_refused_not_clamped(self):
        depth = np.zeros((4, 5), dtype=np.float32)
        with self.assertRaises(ValueError):
            record.crop_window(depth, (3, 2, 3, 2))

    def test_principal_point_shifts_by_the_crop_offset(self):
        fx, fy, cx, cy = record.intrinsics_for({"sdk_intrinsic_matrix": MATRIX}, 100, 60)
        self.assertEqual((fx, fy), (150.0, 150.0))
        self.assertEqual((cx, cy), (40.0 - 100, 32.0 - 60))

    def test_missing_matrix_is_refused(self):
        with self.assertRaises(ValueError):
            record.intrinsics_for({}, 0, 0)


class DepthScaleTests(unittest.TestCase):
    def test_scale_comes_from_metadata(self):
        depth, scale = record.scale_to_mm(np.ones((2, 2), dtype=np.float32),
                                          {"depth_scale_mm": 0.1})
        self.assertAlmostEqual(scale, 0.1)
        self.assertAlmostEqual(float(depth[0, 0]), 0.1, places=6)

    def test_explicit_scale_overrides_metadata(self):
        _, scale = record.scale_to_mm(np.ones((2, 2), dtype=np.float32),
                                      {"depth_scale_mm": 0.1}, depth_scale=1.0)
        self.assertEqual(scale, 1.0)

    def test_missing_scale_is_refused(self):
        with self.assertRaises(ValueError):
            record.scale_to_mm(np.ones((2, 2), dtype=np.float32), {})


class DepthSummaryTests(unittest.TestCase):
    def test_far_scene_reports_no_near_surface(self):
        far = np.full((40, 60), 2760.0, dtype=np.float32)
        info = record.depth_summary(far)
        self.assertEqual(info["near_ratio"], 0.0)
        self.assertEqual(info["nearest_mm"], 2760.0)

    def test_near_ratio_counts_only_close_pixels(self):
        frame = np.full((10, 10), 2000.0, dtype=np.float32)
        frame[:5] = 800.0
        info = record.depth_summary(frame)
        self.assertAlmostEqual(info["near_ratio"], 0.5)
        self.assertEqual(info["nearest_mm"], 800.0)

    def test_blocks_without_depth_are_none(self):
        frame = np.zeros((8, 8), dtype=np.float32)
        frame[:4] = 700.0
        grid = record.depth_summary(frame, blocks=(2, 2))["blocks"]
        self.assertEqual(grid[0][0], 700.0)
        self.assertIsNone(grid[1][0])


class BuildRecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.metadata = {"camera": "FM851-E2", "serial": "207000120550",
                         "width": 81, "height": 65, "depth_scale_mm": 1.0,
                         "sdk_intrinsic_matrix": MATRIX}

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, roi=None, bg=None, cur=None, metadata=None):
        bg = synthetic_desk()[0] if bg is None else bg
        cur = synthetic_desk()[1] if cur is None else cur
        bg_path, cur_path = self.dir / "bg.npz", self.dir / "cur.npz"
        write_raw(bg_path, bg, metadata or self.metadata)
        write_raw(cur_path, cur, metadata or self.metadata)
        return record.build_record(bg_path, cur_path, self.dir / "out", roi=roi,
                                   frame_id="case")

    def test_record_replays_to_a_candidate(self):
        built = self.build()
        with np.load(self.dir / "out" / built["frames_npz"]) as frames:
            result = replay(frames["background_mm"], frames["current_mm"], built)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["source"], "recorded")
        self.assertEqual(result["grasp"]["reason"], "no_extrinsics")  # 闸门照常生效

    def test_sub_millimetre_raw_units_are_scaled_once(self):
        # 0.1 mm 码值：7000→700 mm。record 存 mm 后 depth_scale_mm 必须是 1.0，
        # 否则 replay 再乘 0.1，桌面缩到 70 mm，回放停在 empty。
        meta = dict(self.metadata, depth_scale_mm=0.1)
        bg, cur = synthetic_desk()
        raw_bg = (bg.astype(np.float32) * 10).astype(np.uint16)
        raw_cur = (cur.astype(np.float32) * 10).astype(np.uint16)
        bg_path, cur_path = self.dir / "bg.npz", self.dir / "cur.npz"
        write_raw(bg_path, raw_bg, meta)
        write_raw(cur_path, raw_cur, meta)
        built = record.build_record(bg_path, cur_path, self.dir / "out", frame_id="submm")
        self.assertEqual(built["depth_scale_mm"], 1.0)
        self.assertAlmostEqual(built["_camera"]["source_depth_scale_mm"], 0.1)
        with np.load(self.dir / "out" / built["frames_npz"]) as frames:
            self.assertAlmostEqual(float(np.median(frames["background_mm"])), 700.0)
            result = replay(frames["background_mm"], frames["current_mm"], built)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["grasp"]["reason"], "no_extrinsics")

    def test_explicit_scale_override_also_scales_once(self):
        meta = dict(self.metadata, depth_scale_mm=1.0)
        bg, cur = synthetic_desk()
        raw_bg = (bg.astype(np.float32) * 10).astype(np.uint16)
        raw_cur = (cur.astype(np.float32) * 10).astype(np.uint16)
        bg_path, cur_path = self.dir / "bg.npz", self.dir / "cur.npz"
        write_raw(bg_path, raw_bg, meta)
        write_raw(cur_path, raw_cur, meta)
        built = record.build_record(bg_path, cur_path, self.dir / "out", frame_id="override",
                                    depth_scale=0.1)
        self.assertEqual(built["depth_scale_mm"], 1.0)
        self.assertAlmostEqual(built["_camera"]["source_depth_scale_mm"], 0.1)
        with np.load(self.dir / "out" / built["frames_npz"]) as frames:
            result = replay(frames["background_mm"], frames["current_mm"], built)
        self.assertEqual(result["status"], "candidate")

    def test_record_carries_shifted_intrinsics_after_crop(self):
        built = self.build(roi=(5, 3, 71, 57))
        self.assertEqual(built["intrinsics"], [150.0, 150.0, 35.0, 29.0])
        self.assertEqual(built["_camera"]["crop_offset_px"], [5, 3])
        with np.load(self.dir / "out" / built["frames_npz"]) as frames:
            self.assertEqual(frames["background_mm"].shape, (57, 71))

    def test_mismatched_shapes_are_refused(self):
        bg, _ = synthetic_desk()
        cur, _ = synthetic_desk(height=50, width=81)
        with self.assertRaises(ValueError):
            self.build(bg=bg, cur=cur)

    def test_different_cameras_are_refused(self):
        bg, cur = synthetic_desk()
        other = dict(self.metadata, serial="000000000000")
        write_raw(self.dir / "bg.npz", bg, self.metadata)
        write_raw(self.dir / "cur.npz", cur, other)
        with self.assertRaises(ValueError):
            record.build_record(self.dir / "bg.npz", self.dir / "cur.npz", self.dir / "out")


if __name__ == "__main__":
    unittest.main()
