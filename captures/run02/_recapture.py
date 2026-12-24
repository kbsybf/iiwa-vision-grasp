"""分两步重采：--bg 清空桌面采背景；--cur 放物块采当前帧并生成 record.json。"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(r"d:/iiwa-vision-grasp")
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "Code" / "robot" / "libiiwa"))
import capture_frames as cf  # noqa: E402
import vcamera  # noqa: E402
from vision_common import connect, check  # noqa: E402

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["bg", "cur"])
ap.add_argument("--auto-yaw", action="store_true",
                help="启用路线 A：按 World 桌面顶面点云自动估计朝向并生成旋转后的 tool_abc_rad")
ap.add_argument("--yaw-mode", choices=["rect", "pca"], default="rect",
                help="朝向估计模式：rect 适合木块/方块，pca 适合玩偶/长条软体（默认 rect）")
args = ap.parse_args()

_, cam, _ = connect(cf.SERIAL)
try:
    mode_feature, st = cam.GetFeature("AcquisitionMode")
    check(mode_feature.SetValue(2), "cont")
    for s in (vcamera.SensorType.Depth, vcamera.SensorType.Texture):
        check(cam.SetSensorEnabled(s, True), "enable")
    for s in (vcamera.SensorType.Left, vcamera.SensorType.Right):
        has, st = cam.HasSensor(s)
        if st and has:
            check(cam.SetSensorEnabled(s, False), "disable")
    check(cam.SetMapDepthToTextureEnabled(False), "m1")
    check(cam.SetMapTextureToDepthEnabled(False), "m2")
    check(cam.SetUndistortionEnabled(vcamera.SensorType.Texture, False), "u")
    frames = cf.capture(cam, vcamera.SensorType.Depth, count=5, timeout_s=12)
finally:
    cam.Disconnect()

cur = np.median(np.stack(frames), axis=0)
scale = 1.0
if args.mode == "bg":
    np.save(HERE / "bg_raw.npy", cur.astype(np.float32))
    valid = cur[cur > 0]
    print("已更新背景帧 bg_raw.npy，有效像素", valid.size, "中位裸值", np.median(valid))
else:
    bg = np.load(HERE / "bg_raw.npy")
    np.savez_compressed(HERE / "frames.npz",
                        background_mm=bg.astype(float) * scale,
                        current_mm=cur.astype(float) * scale)
    examples = ROOT / "examples"
    config = json.loads((examples / "camera_fm851_e2.json").read_text(encoding="utf-8-sig"))
    config.update(json.loads((examples / "demo_config.json").read_text(encoding="utf-8-sig")))
    config.update({
        "source": "recorded",
        "frame_id": "run02-" + datetime.now().strftime("%Y%m%d_%H%M%S"),
        "frames_npz": "frames.npz",
        "depth_scale_mm": scale,
        "thresholds": {
            "plane_tol_mm": 3, "min_height_mm": 25, "min_delta_mm": 8,
            "max_std_mm": 4, "min_clearance_px": 3, "min_area_px": 300,
            "top_band_mm": 10.0,
        },
        "roi_xywh": [300, 320, 660, 420],
    })
    if args.auto_yaw:
        config["auto_yaw"] = {
            "enabled": True,
            "mode": args.yaw_mode,
            "base_closing_axis_world_deg": 0.0,
            "base_a7_deg": 80.38,
            "max_abs_a7_deg": 165.0,
        }
    (HERE / "record.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    valid = cur[cur > 0]
    print("已采当前帧并生成 record.json，有效像素", valid.size, "中位裸值", np.median(valid))
