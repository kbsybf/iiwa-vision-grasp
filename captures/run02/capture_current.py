import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import capture_frames as cf

import vcamera
from vision_common import connect, check

out = Path(__file__).resolve().parent
_, cam, _ = connect(cf.SERIAL)
try:
    mode, st = cam.GetFeature("AcquisitionMode")
    check(mode.SetValue(2), "cont")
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
bg = np.load(out / "bg_raw.npy")
scale = 1.0
np.savez_compressed(out / "frames.npz", background_mm=bg.astype(float) * scale,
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
        "plane_tol_mm": 2, "min_height_mm": 10, "min_delta_mm": 8,
        "max_std_mm": 4, "min_clearance_px": 3, "min_area_px": 40,
    },
    "roi_xywh": [400, 0, 200, 200],
})
(out / "record.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

valid = cur[cur > 0]
print("当前帧有效像素:", valid.size, "中位裸值:", np.median(valid))
print("ROI:", config["roi_xywh"])
