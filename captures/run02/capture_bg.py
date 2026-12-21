import sys
from pathlib import Path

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

stack = np.stack(frames)
bg = np.median(stack, axis=0)
np.save(out / "bg_raw.npy", bg)

valid = bg[bg > 0]
print("采帧数:", len(frames))
print("背景帧有效像素:", valid.size, "/", bg.size)
print("深度分布: min", valid.min(), "p1", np.percentile(valid, 1),
      "p25", np.percentile(valid, 25), "med", np.median(valid),
      "p75", np.percentile(valid, 75), "p99", np.percentile(valid, 99),
      "max", valid.max())
print("p25~p75 跨度:", np.percentile(valid, 75) - np.percentile(valid, 25))
