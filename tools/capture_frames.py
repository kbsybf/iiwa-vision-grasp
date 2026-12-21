"""采集桌面深度帧，输出 pipeline.py --record 需要的 NPZ + 元数据 JSON。

运行环境：必须用 RobotVison 的 Python（带 vcamera SDK）：
    D:\\RobotVison\\RobotVison\\.venv\\Scripts\\python.exe tools/capture_frames.py --out <目录>

流程：先把桌面清空采背景帧，再放上物块采当前帧。输出 frames.npz
（含 background_mm / current_mm）与 record.json（从 demo_config.json 派生的完整配置）。
运行后用 pipeline.py --record <目录>/record.json 识别。

注意：depth_scale_mm 的几何正确性尚未经现场验证（depth_scale.json:
geometry_confirmed=false），若识别出的桌面高度明显不对，先查这个系数。
"""
import argparse
import json
import queue
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROBOTVISION_SCRIPTS = Path(r"D:\RobotVison\RobotVison\Scripts")
sys.path.insert(0, str(ROBOTVISION_SCRIPTS))

import vcamera  # noqa: E402
from vision_common import connect, check  # noqa: E402

SERIAL = "207000120550"


def capture(cam, sensor, count=1, timeout_s=10.0):
    """启动采集，收 count 帧后停止，返回 to_numpy 的数组列表。"""
    q = queue.Queue(maxsize=4)

    def on_frame(frame_set):
        image = frame_set.GetImage(sensor)
        if image.IsValid() and not q.full():
            q.put(image.to_numpy().copy())

    cam.RegisterFrameSetCallback(on_frame)
    check(cam.StartCapture(), "StartCapture")
    deadline = time.monotonic() + timeout_s
    frames = []
    while len(frames) < count and time.monotonic() < deadline:
        try:
            frames.append(q.get(timeout=0.2))
        except queue.Empty:
            pass
    cam.StopCapture()
    if len(frames) < count:
        raise TimeoutError(f"采帧超时：要 {count} 帧，只拿到 {len(frames)} 帧")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--serial", default=SERIAL, help="相机序列号")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    camera_utils, cam, info = connect(args.serial)
    try:
        mode, status = cam.GetFeature("AcquisitionMode")
        check(status, "GetFeature(AcquisitionMode)")
        check(mode.SetValue(2), "Continuous mode")

        for sensor in (vcamera.SensorType.Depth, vcamera.SensorType.Texture):
            check(cam.SetSensorEnabled(sensor, True), f"enable {sensor}")
        for sensor in (vcamera.SensorType.Left, vcamera.SensorType.Right):
            has, status = cam.HasSensor(sensor)
            if status == vcamera.CameraApiStatusCode.Success and has:
                check(cam.SetSensorEnabled(sensor, False), f"disable {sensor}")
        check(cam.SetMapDepthToTextureEnabled(False), "map depth->texture")
        check(cam.SetMapTextureToDepthEnabled(False), "map texture->depth")
        check(
            cam.SetUndistortionEnabled(vcamera.SensorType.Texture, False),
            "undistortion texture",
        )

        input("清空桌面，确认无物块后按 Enter 采集背景帧...")
        background_raw = capture(cam, vcamera.SensorType.Depth)[0]

        input("放上物块后按 Enter 采集当前帧...")
        current_raw = capture(cam, vcamera.SensorType.Depth)[0]

        depth_scale_mm = 1.0
        background_mm = background_raw.astype(np.float64) * depth_scale_mm
        current_mm = current_raw.astype(np.float64) * depth_scale_mm
        np.savez_compressed(
            out / "frames.npz",
            background_mm=background_mm,
            current_mm=current_mm,
        )

        examples = Path(__file__).resolve().parents[1] / "examples"
        config = json.loads((examples / "camera_fm851_e2.json").read_text(encoding="utf-8-sig"))
        config.update(json.loads((examples / "demo_config.json").read_text(encoding="utf-8-sig")))
        config.update({
            "source": "recorded",
            "frame_id": f"capture-{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "frames_npz": "frames.npz",
            "depth_scale_mm": depth_scale_mm,
        })
        (out / "record.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"已保存 frames.npz 与 record.json 到 {out}")
        for name, arr in (("background", background_raw), ("current", current_raw)):
            valid = arr[arr > 0]
            print(
                f"  {name}: 有效像素 {valid.size}/{arr.size} "
                f"({valid.size / arr.size:.1%})，中位裸值 {np.median(valid):.0f}"
            )
    finally:
        cam.Disconnect()


if __name__ == "__main__":
    main()
