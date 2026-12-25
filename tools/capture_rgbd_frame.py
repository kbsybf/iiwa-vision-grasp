"""采集一帧图漾 FM851-E2 同步 RGB-D 并打包为 Fast-RUA real/kuka 的 version=1 .rgbd 字节流。

必须用带 vcamera SDK 的 RobotVison Python 运行：
    D:\\RobotVison\\RobotVison\\.venv\\Scripts\\python.exe tools/capture_rgbd_frame.py --out frame.rgbd

字节格式与 PRO6000 侧 rua_harness/real/kuka/__init__.py:replay() 严格逐字节对齐：
  - 第 1 行：UTF-8 JSON 头 + '\\n'（source='recorded', version=1, shape=[960,1280],
    K_color, distortion, K_depth, texture_to_depth_mm, texture_to_world_mm 等）
  - 紧接 3 * 960 * 1280 字节 uint8 RGB（由 SDK BGR 转 RGB）
  - 紧接 4 * 960 * 1280 字节 little-endian float32 原始深度（mm）
"""
import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOTVISION_ROOT = Path(r"D:\RobotVison\RobotVison")
sys.path.insert(0, str(ROBOTVISION_ROOT / "Scripts"))

DEFAULT_FACTORY_CALIB = ROBOTVISION_ROOT / "Config" / "factory_calibration_baseline_20261204.json"
DEFAULT_DEMO_CONFIG = ROOT / "examples" / "demo_config.json"
DEFAULT_SN = "207000120550"


def pack_rgbd_bytes(rgb_u8, depth_mm_f32, meta):
    """Pack uint8 RGB (H,W,3) + float32 depth mm (H,W) + header dict into version=1 .rgbd bytes."""
    rgb = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    depth = np.ascontiguousarray(depth_mm_f32, dtype="<f4")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB shape (H, W, 3), got {rgb.shape}")
    if depth.shape != rgb.shape[:2]:
        raise ValueError(f"Depth shape {depth.shape} != RGB HW {rgb.shape[:2]}")
    header_obj = dict(meta)
    header_obj["version"] = 1
    header_obj["shape"] = [int(rgb.shape[0]), int(rgb.shape[1])]
    header = (json.dumps(header_obj, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    return header + rgb.tobytes() + depth.tobytes()


def load_calibration_meta(factory_calib_path=DEFAULT_FACTORY_CALIB,
                          demo_config_path=DEFAULT_DEMO_CONFIG):
    factory = json.loads(Path(factory_calib_path).read_text(encoding="utf-8-sig"))
    demo = json.loads(Path(demo_config_path).read_text(encoding="utf-8-sig"))
    t_wc = demo.get("T_world_camera")
    if t_wc is None:
        raise RuntimeError("examples/demo_config.json 缺少冻结的 T_world_camera")
    t_td = demo.get("T_texture_depth") or factory["sensors"]["Texture"]["extrinsic_sdk"]
    return {
        "depth_scale_mm": float(demo.get("depth_scale_mm", 1.0)),
        "K_color": factory["sensors"]["Texture"]["K"],
        "distortion": factory["sensors"]["Texture"]["dist"],
        "K_depth": factory["sensors"]["Depth"]["K"],
        "texture_to_depth_mm": t_td,
        "texture_to_world_mm": t_wc,
    }


def _pack_sdk_frame(bgr, depth_raw, c_idx, d_idx, c_ts, d_ts, recv_ns, calib_meta):
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"SDK Texture 不是 3 通道图像: shape={bgr.shape}")
    # SDK Texture 为 BGR，real/kuka/__init__.py 按 RGB 消费
    rgb = np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
    depth_mm = np.ascontiguousarray(
        depth_raw.astype(np.float32) * float(calib_meta["depth_scale_mm"]),
        dtype="<f4",
    )
    meta = {
        "source": "recorded",
        "received_ns": int(recv_ns),
        "color_index": int(c_idx),
        "depth_index": int(d_idx),
        "color_time_sdk": int(c_ts),
        "depth_time_sdk": int(d_ts),
        **calib_meta,
    }
    return pack_rgbd_bytes(rgb, depth_mm, meta)


def _open_configured_camera(sn):
    import vcamera
    from vision_common import check, connect

    _, cam, _ = connect(sn)
    mode_feature, st = cam.GetFeature("AcquisitionMode")
    check(st, "Get AcquisitionMode")
    check(mode_feature.SetValue(2), "Continuous mode")
    for s in (vcamera.SensorType.Depth, vcamera.SensorType.Texture):
        check(cam.SetSensorEnabled(s, True), f"Enable {s}")
    for s in (vcamera.SensorType.Left, vcamera.SensorType.Right):
        has, st = cam.HasSensor(s)
        if st and has:
            check(cam.SetSensorEnabled(s, False), f"Disable {s}")
    # 必须保持原始未畸变矫正且未对齐的 Depth/Texture，由下游按 factory calib 精确配准
    check(cam.SetMapDepthToTextureEnabled(False), "Disable depth->texture map")
    check(cam.SetMapTextureToDepthEnabled(False), "Disable texture->depth map")
    check(cam.SetUndistortionEnabled(vcamera.SensorType.Texture, False), "Disable undistort")
    return vcamera, cam


def capture_one_rgbd(sn=DEFAULT_SN, timeout_s=12.0,
                     factory_calib_path=DEFAULT_FACTORY_CALIB,
                     demo_config_path=DEFAULT_DEMO_CONFIG):
    from vision_common import check

    calib_meta = load_calibration_meta(factory_calib_path, demo_config_path)
    vcamera, cam = _open_configured_camera(sn)
    q = queue.Queue(maxsize=2)
    started = False
    try:
        def on_frame(fs):
            d = fs.GetImage(vcamera.SensorType.Depth)
            c = fs.GetImage(vcamera.SensorType.Texture)
            if not d.IsValid() or not c.IsValid() or q.full():
                return
            q.put_nowait((
                c.to_numpy().copy(),
                d.to_numpy().copy(),
                int(c.frame_index()),
                int(d.frame_index()),
                int(c.time_stamp()),
                int(d.time_stamp()),
                time.time_ns(),
            ))

        cam.RegisterFrameSetCallback(on_frame)
        check(cam.StartCapture(), "StartCapture")
        started = True
        try:
            frame = q.get(timeout=timeout_s)
        except queue.Empty as err:
            raise TimeoutError(f"图漾 RGB-D 采帧超时（{timeout_s} s 内未收到同步帧）") from err
    finally:
        try:
            if started:
                cam.StopCapture()
        finally:
            cam.Disconnect()

    return _pack_sdk_frame(*frame, calib_meta)


def serve_worker(sn=DEFAULT_SN, timeout_s=12.0,
                 factory_calib_path=DEFAULT_FACTORY_CALIB,
                 demo_config_path=DEFAULT_DEMO_CONFIG):
    """常驻采帧 worker：长连图漾 FM851-E2，按 stdin `GRAB <path>` 实时抓下一帧新鲜 RGB-D。

    协议（stdout 行控制，带固定前缀，不受 SDK 杂散输出干扰）：
      启动就绪: RUA_CAP_READY
      请求:     GRAB <out_path> | QUIT
      响应:     RUA_CAP_OK <bytes> | RUA_CAP_ERR <message>
    空闲时不拷贝像素缓冲，零额外内存开销；每次 GRAB 强制等待请求之后到达的新鲜帧。
    """
    from vision_common import check

    calib_meta = load_calibration_meta(factory_calib_path, demo_config_path)
    vcamera, cam = _open_configured_camera(sn)
    cond = threading.Condition()
    state = {"want": False, "min_ns": 0, "frame": None}
    started = False
    try:
        def on_frame(fs):
            with cond:
                if not state["want"]:
                    return
                min_ns = state["min_ns"]
            d = fs.GetImage(vcamera.SensorType.Depth)
            c = fs.GetImage(vcamera.SensorType.Texture)
            if not d.IsValid() or not c.IsValid():
                return
            now_ns = time.time_ns()
            if now_ns < min_ns:
                return
            frame = (
                c.to_numpy().copy(),
                d.to_numpy().copy(),
                int(c.frame_index()),
                int(d.frame_index()),
                int(c.time_stamp()),
                int(d.time_stamp()),
                now_ns,
            )
            with cond:
                if state["want"]:
                    state["frame"] = frame
                    state["want"] = False
                    cond.notify_all()

        cam.RegisterFrameSetCallback(on_frame)
        check(cam.StartCapture(), "StartCapture")
        started = True
        print("RUA_CAP_READY", flush=True)

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            if line == "QUIT":
                break
            if not line.startswith("GRAB "):
                print(f"RUA_CAP_ERR unknown command: {line}", flush=True)
                continue
            out_path = Path(line[5:].strip())
            try:
                req_ns = time.time_ns()
                with cond:
                    state["frame"] = None
                    state["min_ns"] = req_ns
                    state["want"] = True
                    cond.wait_for(lambda: state["frame"] is not None, timeout=timeout_s)
                    frame = state["frame"]
                    state["want"] = False
                if frame is None:
                    raise TimeoutError(f"图漾常驻 worker 采帧超时（{timeout_s} s 内未收到同步帧）")
                raw = _pack_sdk_frame(*frame, calib_meta)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(raw)
                print(f"RUA_CAP_OK {len(raw)}", flush=True)
            except Exception as err:
                msg = str(err).replace("\n", " ").strip()
                print(f"RUA_CAP_ERR {msg}", flush=True)
    finally:
        try:
            if started:
                cam.StopCapture()
        finally:
            cam.Disconnect()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sn", default=DEFAULT_SN)
    ap.add_argument("--timeout-s", type=float, default=12.0)
    ap.add_argument("--out", type=Path, default=None, help="写入 .rgbd 文件路径；省略则写 stdout")
    ap.add_argument("--worker", action="store_true", help="常驻采帧 worker 模式（stdin GRAB/QUIT）")
    ap.add_argument("--factory-calib", type=Path, default=DEFAULT_FACTORY_CALIB)
    ap.add_argument("--demo-config", type=Path, default=DEFAULT_DEMO_CONFIG)
    args = ap.parse_args()

    if args.worker:
        serve_worker(
            sn=args.sn, timeout_s=args.timeout_s,
            factory_calib_path=args.factory_calib,
            demo_config_path=args.demo_config,
        )
        return

    raw = capture_one_rgbd(
        sn=args.sn, timeout_s=args.timeout_s,
        factory_calib_path=args.factory_calib,
        demo_config_path=args.demo_config,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(raw)
        print(f"CAPTURED_RGBD {args.out} bytes={len(raw)}", flush=True)
    else:
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
