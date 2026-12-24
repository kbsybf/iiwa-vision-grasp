"""云端 GPU 轻量 HTTP→ZMQ 代理：把上游 NVlabs/GraspGen ZMQ 服务包成标准 JSON 接口。

运行位置：云端 GPU 机器（已安装 NVlabs/GraspGen，与 graspgen_server.py 同机）。
本机上位机只需建一条 SSH 隧道，不需要在 Windows .venv 安装 pyzmq/msgpack/torch：

    # 云端机器（终端 1）：启动上游 ZMQ 服务
    python client-server/graspgen_server.py \
        --gripper_config /path/to/GraspGenModels/checkpoints/graspgen_robotiq_2f_140.yml \
        --port 5556

    # 云端机器（终端 2）：启动本代理（仅监听 127.0.0.1，不暴露公网）
    python graspgen_cloud_proxy.py --zmq-port 5556 --http-port 5557

    # 本地 Windows 上位机：建立 SSH 端口转发
    ssh -N -L 5557:127.0.0.1:5557 <user>@<cloud-host>
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

KNOWN_GRIPPERS = {
    "robotiq_2f_140": {"depth_m": 0.195, "max_opening_m": 0.136},
    "franka_panda": {"depth_m": 0.10527314, "max_opening_m": 0.10537486},
    "single_suction_cup_30mm": {"depth_m": 0.100, "max_opening_m": 0.030},
}


def _resolve_gripper_specs(meta, depth_override, opening_override):
    name = str((meta or {}).get("gripper_name") or "unknown").strip() or "unknown"
    defaults = KNOWN_GRIPPERS.get(name, {})
    depth_m = depth_override if depth_override is not None else defaults.get("depth_m")
    if depth_m is None or depth_m <= 0:
        raise ValueError(
            f"未知夹爪 '{name}' 的 depth_m：请用 --gripper-depth-m 显式指定（米）")
    opening_m = opening_override if opening_override is not None else defaults.get("max_opening_m")
    info = {"name": name, "depth_m": float(depth_m)}
    if opening_m is not None:
        info["max_opening_m"] = float(opening_m)
    return info


def make_handler(zmq_host, zmq_port, depth_override, opening_override):
    from grasp_gen.serving.zmq_client import GraspGenClient

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") != "/health":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                with GraspGenClient(host=zmq_host, port=zmq_port) as client:
                    meta = getattr(client, "server_metadata", {}) or {}
                gripper = _resolve_gripper_specs(meta, depth_override, opening_override)
                self._send_json(200, {"status": "ok", "zmq": f"{zmq_host}:{zmq_port}",
                                      "gripper": gripper, "server_metadata": meta})
            except Exception as err:
                self._send_json(503, {"status": "error", "error": str(err)})

        def do_POST(self):
            if self.path.rstrip("/") != "/infer":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 50 * 1024 * 1024:
                    raise ValueError(f"invalid Content-Length: {length}")
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                pts = np.asarray(req["points_m"], dtype=np.float32)
                if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 10:
                    raise ValueError("points_m must be (N, 3) with N >= 10")
                if not np.all(np.isfinite(pts)):
                    raise ValueError("points_m contains NaN or Inf")
                num_grasps = int(req.get("num_grasps", 200))
                topk = int(req.get("topk_num_grasps", 50))
                t0 = time.monotonic()
                with GraspGenClient(host=zmq_host, port=zmq_port) as client:
                    # 直接发送原始相机系米制点云，不做质心平移（服务端内部自行中心化并还原）
                    grasps, confidences = client.infer(
                        pts, num_grasps=num_grasps, topk_num_grasps=topk)
                    meta = getattr(client, "server_metadata", {}) or {}
                elapsed = time.monotonic() - t0
                gripper = _resolve_gripper_specs(meta, depth_override, opening_override)
                payload = {
                    "source": "graspgen",
                    "frame": "camera_depth_optical",
                    "unit": "m",
                    "gripper": gripper,
                    "grasps": np.asarray(grasps, dtype=float).tolist(),
                    "confidences": np.asarray(confidences, dtype=float).tolist(),
                    "inference_s": round(elapsed, 3),
                    "num_input_points": int(len(pts)),
                }
                self._send_json(200, payload)
            except ValueError as err:
                self._send_json(400, {"error": str(err)})
            except Exception as err:
                self._send_json(500, {"error": str(err)})

        def log_message(self, fmt, *args):
            print(f"[graspgen-proxy] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zmq-host", default="127.0.0.1")
    ap.add_argument("--zmq-port", type=int, default=5556)
    ap.add_argument("--http-host", default="127.0.0.1")
    ap.add_argument("--http-port", type=int, default=5557)
    ap.add_argument("--gripper-depth-m", type=float, default=None,
                    help="覆盖夹爪 base→指尖 深度（米）；robotiq_2f_140 默认 0.195")
    ap.add_argument("--gripper-max-opening-m", type=float, default=None,
                    help="覆盖夹爪最大开口（米）；robotiq_2f_140 默认 0.136")
    args = ap.parse_args()

    handler = make_handler(args.zmq_host, args.zmq_port,
                           args.gripper_depth_m, args.gripper_max_opening_m)
    server = ThreadingHTTPServer((args.http_host, args.http_port), handler)
    print(f"GraspGen HTTP→ZMQ proxy listening on http://{args.http_host}:{args.http_port} "
          f"-> tcp://{args.zmq_host}:{args.zmq_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
