"""本机 GraspGen 端到端桥接：从录制深度帧提取目标点云 → 请求云端 GraspGen → 输出可执行 target JSON。

不依赖 torch/pyzmq：默认 `--mode http` 用 Python 标准库 urllib 经 SSH 隧道访问云端
`tools/graspgen_cloud_proxy.py`（`http://127.0.0.1:5557/infer`）；也支持：
- `--mode zmq`：若当前环境装了上游 `grasp_gen.serving.zmq_client`，直接连 ZMQ；
- `--mode file --input <graspgen_result.json>`：消费已导出的 GraspGen 结果；
- `--mode mock`：基于真实提取的点云质心生成合成顶抓候选，用于无云端 GPU 时的全链路离线联调。

示例（离线自检，用昨天/今天的真实帧）：
    .venv/Scripts/python tools/graspgen_bridge.py \
        --record captures/run02/record.json --mode mock \
        --out captures/run02/target_graspgen_mock.json

示例（连云端 GPU，先 ssh -N -L 5557:127.0.0.1:5557 user@cloud）：
    .venv/Scripts/python tools/graspgen_bridge.py \
        --record captures/run02/record.json --mode http \
        --url http://127.0.0.1:5557 --out captures/run02/target_graspgen.json
"""
import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grasp.graspgen import DEFAULT_VERTICAL_POLICY, to_vertical_executable  # noqa: E402
from grasp.pose import world_camera_matrix  # noqa: E402
from perception.plush import extract_target_cloud  # noqa: E402


def load_cloud_from_record(record_path, max_points=4096, group_close_px=0):
    config = json.loads(Path(record_path).read_text(encoding="utf-8-sig"))
    if config.get("depth_scale_mm") is None:
        raise ValueError("record JSON 缺少 depth_scale_mm，拒绝提取点云")
    frames_path = Path(record_path).parent / config["frames_npz"]
    with np.load(frames_path, allow_pickle=False) as frames:
        cloud = extract_target_cloud(
            frames["background_mm"], frames["current_mm"],
            config["intrinsics"], config["thresholds"],
            depth_scale_mm=config["depth_scale_mm"],
            roi_xywh=config.get("roi_xywh"),
            max_points=max_points,
            group_close_px=group_close_px,
        )
    return config, cloud


def query_http(url, points_m, world_from_depth_mm=None, frame_id="external",
               num_grasps=200, topk=50, seed=42, timeout_s=60.0):
    endpoint = url.rstrip("/") + "/infer"
    payload = {
        "frame_id": str(frame_id),
        "points_m": np.asarray(points_m, dtype=np.float32).tolist(),
        "num_grasps": int(num_grasps),
        "topk": int(topk),
        "topk_num_grasps": int(topk),
        "seed": int(seed),
    }
    if world_from_depth_mm is not None:
        payload["world_from_depth_mm"] = np.asarray(world_from_depth_mm, dtype=float).tolist()
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint, data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            resp_json = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"云端 GraspGen 返回 HTTP {err.code} ({endpoint}): {detail}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(
            f"连接云端 GraspGen ({endpoint}) 失败：{err}。\n"
            "请确认：① 云端 graspgen_service.sh start 0 18400 已启动；"
            "② 本机已建 SSH 隧道（ssh -L 18400:127.0.0.1:18400 yhwang@10.20.246.53）。"
        ) from err

    # 兼容两种云端 HTTP 服务格式：
    # 1) 直接返回标准 graspgen_result（含 grasps / confidences）；
    # 2) Fast_RUA scripts/graspgen/server.py 返回 candidates[].base_world_mm + score。
    if "grasps" in resp_json and "confidences" in resp_json:
        return resp_json
    if "candidates" in resp_json:
        if world_from_depth_mm is None:
            raise ValueError("服务端返回 base_world_mm，需要 world_from_depth_mm 还原到相机 Depth 系")
        dw_inv = np.linalg.inv(np.asarray(world_from_depth_mm, dtype=float))
        grasps, confidences = [], []
        for row in resp_json["candidates"]:
            base_w = np.asarray(row["base_world_mm"], dtype=float)
            base_d = dw_inv @ base_w
            base_d[:3, 3] *= 0.001  # mm → m
            grasps.append(base_d.tolist())
            confidences.append(float(row["score"]))
        info = resp_json.get("info") or {}
        return {
            "source": "graspgen",
            "frame": "camera_depth_optical",
            "unit": "m",
            "gripper": resp_json.get("gripper") or {
                "name": "robotiq_2f_140", "depth_m": 0.195, "max_opening_m": 0.136,
            },
            "grasps": grasps,
            "confidences": confidences,
            "inference_s": info.get("inference_s"),
            "num_input_points": info.get("num_input_points", int(len(points_m))),
            "server_info": info,
            "server_passed_three_filters": resp_json.get("passed_three_filters"),
        }
    raise ValueError(f"无法识别云端 GraspGen 响应格式，keys={sorted(resp_json.keys())}")


def query_zmq(host, port, points_m, num_grasps=200, topk=50,
              gripper_depth_m=0.195, gripper_max_opening_m=0.136):
    try:
        from grasp_gen.serving.zmq_client import GraspGenClient
    except ImportError as err:
        raise RuntimeError(
            "当前 Python 环境未安装上游 grasp_gen（含 pyzmq/msgpack/msgpack-numpy）。"
            "推荐改用 --mode http 经云端 tools/graspgen_cloud_proxy.py 调用，避免污染本机 .venv。"
        ) from err
    t0 = time.monotonic()
    with GraspGenClient(host=host, port=int(port)) as client:
        grasps, confidences = client.infer(
            np.asarray(points_m, dtype=np.float32),
            num_grasps=int(num_grasps), topk_num_grasps=int(topk))
        meta = getattr(client, "server_metadata", {}) or {}
    return {
        "source": "graspgen",
        "frame": "camera_depth_optical",
        "unit": "m",
        "gripper": {
            "name": str(meta.get("gripper_name") or "robotiq_2f_140"),
            "depth_m": float(gripper_depth_m),
            "max_opening_m": float(gripper_max_opening_m),
        },
        "grasps": np.asarray(grasps, dtype=float).tolist(),
        "confidences": np.asarray(confidences, dtype=float).tolist(),
        "inference_s": round(time.monotonic() - t0, 3),
        "num_input_points": int(len(points_m)),
    }


def mock_graspgen_result(points_m, config, depth_m=0.195, closing_yaw_deg=30.0):
    """离线联调用合成候选：在真实提取点云的 World 质心上方生成 3 个 GraspGen 格式候选。

    仅用于验证本地点云导出 → 坐标换算 → 竖直 A7 对齐 → grasp_run 预览链路，不是真实模型输出。
    """
    t_wc = world_camera_matrix(config["T_world_camera"], config.get("T_texture_depth"))
    t_cw = np.linalg.inv(t_wc)
    pts_w = (t_wc[:3, :3] @ (np.asarray(points_m, dtype=float) * 1000.0).T).T + t_wc[:3, 3]
    centroid_w = np.median(pts_w, axis=0)
    top_z = float(np.percentile(pts_w[:, 2], 95))
    tip_w = np.array([centroid_w[0], centroid_w[1], max(top_z - 20.0, 15.0)], dtype=float)

    def world_grasp_to_cam_p(yaw_deg, tilt_deg=0.0):
        # GraspGen base link: +Z 沿接近方向（朝下），+X 沿闭合方向，base 在 tip - depth * approach。
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        r_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        # +Z = [0, 0, -1], +X = [cos(yaw), sin(yaw), 0], +Y = cross(Z, X) = [sin(yaw), -cos(yaw), 0]
        r_top = r_yaw @ np.diag([1.0, -1.0, -1.0])
        if tilt_deg:
            ct, st = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
            r_tilt = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]])
            r_w = r_top @ r_tilt
        else:
            r_w = r_top
        base_w = tip_w - r_w[:, 2] * (depth_m * 1000.0)
        t_w = np.eye(4)
        t_w[:3, :3] = r_w
        t_w[:3, 3] = base_w
        p_cam = t_cw @ t_w
        p_cam[:3, 3] /= 1000.0  # mm → m
        return p_cam.tolist()

    return {
        "source": "graspgen",
        "frame": "camera_depth_optical",
        "unit": "m",
        "_mock": True,
        "_note": "离线合成候选（基于实拍点云质心），仅做链路联调，不是云端 GraspGen 实跑输出",
        "gripper": {"name": "robotiq_2f_140", "depth_m": float(depth_m), "max_opening_m": 0.136},
        "grasps": [
            world_grasp_to_cam_p(closing_yaw_deg, tilt_deg=4.0),
            world_grasp_to_cam_p(closing_yaw_deg + 90.0, tilt_deg=8.0),
            world_grasp_to_cam_p(closing_yaw_deg, tilt_deg=25.0),
        ],
        "confidences": [0.91, 0.84, 0.95],
        "inference_s": 0.0,
        "num_input_points": int(len(points_m)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", type=Path, required=True, help="录制帧配置 JSON（含 frames_npz 与外参/TCP）")
    ap.add_argument("--mode", choices=("http", "zmq", "file", "mock"), default="http")
    ap.add_argument("--url", default="http://127.0.0.1:18400", help="--mode http 的服务地址（默认 18400）")
    ap.add_argument("--host", default="127.0.0.1", help="--mode zmq 的服务端地址")
    ap.add_argument("--port", type=int, default=5556, help="--mode zmq 的端口")
    ap.add_argument("--input", type=Path, default=None, help="--mode file 的 graspgen_result.json")
    ap.add_argument("--out", type=Path, default=None, help="输出可执行 target JSON 路径")
    ap.add_argument("--save-cloud", type=Path, default=None, help="可选：保存导出的 points_m.npy")
    ap.add_argument("--save-raw", type=Path, default=None, help="可选：保存原始 graspgen_result.json")
    ap.add_argument("--max-points", type=int, default=4096)
    ap.add_argument("--num-grasps", type=int, default=800)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout-s", type=float, default=60.0)
    ap.add_argument("--max-tilt-deg", type=float, default=DEFAULT_VERTICAL_POLICY["max_tilt_deg"])
    ap.add_argument("--min-confidence", type=float, default=DEFAULT_VERTICAL_POLICY["min_confidence"])
    ap.add_argument("--min-tip-z-mm", type=float, default=DEFAULT_VERTICAL_POLICY["min_tip_z_mm"])
    ap.add_argument("--tip-depth-offset-mm", type=float,
                    default=DEFAULT_VERTICAL_POLICY["tip_depth_offset_mm"],
                    help="沿 World -Z 的指垫深度偏置 mm（AG-95 指垫中点建议 17.0，玩偶建议 20.0）")
    ap.add_argument("--group-close-px", type=int, default=0,
                    help="前景碎片聚类核直径 px（>0 时合并深色毛缝拆开的玩偶碎片，如 21）")
    ap.add_argument("--plush", action="store_true",
                    help="一键毛绒玩偶预设：21 px 碎片聚类、70° 倾角投影、20 mm 深抓、"
                         "30–85 mm 局部宽度 + 45 mm 单侧净空 + 防顶边浅抓 + 20 mm 预抓净空")
    ap.add_argument("--yaw-offset-deg", type=float, default=0.0)
    ap.add_argument("--base-closing-axis-deg", type=float, default=None)
    ap.add_argument("--base-a7-deg", type=float, default=None)
    ap.add_argument("--mock-yaw-deg", type=float, default=30.0)
    args = ap.parse_args(argv)

    group_close_px = args.group_close_px
    max_tilt_deg = args.max_tilt_deg
    tip_depth_offset_mm = args.tip_depth_offset_mm
    if args.plush:
        if group_close_px == 0:
            group_close_px = 21
        if max_tilt_deg == DEFAULT_VERTICAL_POLICY["max_tilt_deg"]:
            max_tilt_deg = 70.0
        if tip_depth_offset_mm == DEFAULT_VERTICAL_POLICY["tip_depth_offset_mm"]:
            tip_depth_offset_mm = 20.0

    t_start = time.monotonic()
    config, cloud = load_cloud_from_record(
        args.record, max_points=args.max_points, group_close_px=group_close_px)
    if cloud["status"] != "ok":
        print(json.dumps(cloud, ensure_ascii=False, indent=2))
        return 2
    t_cloud = time.monotonic() - t_start

    points_m = cloud["points_m"]
    if args.save_cloud is not None:
        args.save_cloud.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_cloud, points_m)
        meta_path = args.save_cloud.with_suffix(".meta.json")
        meta = {
            "frame_id": config.get("frame_id", "graspgen-01"),
            "num_points_raw": cloud["num_points_raw"],
            "num_points": cloud["num_points"],
            "camera_centroid_m": cloud["camera_centroid_m"],
            "surface_height_mm": cloud["surface_height_mm"],
            "roi_xywh": cloud["roi_xywh"],
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.mode == "http":
        dw = (world_camera_matrix(config["T_world_camera"], config.get("T_texture_depth"))
              if config.get("T_world_camera") is not None else None)
        raw = query_http(
            args.url, points_m, world_from_depth_mm=dw,
            frame_id=config.get("frame_id", "graspgen-01"),
            num_grasps=args.num_grasps, topk=args.topk,
            seed=args.seed, timeout_s=args.timeout_s,
        )
    elif args.mode == "zmq":
        raw = query_zmq(args.host, args.port, points_m, args.num_grasps, args.topk)
    elif args.mode == "file":
        if args.input is None:
            ap.error("--mode file 必须指定 --input")
        raw = json.loads(args.input.read_text(encoding="utf-8-sig"))
    else:
        raw = mock_graspgen_result(points_m, config, closing_yaw_deg=args.mock_yaw_deg)

    if args.save_raw is not None:
        args.save_raw.parent.mkdir(parents=True, exist_ok=True)
        args.save_raw.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    vpolicy = {
        "max_tilt_deg": max_tilt_deg,
        "min_confidence": args.min_confidence,
        "min_tip_z_mm": args.min_tip_z_mm,
        "tip_depth_offset_mm": tip_depth_offset_mm,
        "yaw_offset_deg": args.yaw_offset_deg,
    }
    if args.plush:
        vpolicy.update({
            "min_local_span_mm": 30.0,
            "max_local_span_mm": 85.0,
            "max_local_half_mm": 45.0,
            "max_tip_z_quantile": 0.90,
            "min_pregrasp_clearance_mm": 20.0,
        })
    if args.base_closing_axis_deg is not None:
        vpolicy["base_closing_axis_world_deg"] = args.base_closing_axis_deg
    if args.base_a7_deg is not None:
        vpolicy["base_a7_deg"] = args.base_a7_deg

    cloud_world_mm = None
    if config.get("T_world_camera") is not None:
        dw = world_camera_matrix(config["T_world_camera"], config.get("T_texture_depth"))
        cloud_world_mm = (dw[:3, :3] @ (points_m.astype(float) * 1000.0).T).T + dw[:3, 3]

    result = to_vertical_executable(
        raw, config, vpolicy,
        frame_id=config.get("frame_id", "graspgen-01"),
        object_height_mm=cloud["surface_height_mm"],
        cloud_world_mm=cloud_world_mm,
    )
    result["timing_s"] = {
        "cloud_extract_s": round(t_cloud, 3),
        "graspgen_infer_s": raw.get("inference_s"),
        "total_bridge_s": round(time.monotonic() - t_start, 3),
    }
    if raw.get("_mock"):
        result["_mock"] = True

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    gg = result.get("graspgen") or {}
    grasp = result.get("grasp") or {}
    print(f"[GraspGen Bridge] mode={args.mode} points={cloud['num_points']}/{cloud['num_points_raw']} "
          f"status={result.get('status')} accepted={gg.get('accepted')}/{gg.get('total')} "
          f"rejected={gg.get('rejected')} t={result['timing_s']}")
    if grasp.get("status") == "ok":
        ay = grasp.get("auto_yaw") or {}
        print(f"  top#{grasp['grasp_index']} conf={grasp['confidence']:.3f} "
              f"raw_tilt={grasp['raw_tilt_deg']}° -> snapped={grasp['tilt_deg']}° "
              f"raw_tip={np.round(grasp['raw_tip_mm'], 1).tolist()} -> tip={np.round(grasp['tip_mm'], 1).tolist()} mm "
              f"tcp={np.round(grasp['xyz_mm'], 1).tolist()} mm "
              f"delta_yaw={ay.get('delta_yaw_deg')}° A7={ay.get('target_a7_deg')}°")
        for w in grasp.get("warnings", []):
            print(f"  [警告] {w}")
    else:
        print(f"  未生成可执行目标: {grasp.get('reason')} {grasp.get('detail', '')}")
    return 0 if grasp.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
