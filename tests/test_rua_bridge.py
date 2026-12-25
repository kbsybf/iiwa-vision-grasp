"""Offline unit tests for Windows-side Fast-RUA KUKA bridge (127.0.0.1:18500)."""
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import capture_rgbd_frame as cap_rgbd  # noqa: E402
import rua_bridge  # noqa: E402


def _make_synthetic_rgbd() -> bytes:
    h, w = 120, 160
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = 180
    depth = np.full((h, w), 850.0, dtype=np.float32)
    meta = {
        "source": "synthetic",
        "received_ns": 1798100000000000000,
        "depth_scale_mm": 1.0,
        "K_color": [[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]],
        "distortion": [0.0, 0.0, 0.0, 0.0],
        "K_depth": [[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]],
        "texture_to_depth_mm": np.eye(4).tolist(),
        "texture_to_world_mm": np.eye(4).tolist(),
    }
    return cap_rgbd.pack_rgbd_bytes(rgb, depth, meta)


class RuaBridgeTests(unittest.TestCase):
    def setUp(self):
        self.cell_cfg = rua_bridge._load_cell_config()
        self.rgbd = _make_synthetic_rgbd()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _start_server(self, allow_motion=False):
        ctrl = rua_bridge.RobotControllerAdapter(self.cell_cfg, connect_robot=False)
        cam = rua_bridge.CameraCaptureAdapter(mock_rgbd_bytes=self.rgbd)
        srv = rua_bridge.create_bridge_server("127.0.0.1", 0, ctrl, cam, allow_motion=allow_motion)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.addCleanup(ctrl.close)
        return f"http://127.0.0.1:{port}", ctrl

    def _req(self, url, payload=None, raw=False):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if data is not None else "GET")
        with self.opener.open(req, timeout=5.0) as resp:
            body = resp.read()
            return body if raw else json.loads(body.decode("utf-8"))

    def test_pack_rgbd_bytes_matches_version1_layout(self):
        header_line, payload = self.rgbd.split(b"\n", 1)
        meta = json.loads(header_line.decode("utf-8"))
        self.assertEqual(meta["version"], 1)
        self.assertEqual(meta["shape"], [120, 160])
        self.assertEqual(len(payload), 7 * 120 * 160)

    def test_read_only_health_snapshot_capture_and_preflight(self):
        base, _ = self._start_server(allow_motion=False)
        h = self._req(base + "/health")
        self.assertTrue(h["ok"])
        self.assertFalse(h["allow_motion"])
        self.assertTrue(h["camera_ready"])

        snap = self._req(base + "/snapshot")
        self.assertEqual(len(snap["tcp_xyzabc_mm_deg"]), 6)
        self.assertEqual(len(snap["joints_deg"]), 7)
        # SAFE 法兰 Z=571.4 mm，扣除 200.45 mm 夹爪杆长，指尖 TCP Z 约 371.0 mm
        self.assertAlmostEqual(snap["tcp_xyzabc_mm_deg"][2], 370.95, delta=0.5)
        self.assertAlmostEqual(snap["a7_deg"], 80.38, delta=0.01)

        raw = self._req(base + "/capture", raw=True)
        self.assertEqual(raw, self.rgbd)

        # 可达的竖直顶抓（转 +25° yaw -> A7=55.38°）
        ok_pre = self._req(base + "/preflight", {
            "dry_run": True,
            "target_xyzabc_mm_deg": [-290.0, 410.0, 260.0, -110.0, 0.0, 180.0],
            "gripper_percent": 100.0,
            "speed_mm_s": 50.0,
        })
        self.assertFalse(ok_pre["motion_executed"])
        self.assertTrue(ok_pre["ik_solved"])
        self.assertTrue(ok_pre["a7_ok"])
        self.assertAlmostEqual(ok_pre["delta_yaw_deg"], 25.0, delta=0.2)
        self.assertAlmostEqual(ok_pre["a7_solution_deg"], 55.38, delta=0.2)

        # 倾斜姿态（B=25°）被拒绝
        bad_tilt = self._req(base + "/preflight", {
            "dry_run": True,
            "target_xyzabc_mm_deg": [-290.0, 410.0, 260.0, -135.0, 25.0, 180.0],
        })
        self.assertFalse(bad_tilt["ik_solved"])
        self.assertFalse(bad_tilt["a7_ok"])
        self.assertIn("tilt", bad_tilt["reason"])

        # 只读模式下 /execute 必须 403 拒绝
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._req(base + "/execute", {
                "target_xyzabc_mm_deg": [-290.0, 410.0, 260.0, -135.0, 0.0, 180.0],
                "air_test_only": True,
            })
        self.assertEqual(ctx.exception.code, 403)

    def test_execute_enforces_air_floor_and_moves_in_mock_mode(self):
        base, _ = self._start_server(allow_motion=True)
        # air_test_only=True 地板 150 mm，Z=100 mm 必须返回 400
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._req(base + "/execute", {
                "target_xyzabc_mm_deg": [-295.0, 415.0, 100.0, -135.0, 0.0, 180.0],
                "air_test_only": True,
            })
        self.assertEqual(ctx.exception.code, 400)

        # 空中安全点（步长 < 250 mm，Z=260 mm >= 150 mm）应执行成功
        res = self._req(base + "/execute", {
            "target_xyzabc_mm_deg": [-295.0, 415.0, 260.0, -120.0, 0.0, 180.0],
            "gripper_percent": 50.0,
            "speed_mm_s": 60.0,
            "air_test_only": True,
        })
        self.assertTrue(res["motion_executed"])
        self.assertTrue(res["reached"])
        self.assertAlmostEqual(res["final_tcp_xyzabc_mm_deg"][2], 260.0, delta=0.5)
        self.assertAlmostEqual(res["gripper_percent"], 50.0, delta=0.1)

    def test_capture_env_sanitized_and_retries_transient_failure(self):
        import os
        from unittest import mock

        cam = rua_bridge.CameraCaptureAdapter(max_attempts=3, retry_delay_s=0.0, persistent=False)
        with mock.patch.dict(os.environ, {"PYTHONPATH": "bad_path", "VIRTUAL_ENV": "bad_venv"}):
            env, _ = cam._build_capture_env()
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("VIRTUAL_ENV", env)

        calls = {"n": 0}

        def fake_run(cmd, **kwargs):
            calls["n"] += 1
            out_path = Path(cmd[cmd.index("--out") + 1])
            if calls["n"] == 1:
                return mock.Mock(returncode=3221226505, stdout="", stderr="transient dll init")
            out_path.write_bytes(self.rgbd)
            return mock.Mock(returncode=0, stdout="OK", stderr="")

        with mock.patch.object(rua_bridge.subprocess, "run", side_effect=fake_run):
            data = cam.capture_bytes()
        self.assertEqual(calls["n"], 2)
        self.assertEqual(data, self.rgbd)

    def test_persistent_camera_worker_grabs_fresh_and_ignores_sdk_noise(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "fake_worker.py"
            stub.write_text(
                "import sys\n"
                "from pathlib import Path\n"
                "payload = Path(sys.argv[0]).with_name('payload.rgbd').read_bytes()\n"
                "print('[sdk-debug] noisy init line', flush=True)\n"
                "print('RUA_CAP_READY', flush=True)\n"
                "for line in sys.stdin:\n"
                "    s = line.strip()\n"
                "    if s == 'QUIT':\n"
                "        break\n"
                "    if s.startswith('GRAB '):\n"
                "        out = Path(s[5:].strip())\n"
                "        out.write_bytes(payload)\n"
                "        print('[sdk-debug] frame ok', flush=True)\n"
                "        print(f'RUA_CAP_OK {len(payload)}', flush=True)\n",
                encoding="utf-8",
            )
            stub.with_name("payload.rgbd").write_bytes(self.rgbd)
            cam = rua_bridge.CameraCaptureAdapter(
                robotvision_py=Path(sys.executable),
                capture_script=stub,
                persistent=True,
                grab_timeout_s=5.0,
            )
            self.addCleanup(cam.close)
            b1 = cam.capture_bytes()
            pid1 = cam._proc.pid
            b2 = cam.capture_bytes()
            pid2 = cam._proc.pid
            self.assertEqual(b1, self.rgbd)
            self.assertEqual(b2, self.rgbd)
            self.assertEqual(pid1, pid2)
            cam.close()
            self.assertIsNone(cam._proc)

    def test_capture_optional_gzip_and_a7_speed_caps(self):
        import gzip
        base, _ = self._start_server(allow_motion=False)
        h = self._req(base + "/health")
        self.assertAlmostEqual(h["a7_speed_rel"], rua_bridge.A7_ALIGN_SPEED_REL)
        self.assertAlmostEqual(h["a7_max_step_deg"], rua_bridge.A7_ALIGN_MAX_STEP_DEG)

        req = urllib.request.Request(base + "/capture", headers={"Accept-Encoding": "gzip"})
        with self.opener.open(req, timeout=5.0) as resp:
            self.assertEqual(resp.headers.get("Content-Encoding"), "gzip")
            raw = gzip.decompress(resp.read())
        self.assertEqual(raw, self.rgbd)

        with self.assertRaises(ValueError):
            rua_bridge.RobotControllerAdapter(self.cell_cfg, connect_robot=False, a7_speed_rel=0.5)
        with self.assertRaises(ValueError):
            rua_bridge.RobotControllerAdapter(self.cell_cfg, connect_robot=False, a7_max_step_deg=50.0)
        with self.assertRaises(ValueError):
            rua_bridge.grasp_run.home_to_joints(None, rua_bridge.SAFE_JOINTS_DEG, speed_rel=0.5)

    def test_home_requires_allow_motion_and_returns_safe_pose(self):
        ro_base, _ = self._start_server(allow_motion=False)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._req(ro_base + "/home", {})
        self.assertEqual(ctx.exception.code, 403)

        base, ctrl = self._start_server(allow_motion=True)
        ctrl._mock_state["joints_deg"] = [100.0, 10.0, 20.0, -95.0, 0.0, 50.0, 90.0]
        res = self._req(base + "/home", {"gripper_percent": 100.0})
        self.assertTrue(res["motion_executed"])
        self.assertTrue(res["reached"])
        self.assertEqual(res["joints_deg"], [round(v, 3) for v in rua_bridge.SAFE_JOINTS_DEG])
        self.assertAlmostEqual(res["gripper_percent"], 100.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
