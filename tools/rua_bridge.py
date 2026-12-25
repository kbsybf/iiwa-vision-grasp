"""Windows 侧 Fast-RUA KUKA iiwa 14 + FM851-E2 + AG-95 桥接服务（仅监听 127.0.0.1:18500）。

配合 SSH 反向隧道暴露给云端 PRO6000 的 rua_harness.real.kuka.bridge.KukaBridgeClient：
    ssh -N -R 18500:127.0.0.1:18500 yhwang@10.20.246.53

默认只读模式（allow_motion=False，/execute 一律返回 HTTP 403）：
    .venv\\Scripts\\python.exe tools\\rua_bridge.py --port 18500

协议端点（与 PRO6000 real/kuka/bridge.py 严格一致）：
    GET  /health     -> 桥接与硬件状态
    GET  /snapshot   -> 实时 TCP（指尖口径 mm/deg）、关节角（deg）、夹爪开度（%）、空闲/故障标志
    GET  /capture    -> 实时图漾 FM851-E2 version=1 .rgbd 二进制流（application/octet-stream）
    POST /preflight  -> 只读 7-DOF 可达性 + 竖直倾角 + A7 余量检查（永远 motion_executed=false）
    POST /execute    -> 仅在 --allow-motion 时开放的受限笛卡尔/夹爪执行（强制 air_test_only 地板）
    POST /home       -> 仅在 --allow-motion 时开放的关节空间分步回参考点（默认竖直 SAFE 构型）
"""
from __future__ import annotations

import argparse
import gzip
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIBIIWA_DIR = ROOT / "Code" / "robot" / "libiiwa"
for p in (str(ROOT), str(LIBIIWA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from grasp.pose import (euler_zyx, pose_from_xyz_abc, tcp_from_tip,  # noqa: E402
                        tilt_from_vertical_deg, tip_from_tcp, validate_rigid)
import grasp_run  # noqa: E402
import statecheck  # noqa: E402

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18500
ROBOTVISION_ROOT = Path(r"D:\RobotVison\RobotVison")
ROBOTVISION_PY = ROBOTVISION_ROOT / ".venv" / "Scripts" / "python.exe"
CAPTURE_SCRIPT = ROOT / "tools" / "capture_rgbd_frame.py"
DEFAULT_CONFIG_PATH = ROOT / "examples" / "demo_config.json"

SAFE_JOINTS_DEG = [125.38, 16.67, 0.0, -82.68, 0.0, 80.64, 80.38]
SAFE_FLANGE_XYZ_MM = [-298.3, 420.0, 571.4]
IIWA14_SHOULDER_MM = np.array([0.0, 0.0, 360.0], dtype=float)
IIWA14_MIN_REACH_MM = 150.0
IIWA14_MAX_REACH_MM = 780.0
X_BOUNDS_MM = (-600.0, 600.0)
Y_BOUNDS_MM = (100.0, 750.0)
MIN_TIP_Z_MM = 10.0
AIR_FLOOR_MM = 150.0
MAX_STEP_MM = 250.0
MAX_SPEED_MM_S = 80.0
MAX_TILT_DEG = 5.0
MAX_ABS_A7_DEG = 165.0
# 纯 A7 原地转腕（A1-A6 不动）安全提速：默认 20% 关节速度（约 27°/s）、30°/步（低于 47° 柜侧拒接阈值）
A7_ALIGN_SPEED_REL = 0.20
A7_ALIGN_MAX_SPEED_REL = 0.30
A7_ALIGN_MAX_STEP_DEG = 30.0
A7_ALIGN_MAX_STEP_CAP_DEG = 35.0
A7_ALIGN_POLL_S = 0.05


def _load_cell_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    t_grasp_tcp = validate_rigid(cfg["T_grasp_tcp"], "T_grasp_tcp")
    tool_abc_rad = [float(v) for v in cfg["tool_abc_rad"]]
    return {
        "T_grasp_tcp": t_grasp_tcp,
        "tool_abc_rad": tool_abc_rad,
        "raw": cfg,
    }


def flange_to_tip_xyzabc_mm_deg(flange_xyz_mm, flange_abc_rad, t_grasp_tcp) -> list[float]:
    t_flange = pose_from_xyz_abc(flange_xyz_mm, flange_abc_rad)
    tip_mm = tip_from_tcp(t_flange, t_grasp_tcp)
    abc_deg = [math.degrees(float(a)) for a in flange_abc_rad]
    return [float(tip_mm[0]), float(tip_mm[1]), float(tip_mm[2]), abc_deg[0], abc_deg[1], abc_deg[2]]


def tip_to_flange_xyzabc_mm_rad(tip_xyzabc_mm_deg, t_grasp_tcp):
    arr = np.asarray(tip_xyzabc_mm_deg, dtype=float)
    if arr.shape != (6,) or not np.isfinite(arr).all():
        raise ValueError("target_xyzabc_mm_deg must be 6 finite numbers [x,y,z,a,b,c]")
    tip_mm = arr[:3]
    abc_rad = np.radians(arr[3:6])
    t_flange = tcp_from_tip(tip_mm, abc_rad, t_grasp_tcp)
    return t_flange[:3, 3], euler_zyx(t_flange[:3, :3])


class RobotControllerAdapter:
    """Thread-safe wrapper around LibIiwa + AG-95 (or mock state for offline/camera-only checks)."""

    def __init__(self, cell_cfg: dict[str, Any], *, connect_robot: bool = True,
                 mock_state: dict[str, Any] | None = None,
                 a7_speed_rel: float = A7_ALIGN_SPEED_REL,
                 a7_max_step_deg: float = A7_ALIGN_MAX_STEP_DEG):
        if not math.isfinite(a7_speed_rel) or not (0.0 < float(a7_speed_rel) <= A7_ALIGN_MAX_SPEED_REL):
            raise ValueError(f"a7_speed_rel={a7_speed_rel} out of (0, {A7_ALIGN_MAX_SPEED_REL}]")
        if not math.isfinite(a7_max_step_deg) or not (1.0 <= float(a7_max_step_deg) <= A7_ALIGN_MAX_STEP_CAP_DEG):
            raise ValueError(f"a7_max_step_deg={a7_max_step_deg} out of [1.0, {A7_ALIGN_MAX_STEP_CAP_DEG}]")
        self.t_grasp_tcp = cell_cfg["T_grasp_tcp"]
        self.tool_abc_rad = cell_cfg["tool_abc_rad"]
        self.a7_speed_rel = float(a7_speed_rel)
        self.a7_max_step_deg = float(a7_max_step_deg)
        self._lock = threading.RLock()
        self._robot = None
        self._connected = False
        self._connect_error: str | None = None
        self._last_state: dict[str, Any] | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._mock_mode = not connect_robot
        if mock_state is not None:
            self._mock_state = dict(mock_state)
        else:
            self._mock_state = {
                "flange_xyz_mm": list(SAFE_FLANGE_XYZ_MM),
                "flange_abc_rad": list(self.tool_abc_rad),
                "joints_deg": list(SAFE_JOINTS_DEG),
                "gripper_percent": 100.0,
                "controlling": False,
                "fault": None,
            }
        if connect_robot:
            self._thread = threading.Thread(target=self._robot_loop, name="iiwa-bridge", daemon=True)
            self._thread.start()

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def mode(self) -> str:
        return "mock" if self._mock_mode else ("live" if self.connected else "waiting_robot")

    def _robot_loop(self):
        import comm_guard
        from libiiwa import LibIiwa
        from netcfg import DOUBLE_PRECISION, PC_IP, PC_PORT

        while not self._stop_event.is_set():
            try:
                # 在单一后台线程直接阻塞等待回连，绝不把 accept() 抛弃成僵尸线程。
                robot = LibIiwa(ip=PC_IP, port=PC_PORT, double_precision=DOUBLE_PRECISION)
                robot._communication.set_timeout(10.0)
                comm_guard.install_exact_framing(robot)
                with self._lock:
                    self._robot = robot
                    self._connected = True
                    self._connect_error = None
                print("[rua-bridge] KUKA LibIiwa 已连接，开始 0.5 s 心跳保活", flush=True)
                consecutive_timeouts = 0
                while not self._stop_event.is_set():
                    try:
                        with self._lock:
                            if self._robot is None:
                                break
                            st = self._robot.get_state(refresh=True)
                            self._last_state = st
                        consecutive_timeouts = 0
                    except TimeoutError as terr:
                        consecutive_timeouts += 1
                        print(f"[rua-bridge] 心跳超时 ({consecutive_timeouts}/2): {terr}", flush=True)
                        if consecutive_timeouts >= 2:
                            raise
                    time.sleep(0.5)
            except Exception as err:
                print(f"[rua-bridge] LibIiwa 连接断开: {err}", flush=True)
                with self._lock:
                    self._connect_error = str(err)
                    self._connected = False
                    if self._robot is not None:
                        try:
                            self._robot.shutdown()
                        except Exception:
                            pass
                        self._robot = None
                time.sleep(1.0)

    def _read_gripper_percent(self) -> tuple[float, bool]:
        if self._mock_mode:
            return float(self._mock_state["gripper_percent"]), True
        try:
            return float(grasp_run.opening_percent()), True
        except Exception:
            return float(self._mock_state.get("gripper_percent", 100.0)), False

    def gripper_ready(self) -> bool:
        _, ok = self._read_gripper_percent()
        return ok

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if not self._mock_mode and self._robot is not None:
                st = self._robot.get_state(refresh=True)
                self._last_state = st
                probs = statecheck.problems(st)
                flange_xyz_mm = (np.asarray(st["cartesian_position"], dtype=float) * 1000.0).tolist()
                flange_abc_rad = [float(v) for v in st["cartesian_orientation"]]
                joints_deg = [math.degrees(float(v)) for v in st["joint_position"]]
                err_name = getattr(st["last_error"], "name", str(st["last_error"]))
                fault = None
                if probs:
                    fault = "; ".join(probs)
                elif err_name != "NO_ERROR":
                    fault = err_name
                elif not st["is_ready_to_move"]:
                    fault = "not_ready_to_move"
                controlling = bool(st["has_active_motion"])
            elif not self._mock_mode:
                raise RuntimeError(
                    "KUKA LibIiwa 尚未回连（请在 smartPAD 启动 LibIiwa，或以 --no-robot 只读模拟模式启动）"
                    + (f"；上次错误: {self._connect_error}" if self._connect_error else "")
                )
            else:
                flange_xyz_mm = list(self._mock_state["flange_xyz_mm"])
                flange_abc_rad = list(self._mock_state["flange_abc_rad"])
                joints_deg = list(self._mock_state["joints_deg"])
                controlling = bool(self._mock_state["controlling"])
                fault = self._mock_state["fault"]

        tcp_xyzabc = flange_to_tip_xyzabc_mm_deg(flange_xyz_mm, flange_abc_rad, self.t_grasp_tcp)
        flange_xyzabc = [
            float(flange_xyz_mm[0]), float(flange_xyz_mm[1]), float(flange_xyz_mm[2]),
            math.degrees(flange_abc_rad[0]), math.degrees(flange_abc_rad[1]), math.degrees(flange_abc_rad[2]),
        ]
        grip_pct, grip_ok = self._read_gripper_percent()
        return {
            "tcp_xyzabc_mm_deg": [round(v, 3) for v in tcp_xyzabc],
            "flange_xyzabc_mm_deg": [round(v, 3) for v in flange_xyzabc],
            "joints_deg": [round(v, 3) for v in joints_deg],
            "a7_deg": round(float(joints_deg[6]), 3),
            "gripper_percent": round(float(grip_pct), 2),
            "gripper_ready": grip_ok,
            "controlling": controlling,
            "fault": fault,
            "timestamp_ns": time.time_ns(),
        }

    def preflight(self, payload: dict[str, Any]) -> dict[str, Any]:
        """只读 IK / 可达性 / 竖直倾角 / A7 余量检查；永不动臂。"""
        target = payload.get("target_xyzabc_mm_deg")
        if target is None:
            raise ValueError("Missing target_xyzabc_mm_deg")
        flange_mm, abc_rad = tip_to_flange_xyzabc_mm_rad(target, self.t_grasp_tcp)
        tip_mm = np.asarray(target[:3], dtype=float)
        speed = float(payload.get("speed_mm_s", 50.0))
        grip = payload.get("gripper_percent")

        reasons = []
        if not math.isfinite(speed) or speed <= 0 or speed > 120.0:
            reasons.append(f"speed_mm_s={speed} out of (0, 120]")
        if grip is not None:
            gval = float(grip)
            if not math.isfinite(gval) or not (0.0 <= gval <= 100.0):
                reasons.append(f"gripper_percent={gval} out of [0, 100]")
        if not (X_BOUNDS_MM[0] <= tip_mm[0] <= X_BOUNDS_MM[1]):
            reasons.append(f"tip X={tip_mm[0]:.1f} outside {X_BOUNDS_MM}")
        if not (Y_BOUNDS_MM[0] <= tip_mm[1] <= Y_BOUNDS_MM[1]):
            reasons.append(f"tip Y={tip_mm[1]:.1f} outside {Y_BOUNDS_MM}")
        if tip_mm[2] < MIN_TIP_Z_MM:
            reasons.append(f"tip Z={tip_mm[2]:.1f} < {MIN_TIP_Z_MM} mm")

        reach_mm = float(np.linalg.norm(flange_mm - IIWA14_SHOULDER_MM))
        ik_solved = (IIWA14_MIN_REACH_MM <= reach_mm <= IIWA14_MAX_REACH_MM)
        if not ik_solved:
            reasons.append(f"flange reach={reach_mm:.1f} mm outside [{IIWA14_MIN_REACH_MM}, {IIWA14_MAX_REACH_MM}]")

        tilt_deg = tilt_from_vertical_deg(abc_rad)
        if tilt_deg > MAX_TILT_DEG:
            ik_solved = False
            reasons.append(f"tilt={tilt_deg:.1f} deg > {MAX_TILT_DEG} deg (vertical top-down only)")

        snap = self.snapshot()
        cur_state_for_a7 = {
            "joint_position": np.radians(snap["joints_deg"]),
            "cartesian_orientation": np.radians(snap["flange_xyzabc_mm_deg"][3:6]),
        }
        a7_ok = False
        a7_solution_deg = None
        delta_yaw_deg = None
        if tilt_deg <= MAX_TILT_DEG:
            try:
                info = grasp_run.plan_a7_alignment(cur_state_for_a7, abc_rad, max_tilt_deg=MAX_TILT_DEG)
                a7_solution_deg = round(float(info["target_a7_deg"]), 3)
                delta_yaw_deg = round(float(info["delta_yaw_deg"]), 3)
                if abs(a7_solution_deg) <= MAX_ABS_A7_DEG:
                    a7_ok = True
                else:
                    reasons.append(f"a7_solution={a7_solution_deg:.1f} deg exceeds +/-{MAX_ABS_A7_DEG} deg")
            except ValueError as err:
                reasons.append(str(err))

        ik_ok = bool(ik_solved and not reasons)
        return {
            "motion_executed": False,
            "ik_solved": ik_ok,
            "a7_ok": bool(a7_ok and ik_ok),
            "a7_solution_deg": a7_solution_deg,
            "delta_yaw_deg": delta_yaw_deg,
            "reach_mm": round(reach_mm, 2),
            "tilt_deg": round(tilt_deg, 2),
            "target_flange_xyzabc_mm_deg": [
                round(float(flange_mm[0]), 2), round(float(flange_mm[1]), 2), round(float(flange_mm[2]), 2),
                round(math.degrees(abc_rad[0]), 3), round(math.degrees(abc_rad[1]), 3), round(math.degrees(abc_rad[2]), 3),
            ],
            "reason": "ok" if not reasons else "; ".join(reasons),
        }

    def execute(self, payload: dict[str, Any], *, allow_motion: bool) -> dict[str, Any]:
        if not allow_motion:
            raise PermissionError("Windows bridge is in read-only mode (start with --allow-motion to enable /execute)")
        pre = self.preflight(payload)
        if not (pre["ik_solved"] and pre["a7_ok"]):
            raise ValueError(f"Preflight rejected: {pre['reason']}")

        target = [float(v) for v in payload["target_xyzabc_mm_deg"]]
        air_test_only = bool(payload.get("air_test_only", True))
        floor_z = AIR_FLOOR_MM if air_test_only else MIN_TIP_Z_MM
        if target[2] < floor_z:
            raise ValueError(f"tip Z={target[2]:.1f} mm < floor {floor_z:.1f} mm (air_test_only={air_test_only})")

        snap = self.snapshot()
        if snap["controlling"] or snap["fault"]:
            raise RuntimeError(f"Robot not idle/healthy: controlling={snap['controlling']} fault={snap['fault']}")
        step_mm = float(np.linalg.norm(np.asarray(target[:3]) - np.asarray(snap["tcp_xyzabc_mm_deg"][:3])))
        if step_mm > MAX_STEP_MM:
            raise ValueError(f"Cartesian step {step_mm:.1f} mm > max_step_mm={MAX_STEP_MM}")

        speed_mm_s = min(float(payload.get("speed_mm_s", 50.0)), MAX_SPEED_MM_S)
        grip = payload.get("gripper_percent")
        flange_mm, abc_rad = tip_to_flange_xyzabc_mm_rad(target, self.t_grasp_tcp)

        if self._mock_mode:
            self._mock_state["flange_xyz_mm"] = flange_mm.tolist()
            self._mock_state["flange_abc_rad"] = list(abc_rad)
            if pre["a7_solution_deg"] is not None:
                self._mock_state["joints_deg"][6] = float(pre["a7_solution_deg"])
            if grip is not None:
                self._mock_state["gripper_percent"] = float(grip)
            final = self.snapshot()
            return {
                "motion_executed": True,
                "reached": True,
                "final_tcp_xyzabc_mm_deg": final["tcp_xyzabc_mm_deg"],
                "gripper_percent": final["gripper_percent"],
                "air_test_only": air_test_only,
            }

        with self._lock:
            if self._robot is None:
                raise RuntimeError("KUKA LibIiwa 未连接")
            from libiiwa import ControlInterface, ControlMode, ExecutionType, MotionType
            import move_z_close_libiiwa as mz

            robot = self._robot
            mz.require_accepted(robot.set_tool(0), "选择 Gripper")
            mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
            mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
            mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
            if pre["delta_yaw_deg"] is not None and abs(pre["delta_yaw_deg"]) > 0.5:
                grasp_run.align_a7_to_plan(
                    robot, abc_rad,
                    max_step_deg=self.a7_max_step_deg,
                    speed_rel=self.a7_speed_rel,
                    poll_s=A7_ALIGN_POLL_S,
                )
            if step_mm >= 0.3:
                mz.require_accepted(robot.set_motion_type(MotionType.MOTION_TYPE_LIN), "LIN")
                mz.require_accepted(robot.set_desired_cartesian_velocity(speed_mm_s / 1000.0), "设置速度")
                target_m = flange_mm / 1000.0
                timeout_s = max(20.0, step_mm / max(speed_mm_s, 1.0) * 2.5 + 15.0)
                mz.require_accepted(robot.command_cartesian_pose(target_m, abc_rad), "下发笛卡尔位姿")
                grasp_run.wait_until(robot, target_m, abc_rad, timeout_s)
            if grip is not None:
                grasp_run.move_gripper(int(round(float(grip))))

        final = self.snapshot()
        return {
            "motion_executed": True,
            "reached": True,
            "final_tcp_xyzabc_mm_deg": final["tcp_xyzabc_mm_deg"],
            "gripper_percent": final["gripper_percent"],
            "air_test_only": air_test_only,
        }

    def home(self, payload: dict[str, Any] | None = None, *, allow_motion: bool) -> dict[str, Any]:
        if not allow_motion:
            raise PermissionError("Windows bridge is in read-only mode (start with --allow-motion to enable /home)")
        req = payload or {}
        joints_deg = [float(v) for v in req.get("joints_deg", SAFE_JOINTS_DEG)]
        if len(joints_deg) != 7 or not all(math.isfinite(v) for v in joints_deg):
            raise ValueError("joints_deg must be 7 finite numbers (deg)")
        max_step_deg = float(req.get("max_step_deg", grasp_run.HOME_MAX_STEP_DEG))
        if not math.isfinite(max_step_deg) or not (0.5 <= max_step_deg <= 15.0):
            raise ValueError(f"max_step_deg={max_step_deg} out of [0.5, 15.0]")
        grip = req.get("gripper_percent")
        if grip is not None:
            gval = float(grip)
            if not math.isfinite(gval) or not (0.0 <= gval <= 100.0):
                raise ValueError(f"gripper_percent={gval} out of [0, 100]")

        snap = self.snapshot()
        if snap["controlling"] or snap["fault"]:
            raise RuntimeError(f"Robot not idle/healthy: controlling={snap['controlling']} fault={snap['fault']}")

        if self._mock_mode:
            self._mock_state["joints_deg"] = list(joints_deg)
            if joints_deg == list(SAFE_JOINTS_DEG):
                self._mock_state["flange_xyz_mm"] = list(SAFE_FLANGE_XYZ_MM)
                self._mock_state["flange_abc_rad"] = list(self.tool_abc_rad)
            if grip is not None:
                self._mock_state["gripper_percent"] = float(grip)
            final = self.snapshot()
            return {
                "motion_executed": True,
                "reached": True,
                "joints_deg": final["joints_deg"],
                "final_tcp_xyzabc_mm_deg": final["tcp_xyzabc_mm_deg"],
                "gripper_percent": final["gripper_percent"],
            }

        with self._lock:
            if self._robot is None:
                raise RuntimeError("KUKA LibIiwa 未连接")
            from libiiwa import ControlInterface, ControlMode, ExecutionType
            import move_z_close_libiiwa as mz

            robot = self._robot
            mz.require_accepted(robot.set_tool(0), "选择 Gripper")
            mz.require_accepted(robot.set_control_interface(ControlInterface.CONTROL_INTERFACE_STANDARD), "标准接口")
            mz.require_accepted(robot.set_control_mode(ControlMode.CONTROL_MODE_POSITION), "位置控制")
            mz.require_accepted(robot.set_execution_type(ExecutionType.EXECUTION_TYPE_ASYNCHRONOUS), "异步执行")
            grasp_run.home_to_joints(robot, joints_deg, max_step_deg=max_step_deg)
            if grip is not None:
                grasp_run.move_gripper(int(round(float(grip))))

        final = self.snapshot()
        return {
            "motion_executed": True,
            "reached": True,
            "joints_deg": final["joints_deg"],
            "final_tcp_xyzabc_mm_deg": final["tcp_xyzabc_mm_deg"],
            "gripper_percent": final["gripper_percent"],
        }

    def close(self):
        self._stop_event.set()
        with self._lock:
            if self._robot is not None:
                try:
                    self._robot.shutdown()
                except Exception:
                    pass
                self._robot = None


class CameraCaptureAdapter:
    """Manages tools/capture_rgbd_frame.py under RobotVison .venv (persistent worker or one-shot)."""

    def __init__(self, *, mock_rgbd_bytes: bytes | None = None,
                 robotvision_py: Path = ROBOTVISION_PY,
                 capture_script: Path = CAPTURE_SCRIPT,
                 max_attempts: int = 3,
                 retry_delay_s: float = 0.8,
                 persistent: bool = True,
                 grab_timeout_s: float = 15.0):
        self._mock_rgbd_bytes = mock_rgbd_bytes
        self._py = Path(robotvision_py)
        self._script = Path(capture_script)
        self._max_attempts = max(1, int(max_attempts))
        self._retry_delay_s = max(0.0, float(retry_delay_s))
        self._persistent = bool(persistent)
        self._grab_timeout_s = float(grab_timeout_s)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._line_q: queue.Queue[str | None] | None = None
        self._reader_thread: threading.Thread | None = None

    @property
    def persistent(self) -> bool:
        return self._persistent

    @property
    def ready(self) -> bool:
        if self._mock_rgbd_bytes is not None:
            return True
        return self._py.exists() and self._script.exists()

    def _build_capture_env(self) -> tuple[dict[str, str], str | None]:
        env = os.environ.copy()
        for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT"):
            env.pop(key, None)
        venv_dir = self._py.parent.parent
        vcamera_dir = venv_dir / "Lib" / "site-packages" / "vcamera"
        prepend = [str(p) for p in (vcamera_dir, self._py.parent) if p.exists()]
        if prepend:
            cur_path = env.get("PATH", "")
            existing = [p for p in cur_path.split(os.pathsep) if p]
            merged = prepend + [p for p in existing if p not in prepend]
            env["PATH"] = os.pathsep.join(merged)
        cwd = str(ROBOTVISION_ROOT) if ROBOTVISION_ROOT.exists() else None
        return env, cwd

    def _stop_worker_locked(self):
        proc = self._proc
        self._proc = None
        self._line_q = None
        self._reader_thread = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def _start_worker_locked(self):
        self._stop_worker_locked()
        env, cwd = self._build_capture_env()
        proc = subprocess.Popen(
            [str(self._py), "-u", str(self._script), "--worker",
             "--timeout-s", str(max(5.0, self._grab_timeout_s - 2.0))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            cwd=cwd,
        )
        line_q: queue.Queue[str | None] = queue.Queue()

        def _pump():
            try:
                assert proc.stdout is not None
                for raw in proc.stdout:
                    line_q.put(raw.rstrip("\r\n"))
            finally:
                line_q.put(None)

        reader = threading.Thread(target=_pump, name="camera-worker-stdout", daemon=True)
        reader.start()
        self._proc = proc
        self._line_q = line_q
        self._reader_thread = reader

        deadline = time.monotonic() + 25.0
        tail: list[str] = []
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self._stop_worker_locked()
                raise RuntimeError("图漾常驻 worker 启动超时" + (f": {' | '.join(tail[-5:])}" if tail else ""))
            try:
                line = line_q.get(timeout=rem)
            except queue.Empty:
                self._stop_worker_locked()
                raise RuntimeError("图漾常驻 worker 启动超时")
            if line is None:
                rc = proc.poll()
                self._stop_worker_locked()
                raise RuntimeError(f"图漾常驻 worker 提前退出 (exit={rc}): {' | '.join(tail[-5:])}")
            if line == "RUA_CAP_READY":
                print("[rua-bridge] 图漾 FM851-E2 常驻采帧 worker 已就绪", flush=True)
                return
            tail.append(line)

    def warmup(self):
        if self._mock_rgbd_bytes is not None or not self._persistent or not self.ready:
            return
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                try:
                    self._start_worker_locked()
                except Exception as err:
                    print(f"[rua-bridge] 图漾常驻 worker 预热失败（首次 /capture 时将重试）: {err}", flush=True)

    def _capture_via_worker_locked(self) -> bytes:
        if self._proc is None or self._proc.poll() is not None or self._line_q is None:
            self._start_worker_locked()
        assert self._proc is not None and self._proc.stdin is not None and self._line_q is not None
        # Drain any stale SDK debug lines
        while not self._line_q.empty():
            try:
                self._line_q.get_nowait()
            except queue.Empty:
                break
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "frame.rgbd"
            self._proc.stdin.write(f"GRAB {out_path}\n")
            self._proc.stdin.flush()
            deadline = time.monotonic() + self._grab_timeout_s
            tail: list[str] = []
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self._stop_worker_locked()
                    raise RuntimeError(f"图漾常驻采帧超时 ({self._grab_timeout_s:.1f} s)")
                try:
                    line = self._line_q.get(timeout=rem)
                except queue.Empty:
                    self._stop_worker_locked()
                    raise RuntimeError(f"图漾常驻采帧超时 ({self._grab_timeout_s:.1f} s)")
                if line is None:
                    rc = self._proc.poll()
                    self._stop_worker_locked()
                    raise RuntimeError(f"图漾常驻 worker 异常退出 (exit={rc}): {' | '.join(tail[-5:])}")
                if line.startswith("RUA_CAP_OK "):
                    if not out_path.exists():
                        raise RuntimeError("图漾常驻 worker 返回 OK 但输出文件缺失")
                    return out_path.read_bytes()
                if line.startswith("RUA_CAP_ERR "):
                    raise RuntimeError(f"图漾常驻采帧失败: {line[12:].strip()}")
                tail.append(line)

    def _capture_one_shot_locked(self) -> bytes:
        env, cwd = self._build_capture_env()
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "frame.rgbd"
            proc = subprocess.run(
                [str(self._py), str(self._script), "--out", str(out_path)],
                capture_output=True, text=True, timeout=25.0, check=False,
                env=env, cwd=cwd,
            )
            if proc.returncode == 0 and out_path.exists():
                return out_path.read_bytes()
            detail = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"图漾采帧失败 (exit={proc.returncode}): {detail}")

    def capture_bytes(self) -> bytes:
        if self._mock_rgbd_bytes is not None:
            return self._mock_rgbd_bytes
        if not self.ready:
            raise RuntimeError(f"相机采集依赖缺失: {self._py} 或 {self._script}")
        last_err: str = ""
        with self._lock:
            for attempt in range(1, self._max_attempts + 1):
                try:
                    if self._persistent:
                        return self._capture_via_worker_locked()
                    return self._capture_one_shot_locked()
                except Exception as err:
                    last_err = str(err)
                    if self._persistent:
                        self._stop_worker_locked()
                    if attempt < self._max_attempts:
                        print(f"[rua-bridge] /capture 第 {attempt}/{self._max_attempts} 次失败，重试中: {last_err}",
                              flush=True)
                        time.sleep(self._retry_delay_s)
            raise RuntimeError(last_err)

    def close(self):
        with self._lock:
            self._stop_worker_locked()


def create_bridge_server(host: str, port: int, controller: RobotControllerAdapter,
                         camera: CameraCaptureAdapter, *, allow_motion: bool = False) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[rua-bridge] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, status: int, obj: dict[str, Any]):
            body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self, *, allow_empty: bool = False) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length == 0 and allow_empty:
                return {}
            if length <= 0 or length > 2 * 1024 * 1024:
                raise ValueError(f"Invalid Content-Length: {length}")
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            try:
                if path == "/health":
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "mode": controller.mode if allow_motion else f"read_only({controller.mode})",
                        "robot_model": "KUKA iiwa 14 R820",
                        "robot_connected": controller.connected or controller._mock_mode,
                        "camera_ready": camera.ready,
                        "camera_persistent": camera.persistent,
                        "gripper_ready": controller.gripper_ready(),
                        "allow_motion": bool(allow_motion),
                        "a7_speed_rel": controller.a7_speed_rel,
                        "a7_max_step_deg": controller.a7_max_step_deg,
                    })
                elif path == "/snapshot":
                    self._send_json(HTTPStatus.OK, controller.snapshot())
                elif path == "/capture":
                    raw = camera.capture_bytes()
                    accept_enc = self.headers.get("Accept-Encoding", "").lower()
                    if "gzip" in accept_enc:
                        body = gzip.compress(raw, compresslevel=1)
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Encoding", "gzip")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    else:
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})
            except Exception as err:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(err)})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                if path == "/preflight":
                    req = self._read_json()
                    self._send_json(HTTPStatus.OK, controller.preflight(req))
                elif path == "/execute":
                    req = self._read_json()
                    res = controller.execute(req, allow_motion=allow_motion)
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/home":
                    req = self._read_json(allow_empty=True)
                    res = controller.home(req, allow_motion=allow_motion)
                    self._send_json(HTTPStatus.OK, res)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})
            except PermissionError as err:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(err), "motion_executed": False})
            except (ValueError, KeyError, json.JSONDecodeError) as err:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(err), "motion_executed": False})
            except Exception as err:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(err), "motion_executed": False})

    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--allow-motion", action="store_true",
                    help="解锁 /execute 真机运动（默认关闭，仅只读/preflight）")
    ap.add_argument("--no-robot", action="store_true",
                    help="不监听 LibIiwa，用竖直 SAFE 静态快照配合真实相机做只读联调")
    ap.add_argument("--one-shot-camera", action="store_true",
                    help="禁用常驻图漾采帧 worker，回退每次新起子进程采帧")
    ap.add_argument("--no-warmup", action="store_true",
                    help="启动时不预先预热常驻相机 worker（改为首次 /capture 懒加载）")
    ap.add_argument("--a7-speed-rel", type=float, default=A7_ALIGN_SPEED_REL,
                    help=f"纯 A7 转腕关节相对速度 (0, {A7_ALIGN_MAX_SPEED_REL}]，默认 {A7_ALIGN_SPEED_REL}")
    ap.add_argument("--a7-max-step-deg", type=float, default=A7_ALIGN_MAX_STEP_DEG,
                    help=f"纯 A7 转腕单步最大角度 [1, {A7_ALIGN_MAX_STEP_CAP_DEG}]°，默认 {A7_ALIGN_MAX_STEP_DEG}")
    args = ap.parse_args(argv)

    if args.host not in ("127.0.0.1", "localhost"):
        ap.error("出于安全考虑仅允许绑定 127.0.0.1，请使用 ssh -R 转发到云端")

    cell_cfg = _load_cell_config(args.config)
    controller = RobotControllerAdapter(
        cell_cfg,
        connect_robot=not args.no_robot,
        a7_speed_rel=args.a7_speed_rel,
        a7_max_step_deg=args.a7_max_step_deg,
    )
    camera = CameraCaptureAdapter(persistent=not args.one_shot_camera)
    if camera.persistent and not args.no_warmup:
        threading.Thread(target=camera.warmup, name="camera-warmup", daemon=True).start()
    server = create_bridge_server(args.host, args.port, controller, camera, allow_motion=args.allow_motion)
    print(f"Windows KUKA RUA Bridge listening on http://{args.host}:{args.port} "
          f"(allow_motion={args.allow_motion}, robot={'mock-safe' if args.no_robot else 'live-libiiwa'}, "
          f"camera_ready={camera.ready}, camera_persistent={camera.persistent}, "
          f"a7_speed_rel={controller.a7_speed_rel}, a7_max_step_deg={controller.a7_max_step_deg})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        camera.close()
        controller.close()


if __name__ == "__main__":
    main()
