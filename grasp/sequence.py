"""Multi-segment grasp sequence as data. Millimetres, no robot connection."""
import numpy as np

from grasp.pose import euler_zyx, translate, validate_rigid

# Pre-grasp clearance band from the implementation plan.
PRE_GRASP_BAND_MM = (80.0, 150.0)

DEFAULTS = {
    "pre_grasp_mm": 100.0,
    "lift_mm": 60.0,
    "descend_mm_s": 5.0,
    "transfer_mm_s": 50.0,
    "close_percent": 0,
    "open_percent": 100,
    "transfer_motion": "lin",
    "approach_mode": "tool_z",
    "gripper_settle_s": 3.0,
    # 采图 → 拿到表面点（曝光 + 深度取帧 + 分割）。None 表示待实测，节拍结论随之降级。
    "perception_s": None,
}

CYCLE_TARGET_S = 30.0
# 与 grasp_run.align_a7_to_plan 的「无需转腕」判据一致：|delta_yaw| <= 0.5° 不发关节指令。
A7_ALIGN_TOL_DEG = 0.5


def _params(overrides):
    params = dict(DEFAULTS)
    params.update(overrides or {})
    warnings = []
    for key in ("descend_mm_s", "transfer_mm_s", "pre_grasp_mm", "lift_mm"):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("close_percent", "open_percent"):
        if not 0 <= params[key] <= 100:
            raise ValueError(f"{key} must be within 0-100")
    if params["transfer_motion"] not in ("lin", "ptp"):
        raise ValueError("transfer_motion must be lin or ptp")
    if params["approach_mode"] not in ("tool_z", "world_z"):
        raise ValueError("approach_mode must be tool_z or world_z")
    for key in ("gripper_settle_s", "perception_s"):
        value = params[key]
        if value is None:
            continue
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a non-negative number or None")
    low, high = PRE_GRASP_BAND_MM
    if not low <= params["pre_grasp_mm"] <= high:
        warnings.append(f"pre_grasp_mm={params['pre_grasp_mm']:g} 超出方案 {low:g}-{high:g} mm 区间")
    if params["transfer_motion"] == "ptp":
        warnings.append("PTP 转移段尚未实机验证路径，首次运行前必须空跑")
    return params, warnings


def _step(name, matrix, speed_mm_s=None, motion="lin", gripper_percent=None):
    step = {"name": name, "motion": motion}
    if motion == "gripper":
        step["gripper_percent"] = gripper_percent
        return step
    step["target_mm"] = matrix[:3, 3].tolist()
    step["abc_rad"] = euler_zyx(matrix[:3, :3])
    step["speed_mm_s"] = speed_mm_s
    return step


def _phase(name, seconds, basis):
    return {"name": name, "s": None if seconds is None else round(float(seconds), 1),
            "basis": basis}


def plan(t_world_tcp, place_mm=None, params=None, from_pose_mm=None, place_tcp_mm=None,
         a7_align_deg=None):
    """Return the step list. Without place_mm the sequence stops after the lift.

    place_tcp_mm 会给定时作为 transfer 下发的 TCP 目标，place_mm 继续只表示落点
    元数据。旧调用不给 place_tcp_mm 时仍把 place_mm 当 TCP 目标，行为不变。

    from_pose_mm 是"按下采图那一刻"的 TCP 位置（World，mm）。给了才计入空行程；
    不给就把这一相位记为待实测——不能按 0 秒算，否则验收口径被系统性低估。

    a7_align_deg 是执行前需要原地转 A7 的偏航角（度，来自 auto_yaw / GraspGen 的
    delta_yaw）。绝对值超过 A7_ALIGN_TOL_DEG 时会额外挂一个 ``align_a7`` 相位；
    该相位在真实系统里是不定步数、5% 关节速度的转动，离线没有实测周期，故按
    "待实测" 缺口记，避免在漏掉它的情况下给出 "fits" 的节拍结论。
    """
    if a7_align_deg is not None:
        a7_align_deg = float(a7_align_deg)
        if not np.isfinite(a7_align_deg):
            raise ValueError("a7_align_deg must be finite or None")
    t_world_tcp = validate_rigid(t_world_tcp, "T_world_tcp")
    params, warnings = _params(params)

    if params["approach_mode"] == "world_z":
        pre = t_world_tcp.copy()
        pre[:3, 3] = pre[:3, 3] + np.array([0.0, 0.0, params["pre_grasp_mm"]])
        lifted = t_world_tcp.copy()
        lifted[:3, 3] = lifted[:3, 3] + np.array([0.0, 0.0, params["lift_mm"]])
    else:
        pre = t_world_tcp @ translate([0.0, 0.0, -params["pre_grasp_mm"]])
        lifted = t_world_tcp @ translate([0.0, 0.0, -params["lift_mm"]])
    steps = [
        _step("pre_grasp", pre, params["transfer_mm_s"]),
        _step("descend", t_world_tcp, params["descend_mm_s"]),
        _step("close", None, motion="gripper", gripper_percent=params["close_percent"]),
        _step("lift", lifted, params["descend_mm_s"]),
    ]
    if place_mm is not None:
        place = np.asarray(place_mm, dtype=float)
        if place.shape != (3,) or not np.isfinite(place).all():
            raise ValueError("place_mm must be three finite numbers")
        target = t_world_tcp.copy()
        if place_tcp_mm is None:
            target[:3, 3] = place
        else:
            tcp_goal = np.asarray(place_tcp_mm, dtype=float)
            if tcp_goal.shape != (3,) or not np.isfinite(tcp_goal).all():
                raise ValueError("place_tcp_mm must be three finite numbers")
            target[:3, 3] = tcp_goal
        steps.append(_step("transfer", target, params["transfer_mm_s"], params["transfer_motion"]))
        steps.append(_step("open", None, motion="gripper", gripper_percent=params["open_percent"]))

    # 节拍按验收窗口逐相位算：采图 → 感知 → 空行程 → 下降 → 闭合 → 抬升 → 转移 → 张开。
    known = 0.0
    phases = []
    if params["perception_s"] is None:
        phases.append(_phase("perceive", None, "待实测"))
    else:
        phases.append(_phase("perceive", params["perception_s"], "参数"))
        known += params["perception_s"]

    align_required = (a7_align_deg is not None
                      and abs(a7_align_deg) > A7_ALIGN_TOL_DEG)
    if align_required:
        phases.append(_phase(
            "align_a7", None, f"待实测（执行前原地转 A7 {a7_align_deg:+.2f}°）"))

    approach = None
    if from_pose_mm is not None:
        start = np.asarray(from_pose_mm, dtype=float)
        if start.shape != (3,) or not np.isfinite(start).all():
            raise ValueError("from_pose_mm must be three finite numbers")
        first = np.asarray(steps[0]["target_mm"], dtype=float)
        approach = float(np.linalg.norm(first - start)) / params["transfer_mm_s"]
        known += approach
    phases.append(_phase("approach", approach, "参数推算" if approach is not None else "待实测"))

    travel = 0.0
    previous = None
    for step in steps:
        if step["motion"] == "gripper":
            step["travel_mm"] = 0.0
            step["duration_s"] = round(params["gripper_settle_s"], 1)
            phases.append(_phase(step["name"], params["gripper_settle_s"], "参数"))
            known += params["gripper_settle_s"]
            continue
        target = np.asarray(step["target_mm"], dtype=float)
        segment = 0.0 if previous is None else float(np.linalg.norm(target - previous))
        duration = segment / step["speed_mm_s"]
        step["travel_mm"] = round(segment, 1)
        step["duration_s"] = round(duration, 1)
        travel += segment
        if previous is not None:  # 首步 pre_grasp 无段可走，耗时由 approach 相位承担
            phases.append(_phase(step["name"], duration, "参数推算"))
            known += duration
        previous = target

    gaps = [phase["name"] for phase in phases if phase["s"] is None]
    # 缺口只可能让真实耗时更长，所以已知相位已超窗口时结论仍是确定的"超时"。
    if known > CYCLE_TARGET_S:
        decision, within = "over", False
    elif gaps:
        decision, within = "unknown", None
    else:
        decision, within = "fits", True

    if params["perception_s"] is None:
        warnings.append("节拍缺口：perception_s 未实测，节拍不含采图与感知耗时")
    if align_required:
        warnings.append(
            f"节拍缺口：A7 对齐需原地转 {a7_align_deg:+.2f}°（5% 关节速度分步），耗时待实测")
    if approach is None:
        warnings.append("节拍缺口：未给 from_pose_mm，节拍不含采图位姿到 pre_grasp 的空行程")
    if decision == "over":
        tail = "、".join(gaps) if gaps else "无"
        warnings.append(f"节拍已知相位合计 {known:.1f} s 已超 {CYCLE_TARGET_S:g} s 验收窗口（未含：{tail}）")

    return {
        "params": params,
        "steps": steps,
        "travel_mm": travel,
        "estimated_s": round(known, 1),
        "estimated_s_is_lower_bound": bool(gaps),
        "budget": {
            "phases": phases,
            "known_s": round(known, 1),
            "gaps": gaps,
            "a7_align_deg": round(a7_align_deg, 2) if a7_align_deg is not None else None,
            "scope": "full" if place_mm is not None else "partial（缺 place_mm，只到抬升）",
            "assumptions": [
                "下降/抬升/转移耗时由几何距离与 plan 参数速度推算，未与实机安全速度核对",
                f"夹爪开合各按 gripper_settle_s={params['gripper_settle_s']:g} s 计，未实测",
            ],
        },
        "cycle_decision": decision,
        "cycle_target_s": CYCLE_TARGET_S,
        "within_cycle_target": within,
        "complete": place_mm is not None,
        "warnings": warnings,
    }
