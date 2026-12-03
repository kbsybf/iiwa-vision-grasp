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
    "gripper_settle_s": 3.0,
}

CYCLE_TARGET_S = 30.0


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


def plan(t_world_tcp, place_mm=None, params=None):
    """Return the step list. Without place_mm the sequence stops after the lift."""
    t_world_tcp = validate_rigid(t_world_tcp, "T_world_tcp")
    params, warnings = _params(params)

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
        target[:3, 3] = place
        steps.append(_step("transfer", target, params["transfer_mm_s"], params["transfer_motion"]))
        steps.append(_step("open", None, motion="gripper", gripper_percent=params["open_percent"]))

    travel = 0.0
    travel_inside_sequence = 0.0
    previous = None
    for step in steps:
        if step["motion"] == "gripper":
            continue
        target = np.asarray(step["target_mm"], dtype=float)
        if previous is not None:
            segment = float(np.linalg.norm(target - previous))
            travel += segment
            travel_inside_sequence += segment / step["speed_mm_s"]
        previous = target
    grippers = sum(1 for step in steps if step["motion"] == "gripper")
    # Excludes the trip from the current robot pose to the pre-grasp point.
    estimated = travel_inside_sequence + grippers * params["gripper_settle_s"]

    return {
        "params": params,
        "steps": steps,
        "travel_mm": travel,
        "estimated_s": round(estimated, 1),
        "cycle_target_s": CYCLE_TARGET_S,
        "within_cycle_target": estimated <= CYCLE_TARGET_S,
        "complete": place_mm is not None,
        "warnings": warnings,
    }
