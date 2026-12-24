"""Grasp pose composition. All translations are millimetres, frame is KUKA World."""
import math

import numpy as np

# A top-down grasp puts the tool Z axis along World -Z, which is a 180 deg roll.
TOOL_Z_DOWN_RAD = math.pi


def validate_rigid(matrix, name):
    """Return matrix as a 4x4 float array, or raise ValueError."""
    if matrix is None:
        raise ValueError(f"{name} is missing")
    array = np.asarray(matrix, dtype=float)
    if array.shape != (4, 4) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(array[3], [0, 0, 0, 1], atol=1e-9):
        raise ValueError(f"{name} bottom row must be 0 0 0 1")
    rotation = array[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError(f"{name} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ValueError(f"{name} rotation is not right-handed")
    return array


def world_camera_matrix(t_world_texture_camera, t_texture_depth=None):
    """Return the 4x4 matrix that maps a Depth-frame camera point to World.

    The hand-eye result ``T_world_camera`` is solved on the Texture (colour)
    image, so its camera frame is the Texture optical frame::

        p_world = T_world_texture_camera @ p_texture

    Perception back-projects depth pixels with Depth intrinsics, so its
    ``camera_mm`` lives in the Depth optical frame.  Feeding that point
    straight into the Texture-frame hand-eye matrix is a frame mismatch: on
    this cell the factory Texture->Depth baseline is ~24 mm translation and
    ~2.8 deg rotation, which at ~1.2 m working distance is an ~85 mm error.

    ``t_texture_depth`` is the factory Texture->Depth extrinsic
    (``p_depth = T_texture_depth @ p_texture``).  When supplied, its inverse
    brings a Depth-frame point back to Texture before the hand-eye transform.
    It is optional so existing configs without it keep their old behaviour;
    configs that carry it get the corrected chain.
    """
    world_texture = validate_rigid(t_world_texture_camera, "T_world_camera")
    if t_texture_depth is None:
        return world_texture
    texture_depth = validate_rigid(t_texture_depth, "T_texture_depth")
    return world_texture @ np.linalg.inv(texture_depth)


def translate(offset_mm):
    matrix = np.eye(4)
    matrix[:3, 3] = np.asarray(offset_mm, dtype=float)
    return matrix


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def tool_rotation(yaw_deg):
    """Rotation whose Z axis points down in World; yaw_deg turns the fingers about World Z."""
    if not math.isfinite(yaw_deg):
        raise ValueError("yaw_deg must be finite")
    return _rot_z(math.radians(yaw_deg)) @ _rot_x(TOOL_Z_DOWN_RAD)


def euler_zyx(rotation):
    """Intrinsic ZYX angles in radians, matching Rotation.from_euler('ZYX') and KUKA A/B/C."""
    r = np.asarray(rotation, dtype=float)
    if r.shape != (3, 3) or not np.isfinite(r).all():
        raise ValueError("expected a finite 3x3 rotation")
    cos_b = math.hypot(r[0, 0], r[1, 0])
    if cos_b > 1e-9:
        first = (math.atan2(r[1, 0], r[0, 0]), math.atan2(-r[2, 0], cos_b),
                 math.atan2(r[2, 1], r[2, 2]))
    else:
        # Gimbal lock: only the sum or difference of the outer angles is defined.
        beta = math.pi / 2 if r[2, 0] < 0 else -math.pi / 2
        sign = 1.0 if beta > 0 else -1.0
        first = (math.atan2(-r[0, 1], sign * r[0, 2]), beta, 0.0)
    for candidate in (first, (first[0] + math.pi, math.pi - first[1], first[2] + math.pi)):
        rebuilt = _rot_z(candidate[0]) @ (np.array([[math.cos(candidate[1]), 0, math.sin(candidate[1])],
                                                    [0, 1, 0],
                                                    [-math.sin(candidate[1]), 0, math.cos(candidate[1])]])
                                          @ _rot_x(candidate[2]))
        if np.allclose(rebuilt, r, atol=1e-6):
            return [float(angle) for angle in candidate]
    raise ValueError("rotation does not decompose as ZYX")


def pose_from_xyz_abc(xyz_mm, abc_rad):
    matrix = np.eye(4)
    a, b, c = (float(angle) for angle in abc_rad)
    matrix[:3, :3] = (_rot_z(a)
                      @ np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0],
                                  [-math.sin(b), 0, math.cos(b)]])
                      @ _rot_x(c))
    matrix[:3, 3] = np.asarray(xyz_mm, dtype=float)
    return matrix


def tcp_target(surface_world_mm, yaw_deg, t_grasp_tcp, grasp_depth_mm=0.0):
    """Build T_world_tcp from a surface point, the finger yaw and a measured T_grasp_tcp.

    T_grasp_tcp maps the grasp frame (origin on the surface point, Z down along the
    approach, Y between the fingers) to the TCP the controller will be commanded with.
    It must come from a real tool measurement: with tool data still at the flange
    (/Tcp1 under Gripper (Root)) the whole target is short by the gripper length.
    grasp_depth_mm is positive when the TCP should go past the surface point.
    """
    point = np.asarray(surface_world_mm, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("surface_world_mm must be three finite numbers")
    if not math.isfinite(grasp_depth_mm):
        raise ValueError("grasp_depth_mm must be finite")
    t_grasp_tcp = validate_rigid(t_grasp_tcp, "T_grasp_tcp")

    t_world_grasp = np.eye(4)
    t_world_grasp[:3, :3] = tool_rotation(yaw_deg)
    t_world_grasp[:3, 3] = point
    t_world_tcp = t_world_grasp @ translate([0.0, 0.0, grasp_depth_mm]) @ t_grasp_tcp
    t_world_tcp = validate_rigid(t_world_tcp, "T_world_tcp")

    result = {
        "T_world_tcp": t_world_tcp.tolist(),
        "xyz_mm": t_world_tcp[:3, 3].tolist(),
        "xyz_m": (t_world_tcp[:3, 3] / 1000.0).tolist(),
        "abc_rad": euler_zyx(t_world_tcp[:3, :3]),
    }
    if float(np.linalg.norm(t_grasp_tcp[:3, 3])) < 1.0:
        result["warning"] = "T_grasp_tcp 平移接近 0，可能仍是法兰中心，先做工具 TCP 标定"
    return result


def approach_from_abc(abc_rad):
    """World direction of the grasp frame +Z (approach) for measured A/B/C.

    ``pose_from_xyz_abc`` uses the same ZYX convention as the controller state,
    so its third column is the approach direction used by ``tcp_from_tip``.
    A top-down grasp has +Z pointing at World -Z; the field tool is tilted.
    """
    angles = np.asarray(abc_rad, dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("abc_rad must be three finite numbers")
    return pose_from_xyz_abc([0.0, 0.0, 0.0], angles)[:3, :3][:, 2]


def tilt_from_vertical_deg(abc_rad):
    """Angle in degrees between the tool approach (+Z) and World -Z (vertical top-down)."""
    z = approach_from_abc(abc_rad)
    dot = float(np.clip(z @ np.array([0.0, 0.0, -1.0]), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def nearest_vertical_abc(abc_rad):
    """Nearest vertical top-down orientation (tool +Z = World -Z) preserving wrist yaw.

    Finds ``yaw_deg`` maximizing ``trace(R^T @ Rz(yaw) @ Rx(pi))`` in closed form,
    which minimizes the geodesic rotation angle from ``abc_rad`` to a level top-down
    pose (zero height mismatch between fingers, zero unnecessary wrist twist).
    """
    angles = np.asarray(abc_rad, dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("abc_rad must be three finite numbers")
    r_now = pose_from_xyz_abc([0.0, 0.0, 0.0], angles)[:3, :3]
    # M = R_now @ Rx(pi); trace(M^T @ Rz(yaw)) = (M00+M11)cos(yaw) + (M10-M01)sin(yaw) + M22
    m = r_now @ np.diag([1.0, -1.0, -1.0])
    yaw_rad = math.atan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1])
    yaw_deg = math.degrees(yaw_rad)
    r_vert = tool_rotation(yaw_deg)
    abc_vert = euler_zyx(r_vert)
    rel = r_now.T @ r_vert
    cos_angle = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    rotation_deg = math.degrees(math.acos(cos_angle))
    return {
        "abc_rad": abc_vert,
        "yaw_deg": float(yaw_deg),
        "rotation_deg": float(rotation_deg),
    }


def rotate_abc_world_z(abc_rad, delta_yaw_deg):
    """Rotate a tool orientation around World +Z by ``delta_yaw_deg`` (KUKA ZYX radians).

    Pre-multiplying by ``Rz(delta)`` turns every gripper-fixed vector (including the
    physical finger closing axis) by ``+delta_yaw_deg`` CCW viewed from above while
    preserving vertical tilt.
    """
    angles = np.asarray(abc_rad, dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("abc_rad must be three finite numbers")
    if not math.isfinite(delta_yaw_deg):
        raise ValueError("delta_yaw_deg must be finite")
    r_base = pose_from_xyz_abc([0.0, 0.0, 0.0], angles)[:3, :3]
    r_new = _rot_z(math.radians(float(delta_yaw_deg))) @ r_base
    return euler_zyx(r_new)


def choose_wrist_yaw_deg(desired_axis_deg, base_axis_deg, period_deg=180.0,
                         base_a7_deg=None, max_abs_a7_deg=165.0, max_delta_deg=None):
    """Pick the smallest equivalent yaw delta (deg) that keeps A7 within safe limits.

    For a vertical iiwa top-down pose (tool +Z = World -Z), increasing World yaw by
    ``+delta`` changes A7 by ``-delta`` (``A7_target = base_a7_deg - delta``). When
    ``base_a7_deg`` is provided, equivalent angles ``delta + k * period_deg`` that keep
    ``|A7_target| <= max_abs_a7_deg`` are considered and the minimum ``|delta|`` is
    returned; returns ``None`` if no equivalent angle satisfies the constraints.
    """
    for value, name in ((desired_axis_deg, "desired_axis_deg"),
                        (base_axis_deg, "base_axis_deg"),
                        (period_deg, "period_deg"),
                        (max_abs_a7_deg, "max_abs_a7_deg")):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if period_deg <= 0 or max_abs_a7_deg <= 0:
        raise ValueError("period_deg and max_abs_a7_deg must be positive")
    if base_a7_deg is not None and not math.isfinite(base_a7_deg):
        raise ValueError("base_a7_deg must be finite")
    if max_delta_deg is not None and (not math.isfinite(max_delta_deg) or max_delta_deg < 0):
        raise ValueError("max_delta_deg must be non-negative")

    half = float(period_deg) / 2.0
    d0 = (float(desired_axis_deg) - float(base_axis_deg) + half) % float(period_deg) - half
    if math.isclose(d0, -half, abs_tol=1e-9):
        d0 = half

    candidates = []
    for k in (-2, -1, 0, 1, 2):
        delta = d0 + k * float(period_deg)
        if max_delta_deg is not None and abs(delta) > float(max_delta_deg) + 1e-9:
            continue
        if base_a7_deg is not None:
            a7 = float(base_a7_deg) - delta
            if abs(a7) > float(max_abs_a7_deg) + 1e-9:
                continue
            candidates.append((abs(delta), abs(a7), float(delta), float(a7)))
        else:
            candidates.append((abs(delta), 0.0, float(delta), None))
    if not candidates:
        return None
    candidates.sort()
    _, _, best_delta, best_a7 = candidates[0]
    return {"delta_yaw_deg": best_delta, "target_a7_deg": best_a7}


def tcp_from_tip(tip_world_mm, abc_rad, t_grasp_tcp):
    """Return T_world_tcp that puts the grasp-frame origin (tool tip) at tip_world_mm.

    Unlike :func:`tcp_target` (which assumes the theoretical top-down tool), this
    takes the *measured* tool orientation ``abc_rad`` (KUKA A/B/C = ZYX Euler, the
    same convention as ``pose_from_xyz_abc``).  The field controller is tilted
    ~27 deg and the real run must command the TCP with that orientation:

        T_world_tcp = T_world_grasp(tip, abc) @ T_grasp_tcp

    so the tip lands where the plan says while the flange pose follows the actual
    tool orientation.  Never add a second rod-length term: T_grasp_tcp already
    carries the TCP offset (see 6ada0d3).
    """
    tip = np.asarray(tip_world_mm, dtype=float)
    if tip.shape != (3,) or not np.isfinite(tip).all():
        raise ValueError("tip_world_mm must be three finite numbers")
    angles = np.asarray(abc_rad, dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("abc_rad must be three finite numbers")
    t_grasp_tcp = validate_rigid(t_grasp_tcp, "T_grasp_tcp")
    t_world_grasp = pose_from_xyz_abc(tip, angles)
    return validate_rigid(t_world_grasp @ t_grasp_tcp, "T_world_tcp")


def tip_from_tcp(t_world_tcp, t_grasp_tcp):
    """World point [mm] of the grasp-frame origin (tool tip) for a commanded TCP pose.

    Inverse of :func:`tcp_from_tip`; used to check where the commanded TCP really
    puts the tip under the orientation read back from the controller.
    """
    t_world_tcp = validate_rigid(t_world_tcp, "T_world_tcp")
    t_grasp_tcp = validate_rigid(t_grasp_tcp, "T_grasp_tcp")
    return (t_world_tcp @ np.linalg.inv(t_grasp_tcp))[:3, 3]


def tcp_from_surface(surface_world_mm, abc_rad, t_grasp_tcp, grasp_depth_mm=0.0,
                     vertical_depth=False):
    """Measured-orientation counterpart of :func:`tcp_target`.

    By default (``vertical_depth=False``), the tip is placed at
    ``surface + approach_from_abc(abc) * grasp_depth_mm``; when ``vertical_depth=True``,
    the tip moves straight down along World -Z (``surface + [0, 0, -grasp_depth_mm]``)
    so a tilted tool does not introduce lateral ``grasp_depth_mm * sin(tilt)`` drift.
    For a vertical top-down pose both modes are identical.
    """
    point = np.asarray(surface_world_mm, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("surface_world_mm must be three finite numbers")
    if not math.isfinite(grasp_depth_mm):
        raise ValueError("grasp_depth_mm must be finite")
    angles = np.asarray(abc_rad, dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("abc_rad must be three finite numbers")
    t_grasp_tcp = validate_rigid(t_grasp_tcp, "T_grasp_tcp")

    if vertical_depth:
        tip = point + np.array([0.0, 0.0, -float(grasp_depth_mm)])
    else:
        tip = point + approach_from_abc(angles) * float(grasp_depth_mm)
    t_world_tcp = tcp_from_tip(tip, angles, t_grasp_tcp)
    tilt_deg = tilt_from_vertical_deg(angles)
    warnings = []
    if tilt_deg > 5.0:
        lateral_mm = abs(float(grasp_depth_mm)) * math.sin(math.radians(tilt_deg))
        if vertical_depth:
            warnings.append(
                f"工具相对竖直倾斜 {tilt_deg:.1f}°：两指存在高度差（已启用竖直下压避免额外横偏），"
                "建议用 align_vertical.py 摆正至竖直顶抓")
        else:
            warnings.append(
                f"工具相对竖直倾斜 {tilt_deg:.1f}°：两指存在高度差且沿斜轴下压 {grasp_depth_mm:g} mm "
                f"引入约 {lateral_mm:.1f} mm 横向偏移，建议用 align_vertical.py 摆正至竖直顶抓")
    result = {
        "T_world_tcp": t_world_tcp.tolist(),
        "xyz_mm": t_world_tcp[:3, 3].tolist(),
        "xyz_m": (t_world_tcp[:3, 3] / 1000.0).tolist(),
        "abc_rad": euler_zyx(t_world_tcp[:3, :3]),
        "tool_abc_rad": angles.tolist(),
        "tip_mm": tip.tolist(),
        "tilt_deg": round(tilt_deg, 2),
    }
    if warnings:
        result["warnings"] = warnings
    if float(np.linalg.norm(t_grasp_tcp[:3, 3])) < 1.0:
        result["warning"] = "T_grasp_tcp 平移接近 0，可能仍是法兰中心，先做工具 TCP 标定"
    return result
