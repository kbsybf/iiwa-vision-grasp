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


def tcp_from_surface(surface_world_mm, abc_rad, t_grasp_tcp, grasp_depth_mm=0.0):
    """Measured-orientation counterpart of :func:`tcp_target`.

    The tip is placed at ``surface + approach_from_abc(abc) * grasp_depth_mm``,
    then :func:`tcp_from_tip` converts that tip to the commanded TCP under the
    *measured* A/B/C.  Unlike ``tcp_target`` this does not assume a top-down
    tool, so the field 27 deg tilt is carried into plan.steps instead of being
    replaced by [0, 0, pi].  The rod length in T_grasp_tcp is still counted once.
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

    tip = point + approach_from_abc(angles) * float(grasp_depth_mm)
    t_world_tcp = tcp_from_tip(tip, angles, t_grasp_tcp)
    result = {
        "T_world_tcp": t_world_tcp.tolist(),
        "xyz_mm": t_world_tcp[:3, 3].tolist(),
        "xyz_m": (t_world_tcp[:3, 3] / 1000.0).tolist(),
        "abc_rad": euler_zyx(t_world_tcp[:3, :3]),
        "tool_abc_rad": angles.tolist(),
        "tip_mm": tip.tolist(),
    }
    if float(np.linalg.norm(t_grasp_tcp[:3, 3])) < 1.0:
        result["warning"] = "T_grasp_tcp 平移接近 0，可能仍是法兰中心，先做工具 TCP 标定"
    return result
