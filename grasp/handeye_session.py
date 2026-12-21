"""Hand-eye field session: collect pose pairs, check rotation coverage, feed grasp.handeye.

`grasp.handeye` expects per-pose (T_world_tcp, T_camera_target) matrices. On site the
operator reads X/Y/Z/A/B/C (mm, deg) from `read_iiwa.py` for Tcp1 (== flange while the
controller tool data is zero) and measures T_camera_target with `grasp.board_pose`.
This module is the glue between the two, and it turns the AX=XB conditioning rules into
progress feedback while collecting, so a session does not end at pose 12 and only then
learn that every rotation was about one axis.

Session file::

    {"source": "physical", "board": {"cols": 9, "rows": 6, "square_mm": 20},
     "samples": [{"id": "p01", "tcp_xyz_mm": [...], "tcp_abc_deg": [...],
                  "T_camera_target": [[...4x4...]], "reprojection_px": 0.21}]}

`--add` appends one pose straight from a `grasp.board_pose --out` file, so nobody has to
transcribe a 4x4 matrix by hand. `--write-handeye` then emits the exact input accepted by
`python -m grasp.handeye --input`.
"""
import argparse
import json
import math
from pathlib import Path

from grasp.handeye import MIN_POSES, evaluate, spread
from grasp.pose import pose_from_xyz_abc, validate_rigid

REPROJ_WARN_PX = 1.0
SPLITS = ("train", "validation", "excluded")


def _sample_split(sample, index, name=None):
    """Return the sample split; reject labels the solver would silently treat as train."""
    split = sample.get("split")
    if split is None:
        return "train"
    if not isinstance(split, str) or split not in SPLITS:
        ident = name or sample.get("id") or f"第 {index + 1} 个样本"
        raise ValueError(
            f"样本 {ident} 的 split 非法：{split!r}，只能是 {'/'.join(SPLITS)}")
    return split


def _finite_numbers(values, count, name):
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(f"{name} 需要 {count} 个有限数字")
    numbers = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value):
            raise ValueError(f"{name} 需要 {count} 个有限数字")
        numbers.append(float(value))
    return numbers


def parse_tcp(text):
    """Parse `X,Y,Z,A,B,C` (mm, deg) from smartPAD / read_iiwa into sample fields."""
    parts = str(text).replace(",", " ").split()
    values = []
    for part in parts:
        try:
            number = float(part)
        except ValueError:
            raise ValueError(f"TCP 读数不是数字：{text}") from None
        if not math.isfinite(number):
            raise ValueError(f"TCP 读数含非有限值：{text}")
        values.append(number)
    if len(values) != 6:
        raise ValueError("TCP 读数需要 6 个数：X,Y,Z,A,B,C（mm / 度）")
    return {"tcp_xyz_mm": values[:3], "tcp_abc_deg": values[3:]}


def sample_to_pose(sample, index=0):
    """Validate one sample and return (id, T_world_tcp, T_camera_target)."""
    if not isinstance(sample, dict):
        raise ValueError(f"第 {index + 1} 个样本必须是对象")
    name = sample.get("id")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"第 {index + 1} 个样本缺非空 id")
    name = name.strip()
    xyz = _finite_numbers(sample.get("tcp_xyz_mm"), 3, f"{name}.tcp_xyz_mm")
    abc_deg = _finite_numbers(sample.get("tcp_abc_deg"), 3, f"{name}.tcp_abc_deg")
    t_world_tcp = pose_from_xyz_abc(xyz, [math.radians(v) for v in abc_deg])
    t_camera_target = validate_rigid(sample.get("T_camera_target"), f"{name}.T_camera_target")
    return name, t_world_tcp, t_camera_target


def _reprojection_warnings(samples):
    warnings = []
    for index, sample in enumerate(samples):
        value = sample.get("reprojection_px")
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value < 0:
            raise ValueError(f"第 {index + 1} 个样本 reprojection_px 非法：{value}")
        if value > REPROJ_WARN_PX:
            warnings.append(
                f"{sample.get('id', index + 1)} 重投影 {value} px > {REPROJ_WARN_PX} px，"
                "棋盘位姿可疑")
    return warnings


def check_session(session):
    """Progress report for a session: count, rotation coverage, warnings, ready flag."""
    samples = session.get("samples")
    if not isinstance(samples, list):
        raise ValueError("session 需要 samples 列表")
    poses, seen = [], set()
    for index, sample in enumerate(samples):
        name, t_world_tcp, t_camera_target = sample_to_pose(sample, index)
        _sample_split(sample, index, name)
        if name in seen:
            raise ValueError(f"样本 id 重复：{name}")
        seen.add(name)
        poses.append((name, t_world_tcp, t_camera_target))
    if len(poses) >= 2:
        coverage = spread(poses)
    else:
        coverage = {"pairs": 0, "max_relative_deg": 0.0, "axis_span": 0.0,
                    "degenerate": True,
                    "warnings": ["样本少于 2 个，无法评估旋转覆盖"]}
    reproj = _reprojection_warnings(samples)
    sufficient = len(poses) >= MIN_POSES
    ready = sufficient and not coverage["degenerate"]
    advice = []
    if len(poses) < MIN_POSES:
        advice.append(f"已有 {len(poses)} 个位姿，还差 {MIN_POSES - len(poses)} 个才能求解"
                      f"（下限 {MIN_POSES}，建议 12–20）")
    elif len(poses) < 12:
        advice.append(f"已有 {len(poses)} 个位姿，达到求解下限；建议采到 12–20 个覆盖更多方向")
    advice.extend(coverage["warnings"])
    advice.extend(reproj)
    if ready:
        advice.append("可以求解：加 --solve，或 --write-handeye 后跑 python -m grasp.handeye --input")
    return {"samples": len(poses), "required_min": MIN_POSES,
            "sufficient_poses": sufficient, "spread": coverage,
            "reprojection_warnings": reproj, "ready": ready, "advice": advice}


def to_handeye(session):
    """Convert a session dict into the exact input accepted by grasp.handeye."""
    samples = session.get("samples")
    if not isinstance(samples, list):
        raise ValueError("session 需要 samples 列表")
    active = []
    for index, sample in enumerate(samples):
        if isinstance(sample, dict):
            if _sample_split(sample, index, sample.get("id")) == "excluded":
                continue
        active.append(sample)
    if len(active) < MIN_POSES:
        raise ValueError(f"至少需要 {MIN_POSES} 个样本，现在只有 {len(active)} 个")
    poses, seen = [], set()
    for index, sample in enumerate(active):
        name, t_world_tcp, t_camera_target = sample_to_pose(sample, index)
        if name in seen:
            raise ValueError(f"样本 id 重复：{name}")
        seen.add(name)
        pose = {"id": name, "T_world_tcp": t_world_tcp.tolist(),
                "T_camera_target": t_camera_target.tolist()}
        split = sample.get("split")
        if split in ("train", "validation"):
            pose["split"] = split
        poses.append(pose)
    _reprojection_warnings(samples)
    source = session.get("source", "physical")
    if source not in ("physical", "synthetic"):
        raise ValueError("source must be physical or synthetic")
    data = {"source": source, "poses": poses}
    if isinstance(session.get("board"), dict):
        data["board"] = session["board"]
    return data


def append_sample(session_path, sample_id, tcp_text, target):
    """Append one pose to the session JSON (create if missing); returns the session."""
    if not isinstance(target, dict) or "T_camera_target" not in target:
        raise ValueError("target 文件需要包含 T_camera_target（grasp.board_pose --out 的输出）")
    session_path = Path(session_path)
    if session_path.exists():
        session = json.loads(session_path.read_text(encoding="utf-8-sig"))
        if not isinstance(session, dict) or not isinstance(session.get("samples"), list):
            raise ValueError("现有 session 文件不是合法会话格式")
    else:
        session = {"source": "physical", "samples": []}
    sample = {"id": str(sample_id), **parse_tcp(tcp_text),
              "T_camera_target": target["T_camera_target"]}
    if "reprojection_rms_px" in target:
        sample["reprojection_px"] = target["reprojection_rms_px"]
    if isinstance(target.get("board"), dict) and "board" not in session:
        session["board"] = target["board"]
    check_session({"samples": session["samples"] + [sample]})  # validate, duplicate id included
    session["samples"].append(sample)
    session_path.parent.mkdir(parents=True, exist_ok=True)
    session_path.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    return session


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True, help="会话 JSON 路径")
    parser.add_argument("--add", metavar="ID", help="追加一个位姿样本（配合 --tcp 与 --target-file）")
    parser.add_argument("--tcp", help="X,Y,Z,A,B,C（mm / 度），示教器或 read_iiwa 读数")
    parser.add_argument("--target-file", type=Path, help="grasp.board_pose --out 的输出 JSON")
    parser.add_argument("--write-handeye", type=Path, help="写出 grasp.handeye --input 可读的 JSON")
    parser.add_argument("--solve", action="store_true", help="样本足够时直接调用 grasp.handeye 求解")
    args = parser.parse_args(argv)

    try:
        if args.add:
            if not args.tcp or not args.target_file:
                raise ValueError("--add 需要同时给 --tcp 与 --target-file")
            target = json.loads(args.target_file.read_text(encoding="utf-8-sig"))
            session = append_sample(args.session, args.add, args.tcp, target)
        else:
            if not args.session.exists():
                raise ValueError(f"会话文件不存在：{args.session}")
            session = json.loads(args.session.read_text(encoding="utf-8-sig"))
        check = check_session(session)
        if args.write_handeye:
            data = to_handeye(session)
            args.write_handeye.parent.mkdir(parents=True, exist_ok=True)
            args.write_handeye.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.solve:
            report = evaluate(to_handeye(session))
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(check, ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f"Input error: {error}\n")


if __name__ == "__main__":
    main()
