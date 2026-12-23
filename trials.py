"""Trial log and success statistics for the grasp runs. Six failure classes."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

FIELDS = ["trial", "time", "group", "pose", "target_x_mm", "target_y_mm", "target_z_mm",
          "actual_x_mm", "actual_y_mm", "actual_z_mm", "error_mm", "opening_percent",
          "duration_s", "result", "failure", "note"]

GROUPS = ("固定", "随机")
RESULTS = ("成功", "失败")
FAILURES = ("无", "感知", "标定定位", "运动", "夹持", "掉落放置", "通信")
NUMERIC = ("target_x_mm", "target_y_mm", "target_z_mm", "actual_x_mm", "actual_y_mm",
           "actual_z_mm", "error_mm", "opening_percent", "duration_s")

# Acceptance targets from the implementation plan, per group.
TARGETS = {"固定": {"required": 10, "rate": 1.0}, "随机": {"required": 30, "rate": 0.9}}


def next_trial_number(path):
    """Next trial index, so a batch never needs to be numbered by hand."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return 1
    numbers = []
    for row in read_attempts(path):
        try:
            numbers.append(int(float(row.get("trial") or "")))
        except (TypeError, ValueError):
            continue
    return max(numbers) + 1 if numbers else 1


def pose_error_mm(target_mm, actual_mm):
    """Euclidean distance in mm, or None when either side is missing.

    This is the execution residual: commanded grasp point vs the TCP position read
    back at the end of the descend step. It is not the acceptance metric — that one
    comes from independent physical points (grasp/calibration.py), because this
    value cannot see calibration error at all.
    """
    if not target_mm or not actual_mm or len(target_mm) != 3 or len(actual_mm) != 3:
        return None
    return round(math.dist([float(value) for value in target_mm],
                           [float(value) for value in actual_mm]), 2)


def append_attempt(path, row):
    path = Path(path)
    record = {field: row.get(field, "") for field in FIELDS}
    if record["group"] not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}")
    if record["result"] not in RESULTS:
        raise ValueError(f"result must be one of {RESULTS}")
    if record["failure"] not in FAILURES:
        raise ValueError(f"failure must be one of {FAILURES}")
    if record["result"] == "失败" and record["failure"] == "无":
        raise ValueError("a failed trial needs a failure class")
    if record["result"] == "成功" and record["failure"] != "无":
        raise ValueError("a successful trial cannot carry a failure class")
    if record["trial"] in ("", None):
        record["trial"] = next_trial_number(path)
    for field in NUMERIC:
        if record[field] == "":
            continue
        try:
            record[field] = float(record[field])
        except (TypeError, ValueError):
            raise ValueError(f"{field} must be numeric") from None
    header_needed = not path.exists() or path.stat().st_size == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        if header_needed:
            writer.writeheader()
        writer.writerow(record)
    return record


def read_attempts(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def summarize(rows):
    summary = {}
    for group in GROUPS:
        group_rows = [row for row in rows if row["group"] == group]
        if not group_rows:
            continue
        successes = sum(1 for row in group_rows if row["result"] == "成功")
        errors = [float(row["error_mm"]) for row in group_rows if row["error_mm"] not in ("", None)]
        durations = [float(row["duration_s"]) for row in group_rows if row["duration_s"] not in ("", None)]
        success_durations = [float(row["duration_s"]) for row in group_rows
                             if row["result"] == "成功" and row["duration_s"] not in ("", None)]
        failures = {}
        for row in group_rows:
            if row["result"] == "失败":
                failures[row["failure"]] = failures.get(row["failure"], 0) + 1
        target = TARGETS[group]
        rate = successes / len(group_rows)
        summary[group] = {
            "trials": len(group_rows),
            "success": successes,
            "rate": round(rate, 3),
            "target_rate": target["rate"],
            "target_trials": target["required"],
            "enough_trials": len(group_rows) >= target["required"],
            "pass": rate >= target["rate"] and len(group_rows) >= target["required"],
            "failures": dict(sorted(failures.items(), key=lambda item: -item[1])),
            "error_mean_mm": round(statistics.fmean(errors), 2) if errors else None,
            "error_max_mm": round(max(errors), 2) if errors else None,
            "duration_mean_s": round(statistics.fmean(durations), 1) if durations else None,
            "success_duration_mean_s": round(statistics.fmean(success_durations), 1) if success_durations else None,
            "success_duration_max_s": round(max(success_durations), 1) if success_durations else None,
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="trial CSV written by this module")
    args = parser.parse_args()
    print(json.dumps(summarize(read_attempts(args.log)), ensure_ascii=False, indent=2))
