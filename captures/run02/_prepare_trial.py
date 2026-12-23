"""一轮试次准备：采当前帧 → 自动扫描合适取景窗 → 识别生成 target.json → 下试次请求。

用项目 .venv Python 运行；内部用 subprocess 调 RobotVison Python 采帧。
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"d:/iiwa-vision-grasp")
sys.path.insert(0, str(ROOT))
from perception.plush import candidate  # noqa: E402

HERE = ROOT / "captures" / "run02"
RV_PY = Path(r"D:/RobotVison/RobotVison/.venv/Scripts/python.exe")
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
REQUEST = HERE / "_trial_request.json"

r = subprocess.run([str(RV_PY), str(HERE / "_recapture.py"), "cur"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
print(r.stdout.strip())
if r.returncode != 0:
    print(r.stderr.strip())
    sys.exit(1)

c = json.loads((HERE / "record.json").read_text(encoding="utf-8"))
# _recapture.py 每次重写 record.json 会恢复默认阈值，掩盖整定过的 min_area_px；
# 块内小凸起（约 100 px）必须靠面积阈值滤掉，否则会被当成目标。
c["thresholds"]["min_area_px"] = 300
(HERE / "record.json").write_text(json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8")
d = np.load(HERE / "frames.npz")
bg, cur = d["background_mm"], d["current_mm"]
intr, pol = c["intrinsics"], c["thresholds"]
scale = c.get("depth_scale_mm", 1.0)

# 新 45°/0.95m 机位下，[300, 320, 660, 420] 单一大窗已完整覆盖整张灰白工作台
rois = [[300, 320, 660, 420], [320, 340, 620, 380]] + [
    [x, y, size, size]
    for size in (300, 250)
    for y in range(280, 521, 60)
    for x in range(280, 721 - size, 60)
]
best = None
for roi in rois:
    res = candidate(bg, cur, intr, pol, scale, roi)
    if res["status"] == "candidate":
        best = (roi, res)
        break
if best is None:
    print("识别失败：没有找到单一不贴边候选（请先确认物块在视野内、桌面无杂物）")
    sys.exit(2)

roi, res = best
c["roi_xywh"] = roi
(HERE / "record.json").write_text(json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"取景窗 {roi} → 候选 uv={res['uv_px']} mask_px={res['mask_px']} "
      f"surface_h={res.get('surface_height_mm', 0):.1f}mm")

r = subprocess.run([str(VENV_PY), str(ROOT / "pipeline.py"),
                    "--record", str(HERE / "record.json")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
if r.returncode != 0 or not r.stdout.strip():
    print("pipeline 失败:", r.stderr.strip())
    sys.exit(3)
(HERE / "target.json").write_text(r.stdout, encoding="utf-8")
t = json.loads(r.stdout)
if t.get("status") != "candidate" or (t.get("grasp") or {}).get("status") != "ok":
    print("plan 未生成:", t.get("status"), t.get("reason"), (t.get("grasp") or {}).get("reason"))
    sys.exit(4)
print(f"surface={[round(v, 1) for v in t['world_surface_mm']]} "
      f"grasp_xyz={[round(v, 1) for v in t['grasp']['xyz_mm']]} "
      f"place_tcp={[round(v, 1) for v in t['grasp'].get('place_tcp_mm', [])]}")

REQUEST.write_text(json.dumps({"frame_id": t.get("frame_id"), "roi": roi}), encoding="utf-8")
print("已下试次请求，等待常驻会话执行抓放")
