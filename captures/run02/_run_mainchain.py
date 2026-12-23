"""主链路实机全自动闭环驱动：RUN 确认 → 关节 PTP 复位到起点 → 过闸门 → 抓放 → 写 CSV。"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"d:/iiwa-vision-grasp")
CWD = ROOT / "Code" / "robot" / "libiiwa"
LOG = ROOT / "captures" / "run02" / "grasp_run_execute.log"
SAFE_JOINTS = "125.91,16.28,7.48,-85.36,150.25,-79.18,-90.0"

cmd = [sys.executable, "grasp_run.py",
       "--target", "../../../captures/run02/target_mainchain.json",
       "--execute", "--group", "固定",
       "--home-joints", SAFE_JOINTS,
       "--log", "../../../trials.csv",
       "--note", "主链路自动复位后重抓;27度实测姿态;provisional外参",
       "--connect-timeout", "300"]

p = subprocess.Popen(cmd, cwd=str(CWD), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                     errors="replace", bufsize=0)
lines, buf, sent = [], "", False
try:
    while True:
        ch = p.stdout.read(1)
        if not ch:
            break
        lines.append(ch)
        sys.stdout.write(ch)
        sys.stdout.flush()
        if not sent:
            buf = (buf + ch)[-200:]
            if "输入 RUN" in buf:
                p.stdin.write("RUN\n")
                p.stdin.flush()
                sent = True
                sys.stdout.write("\n>>> 发送 RUN 确认（随后自动 PTP 复位到起点再抓取）\n")
                sys.stdout.flush()
    p.wait()
finally:
    LOG.write_text("".join(lines), encoding="utf-8")
    print(f"\nEXIT {p.returncode} RUN_SENT {sent}", flush=True)
