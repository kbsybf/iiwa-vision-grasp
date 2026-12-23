"""回到 13:49 成功的原始命令：不带 --home-joints，起点校验通过才发 RUN。"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"d:/iiwa-vision-grasp")
CWD = ROOT / "Code" / "robot" / "libiiwa"
LOG = ROOT / "captures" / "run02" / "grasp_run_execute.log"

cmd = [sys.executable, "grasp_run.py",
       "--target", "../../../captures/run02/target_mainchain.json",
       "--execute", "--group", "固定",
       "--log", "../../../trials.csv",
       "--note", "主链路原始链路重抓;27度实测姿态;provisional外参",
       "--connect-timeout", "180"]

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
                sys.stdout.write("\n>>> 起点校验通过，发送 RUN 确认\n")
                sys.stdout.flush()
    p.wait()
finally:
    LOG.write_text("".join(lines), encoding="utf-8")
    print(f"\nEXIT {p.returncode} RUN_SENT {sent}", flush=True)
