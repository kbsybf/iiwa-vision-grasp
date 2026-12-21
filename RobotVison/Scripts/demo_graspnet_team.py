import subprocess
from datetime import datetime
from graspnet_runtime import ROOT, command

if __name__ == '__main__':
    output = ROOT / 'Results' / datetime.now().strftime('graspnet_demo_%Y%m%d_%H%M%S_%f')
    raise SystemExit(subprocess.call(command(output, official_demo=True)))
