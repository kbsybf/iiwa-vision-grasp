#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$BASH_SOURCE")/.." && pwd)"
if [[ -z "$CUDA_HOME" || ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  echo "Set CUDA_HOME to the CUDA 11.8 toolkit directory."
  exit 2
fi
python -c 'import sys, torch; assert sys.version_info[:2]==(3,9); assert torch.__version__.startswith("1.12.1+cu116"); assert torch.cuda.is_available(), "CUDA unavailable"'
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS=2
python -m pip install "numpy==1.23.3" "open3d==0.18.0" "opencv-python-headless==4.10.0.84" "safetensors==0.5.3" "matplotlib==3.8.4" "scipy==1.11.4" grasp-nms "setuptools<70" ninja
for module in pointnet2 knn; do
  (cd "$root/Software/GraspNet/graspnet-baseline/$module" && python setup.py build_ext --inplace)
done
python - "$root" <<'PY'
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
config = dict(distribution=os.environ.get('WSL_DISTRO_NAME', 'Ubuntu'),
              python_wsl=sys.executable,
              checkpoint='Models/graspnet/checkpoint-rs-mirror.safetensors')
(root/'Config/graspnet_runtime.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
PY
echo "GraspNet ready for Scripts/RUN_GRASPNET_DEMO.cmd"
