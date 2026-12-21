"""Resolve the model interpreter independently of the camera interpreter."""
import json
from pathlib import Path

def model_python():
    root=Path(__file__).resolve().parent.parent
    config=root/'Config/model_runtime.json'
    if config.exists():
        return Path(json.loads(config.read_text(encoding='utf-8-sig'))['python'])
    return root/'.venv-pose310/Scripts/python.exe'
