import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from bench_score import load


def test_load_uses_numeric_record_collision_suffix(tmp_path: Path):
    older = tmp_path / "task_s1-20261218T100000-2"
    newer = tmp_path / "task_s1-20261218T100000-10"
    older.mkdir()
    newer.mkdir()
    (older / "result.json").write_text(json.dumps({"task": "task", "seed": 1, "success": True, "end": "finish"}))
    (newer / "result.json").write_text(json.dumps({"task": "task", "seed": 1, "success": False, "end": "time_limit"}))

    assert load(str(tmp_path))[("task", 1)]["success"] is False
