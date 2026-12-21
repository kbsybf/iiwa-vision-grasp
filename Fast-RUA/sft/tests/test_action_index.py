import json

import pytest
import torch
from sft.action_index import write_index
from sft.data import Decisions


class Encoded(Decisions):
    """Use the trainer's actual row offsets without loading a processor."""

    def __getitem__(self, index):
        labels = torch.tensor([self.row(index)["labels"]])
        return {"labels": labels, "input_ids": labels.clamp_min(0)}


def test_index_matches_training_rows(tmp_path):
    first = {"id": "左", "images": ["left.jpg"], "labels": [-100, -100, 1], "meta": {"loss_weight": 0}}
    second = {"id": "right", "images": [], "labels": [-100, 2, 3, 4]}
    a = json.dumps(first, ensure_ascii=False).encode() + b"\r\n"
    b = json.dumps(second).encode()
    train = tmp_path / "train.jsonl"
    train.write_bytes(a + b"\n" + b)

    path = write_index(Encoded(train, processor=None))
    assert path == tmp_path / "train.index.jsonl"
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(e["offset"], e["bytes"]) for e in entries] == [(0, len(a)), (len(a) + 1, len(b))]
    assert [(e["images"], e["weight"], e["supervised_tokens"]) for e in entries] == [(1, 0, 1), (0, 1, 3)]
    assert Decisions(train, processor=None, length_index=path).grouping_lengths == [3, 4]
    with pytest.raises(FileExistsError):
        write_index(Encoded(train, processor=None))


def test_failed_index_leaves_no_partial_file(tmp_path):
    train = tmp_path / "train.jsonl"
    line = json.dumps({"id": "same", "images": [], "labels": [1]}) + "\n"
    train.write_text(line * 2)
    with pytest.raises(ValueError, match="Duplicate decision ID"):
        write_index(Encoded(train, processor=None))
    assert list(tmp_path.iterdir()) == [train]
