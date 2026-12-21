"""Build train.index.jsonl for newly exported robot-use decisions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sft.data import Decisions


def write_index(train: Decisions) -> Path:
    """Use the same image expansion and supervision boundary as training."""
    index = train.path.with_suffix(".index.jsonl")
    if index.exists():
        raise FileExistsError(index)

    seen = set()
    with TemporaryDirectory(dir=index.parent) as work:
        tmp = Path(work) / index.name
        with train.path.open("rb") as source, tmp.open("w", encoding="utf-8") as output:
            for i, offset in enumerate(train.offsets):
                source.seek(offset)
                line = source.readline()
                row = json.loads(line)
                if row["id"] in seen:
                    raise ValueError(f"Duplicate decision ID: {row['id']}")
                seen.add(row["id"])
                # Keep only the labels so image tensors can be freed before the next row.
                labels = train[i]["labels"]
                entry = {
                    "id": row["id"],
                    "offset": offset,
                    "bytes": len(line),
                    "total_tokens": labels.numel(),
                    "supervised_tokens": (labels != -100).sum().item(),
                    "images": len(row["images"]),
                    "weight": row.get("meta", {}).get("loss_weight", 1.0),
                }
                output.write(json.dumps(entry, ensure_ascii=False) + "\n")
        # Publish only after every decision has passed the training checks.
        index.hardlink_to(tmp)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Local processor directory used by the trainer")
    parser.add_argument("--max-length", type=int, default=139264)
    args = parser.parse_args()

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    train = Decisions(args.data_dir / "train.jsonl", processor, args.max_length)
    index = write_index(train)
    print(f"Indexed {len(train)} decisions in {index}")


if __name__ == "__main__":
    main()
