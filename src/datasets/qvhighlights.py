import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SPLIT_FILES = {
    "train": "highlight_train_release.jsonl",
    "val": "highlight_val_release.jsonl",
    "test": "highlight_test_release.jsonl",
    "test_with_gt": "highlight_test_with_gt.jsonl",
    "subs_train": "subs_train.jsonl",
}


@dataclass(frozen=True)
class QVHighlightsSample:
    sample_id: str
    qid: str | int
    video_id: str
    query: str
    duration: float
    gt_windows: list[list[float]]
    relevant_clip_ids: list[int]
    saliency_scores: list[Any]
    raw: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "qid": self.qid,
            "video_id": self.video_id,
            "query": self.query,
            "duration": self.duration,
            "gt_windows": self.gt_windows,
            "relevant_clip_ids": self.relevant_clip_ids,
            "saliency_scores": self.saliency_scores,
            "raw": self.raw,
        }


class QVHighlightsLoader:
    def __init__(self, data_root: str | Path | None = None) -> None:
        if data_root is None:
            data_root = (
                Path(os.environ.get("VEA_DATA", "/home/wxr/project/video-edit-agent/data"))
                / "qvhighlights"
                / "moment_detr"
                / "data"
            )
        self.data_root = Path(data_root)

    def get_path(self, split: str) -> Path:
        if split not in SPLIT_FILES:
            available = ", ".join(sorted(SPLIT_FILES))
            raise ValueError(f"Unknown split {split!r}. Available splits: {available}")
        return self.data_root / SPLIT_FILES[split]

    def load_raw(self, split: str) -> list[dict[str, Any]]:
        path = self.get_path(split)
        if not path.exists():
            raise FileNotFoundError(f"Missing QVHighlights file: {path}")

        items = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
        return items

    def normalize_item(self, item: dict[str, Any]) -> dict[str, Any]:
        qid = item.get("qid")
        video_id = item.get("vid") or item.get("video_id")
        query = item.get("query")
        duration = item.get("duration")

        missing = [
            name
            for name, value in {
                "qid": qid,
                "vid": video_id,
                "query": query,
                "duration": duration,
            }.items()
            if value is None
        ]
        if missing:
            raise ValueError(f"Missing required QVHighlights fields: {missing}. Item: {item}")

        gt_windows = [
            [float(start), float(end)]
            for start, end in item.get("relevant_windows", []) or []
        ]
        relevant_clip_ids = [int(clip_id) for clip_id in item.get("relevant_clip_ids", []) or []]
        saliency_scores = item.get("saliency_scores", []) or []

        sample = QVHighlightsSample(
            sample_id=f"{video_id}::{qid}",
            qid=qid,
            video_id=str(video_id),
            query=str(query),
            duration=float(duration),
            gt_windows=gt_windows,
            relevant_clip_ids=relevant_clip_ids,
            saliency_scores=saliency_scores,
            raw=item,
        )
        return sample.to_dict()

    def load(self, split: str) -> list[dict[str, Any]]:
        return [self.normalize_item(item) for item in self.load_raw(split)]


def main() -> None:
    loader = QVHighlightsLoader()
    print(f"Data root: {loader.data_root}")
    for split in ("train", "val", "test", "test_with_gt", "subs_train"):
        items = loader.load(split)
        print(f"{split}: {len(items)} items")
        if items:
            sample = {k: v for k, v in items[0].items() if k != "raw"}
            print(json.dumps(sample, ensure_ascii=False, indent=2)[:1200])


if __name__ == "__main__":
    main()
