import json
import os
from pathlib import Path
from statistics import mean


DEFAULT_DATA_ROOT = (
    Path(os.environ.get("VEA_DATA", "/home/wxr/project/video-edit-agent/data"))
    / "qvhighlights"
    / "moment_detr"
    / "data"
)

OUTPUT_PATH = (
    Path(os.environ.get("VEA_DATA", "/home/wxr/project/video-edit-agent/data"))
    / "outputs"
    / "debug"
    / "qvh_debug_samples.json"
)

FILES = {
    "train": "highlight_train_release.jsonl",
    "val": "highlight_val_release.jsonl",
    "test": "highlight_test_release.jsonl",
    "test_with_gt": "highlight_test_with_gt.jsonl",
    "subs_train": "subs_train.jsonl",
}


def read_jsonl(path: Path) -> list[dict]:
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


def flatten_scores(scores):
    values = []
    for score in scores or []:
        if isinstance(score, list):
            values.extend(float(v) for v in score)
        elif isinstance(score, (int, float)):
            values.append(float(score))
    return values


def describe_numbers(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": round(mean(values), 4),
    }


def summarize_split(name: str, path: Path, items: list[dict]) -> dict:
    durations = [float(item["duration"]) for item in items if "duration" in item]
    window_counts = [len(item.get("relevant_windows") or []) for item in items]
    window_lengths = [
        float(end) - float(start)
        for item in items
        for start, end in item.get("relevant_windows") or []
    ]
    clip_counts = [len(item.get("relevant_clip_ids") or []) for item in items]
    score_values = [
        score
        for item in items
        for score in flatten_scores(item.get("saliency_scores") or [])
    ]
    key_sets = sorted({tuple(sorted(item.keys())) for item in items})

    summary = {
        "name": name,
        "path": str(path),
        "num_items": len(items),
        "key_sets": [list(keys) for keys in key_sets],
        "duration": describe_numbers(durations),
        "relevant_windows_per_item": describe_numbers(window_counts),
        "relevant_window_length": describe_numbers(window_lengths),
        "relevant_clip_ids_per_item": describe_numbers(clip_counts),
        "saliency_score_values": describe_numbers(score_values),
        "samples": items[:3],
    }
    return summary


def main() -> None:
    data_root = DEFAULT_DATA_ROOT
    print(f"Data root: {data_root}")
    if not data_root.exists():
        raise SystemExit(f"QVHighlights data root does not exist: {data_root}")

    all_summaries = {}
    debug_samples = {}

    for split, filename in FILES.items():
        path = data_root / filename
        print(f"\n[{split}] {path}")
        if not path.exists():
            raise SystemExit(f"Missing expected file: {path}")

        items = read_jsonl(path)
        summary = summarize_split(split, path, items)
        all_summaries[split] = summary
        debug_samples[split] = summary["samples"]

        print(f"items: {summary['num_items']}")
        print(f"keys: {summary['key_sets']}")
        print(f"duration: {summary['duration']}")
        print(f"relevant_windows/item: {summary['relevant_windows_per_item']}")
        print(f"relevant_window_length: {summary['relevant_window_length']}")
        print(f"relevant_clip_ids/item: {summary['relevant_clip_ids_per_item']}")
        print(f"saliency_score_values: {summary['saliency_score_values']}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "data_root": str(data_root),
        "summaries": {
            split: {k: v for k, v in summary.items() if k != "samples"}
            for split, summary in all_summaries.items()
        },
        "samples": debug_samples,
    }
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved debug samples: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
