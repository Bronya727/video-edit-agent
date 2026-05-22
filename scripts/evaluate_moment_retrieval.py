import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.qvhighlights import QVHighlightsLoader
from src.evaluation.highlight import evaluate_highlight_detection
from src.evaluation.moment_retrieval import evaluate_moment_map, evaluate_recall_at_k
from src.evaluation.predictions import PredictionLoader


DEFAULT_PRED_PATH = (
    Path(os.environ.get("VEA_DATA", "/home/wxr/project/video-edit-agent/data"))
    / "qvhighlights"
    / "moment_detr"
    / "standalone_eval"
    / "sample_val_preds.jsonl"
)

DEFAULT_OUTPUT_PATH = (
    Path(os.environ.get("VEA_DATA", "/home/wxr/project/video-edit-agent/data"))
    / "outputs"
    / "debug"
    / "moment_retrieval_eval.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate QVHighlights moment retrieval.")
    parser.add_argument("--pred-path", type=Path, default=DEFAULT_PRED_PATH)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--iou-thresholds", type=float, nargs="+", default=[0.5, 0.7])
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    gt_samples = QVHighlightsLoader().load(args.split)
    predictions = PredictionLoader().load_jsonl(args.pred_path)
    recall_metrics = evaluate_recall_at_k(
        predictions=predictions,
        ground_truth_samples=gt_samples,
        ks=tuple(args.ks),
        iou_thresholds=tuple(args.iou_thresholds),
    )
    moment_map_metrics = evaluate_moment_map(
        predictions=predictions,
        ground_truth_samples=gt_samples,
    )
    highlight_metrics = evaluate_highlight_detection(
        predictions=predictions,
        ground_truth_samples=gt_samples,
    )

    brief = {}
    brief.update(moment_map_metrics["brief"])
    brief.update(highlight_metrics["brief"])

    print(f"Ground truth split: {args.split} ({len(gt_samples)} samples)")
    print(f"Predictions: {args.pred_path} ({len(predictions)} samples)")
    print(f"Evaluated pairs: {recall_metrics['num_evaluated']}")
    print("\nRecall@K:")
    for name, value in recall_metrics["recall"].items():
        print(f"{name}: {value['percent']}% ({value['hits']}/{value['total']})")

    print("\nBrief metrics:")
    for name in sorted(brief):
        print(f"{name}: {brief[name]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "split": args.split,
                "prediction_path": str(args.pred_path),
                "brief": brief,
                "recall_at_k": recall_metrics,
                "moment_retrieval": moment_map_metrics,
                "highlight_detection": highlight_metrics,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Saved metrics: {args.output}")


if __name__ == "__main__":
    main()
