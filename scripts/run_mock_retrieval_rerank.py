import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.qvhighlights import QVHighlightsLoader
from src.ranking.reranker import SegmentReranker
from src.retrieval.prediction_backend import PredictionRetrievalBackend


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
    / "mock_rerank_val_preds.jsonl"
)

DEFAULT_DEBUG_PATH = (
    Path(os.environ.get("VEA_DATA", "/home/wxr/project/video-edit-agent/data"))
    / "outputs"
    / "debug"
    / "mock_rerank_debug_samples.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run mock retrieval and reranking.")
    parser.add_argument("--split", default="val")
    parser.add_argument("--pred-path", type=Path, default=DEFAULT_PRED_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--debug-output", type=Path, default=DEFAULT_DEBUG_PATH)
    parser.add_argument("--candidate-top-k", type=int, default=10)
    parser.add_argument("--output-top-k", type=int, default=10)
    parser.add_argument("--debug-samples", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = QVHighlightsLoader().load(args.split)
    backend = PredictionRetrievalBackend(args.pred_path)
    reranker = SegmentReranker()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.debug_output.parent.mkdir(parents=True, exist_ok=True)

    num_with_candidates = 0
    debug_samples = []
    with args.output.open("w", encoding="utf-8") as f:
        for sample in samples:
            candidates = backend.retrieve(sample, top_k=args.candidate_top_k)
            ranked_segments = reranker.rerank(candidates, top_k=args.output_top_k)
            if ranked_segments:
                num_with_candidates += 1

            prediction = backend.get_prediction(sample) or {}
            item = {
                "qid": sample["qid"],
                "query": sample["query"],
                "vid": sample["video_id"],
                "pred_relevant_windows": [
                    segment.to_prediction_window() for segment in ranked_segments
                ],
                "pred_saliency_scores": prediction.get("pred_saliency_scores", []),
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

            if len(debug_samples) < args.debug_samples:
                debug_samples.append(
                    {
                        "sample": {
                            key: value
                            for key, value in sample.items()
                            if key in {"sample_id", "qid", "video_id", "query", "duration"}
                        },
                        "ranked_segments": [segment.to_dict() for segment in ranked_segments],
                    }
                )

    with args.debug_output.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "split": args.split,
                "source_prediction_path": str(args.pred_path),
                "output_prediction_path": str(args.output),
                "num_samples": len(samples),
                "num_with_candidates": num_with_candidates,
                "candidate_top_k": args.candidate_top_k,
                "output_top_k": args.output_top_k,
                "debug_samples": debug_samples,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Samples: {len(samples)}")
    print(f"Samples with candidates: {num_with_candidates}")
    print(f"Saved reranked predictions: {args.output}")
    print(f"Saved debug samples: {args.debug_output}")


if __name__ == "__main__":
    main()
