import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.qvhighlights import QVHighlightsLoader
from src.generation.timeline import TimelineGenerator
from src.generation.validator import validate_timeline
from src.nlu.instruction_parser import RuleBasedInstructionParser
from src.nlu.query_expansion import QueryExpander
from src.ranking.reranker import SegmentReranker
from src.retrieval.prediction_backend import PredictionRetrievalBackend


DEFAULT_TEXT = "帮我剪一个 30 秒小红书风格短视频，开头要有冲突感，重点突出 AI 工具提升创作效率。"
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
    / "timeline_demo.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a demo editing timeline.")
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--split", default="val")
    parser.add_argument("--qid", type=str, default=None)
    parser.add_argument("--pred-path", type=Path, default=DEFAULT_PRED_PATH)
    parser.add_argument("--candidate-top-k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def choose_sample(samples: list[dict], qid: str | None) -> dict:
    if qid is None:
        return samples[0]
    for sample in samples:
        if str(sample["qid"]) == str(qid):
            return sample
    raise ValueError(f"qid not found in split: {qid}")


def main() -> None:
    args = parse_args()
    intent = RuleBasedInstructionParser().parse(args.text)
    expansion = QueryExpander().expand(intent)

    samples = QVHighlightsLoader().load(args.split)
    sample = choose_sample(samples, args.qid)
    backend = PredictionRetrievalBackend(args.pred_path)
    candidates = backend.retrieve(sample, top_k=args.candidate_top_k)
    ranked_segments = SegmentReranker().rerank(candidates)
    timeline = TimelineGenerator().generate(intent, ranked_segments)
    validation = validate_timeline(timeline)

    payload = {
        "instruction": args.text,
        "query_expansion": expansion,
        "sample": {
            "sample_id": sample["sample_id"],
            "qid": sample["qid"],
            "video_id": sample["video_id"],
            "query": sample["query"],
            "duration": sample["duration"],
        },
        "timeline_result": timeline,
        "validation": validation,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\nSaved timeline demo: {args.output}")


if __name__ == "__main__":
    main()
