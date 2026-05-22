import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.pipeline import PipelineConfig, VideoEditingPipeline


DEFAULT_TEXT = "帮我剪一个 30 秒小红书风格短视频，开头要有冲突感，重点突出 AI 工具提升创作效率。"
DEFAULT_FEEDBACK = "再短一点，开头更抓人，保留第一段，换掉第二段。"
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
    / "pipeline_demo.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full video editing agent demo.")
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--feedback", default=DEFAULT_FEEDBACK)
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--split", default="val")
    parser.add_argument("--qid", type=str, default=None)
    parser.add_argument("--candidate-top-k", type=int, default=10)
    parser.add_argument("--pred-path", type=Path, default=DEFAULT_PRED_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        split=args.split,
        qid=args.qid,
        candidate_top_k=args.candidate_top_k,
    )
    feedback = None if args.no_feedback else args.feedback
    payload = VideoEditingPipeline(pred_path=args.pred_path, config=config).run(
        instruction=args.text,
        feedback=feedback,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\nSaved pipeline demo: {args.output}")


if __name__ == "__main__":
    main()
