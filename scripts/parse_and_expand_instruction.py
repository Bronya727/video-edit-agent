import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlu.instruction_parser import RuleBasedInstructionParser
from src.nlu.query_expansion import QueryExpander


DEFAULT_TEXT = "帮我剪一个 30 秒小红书风格短视频，开头要有冲突感，重点突出 AI 工具提升创作效率。"

DEFAULT_OUTPUT_PATH = (
    Path(os.environ.get("VEA_DATA", "/home/wxr/project/video-edit-agent/data"))
    / "outputs"
    / "debug"
    / "instruction_parse_debug.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse and expand a video editing instruction.")
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    intent = RuleBasedInstructionParser().parse(args.text)
    expansion = QueryExpander().expand(intent)
    payload = {"intent": intent, "query_expansion": expansion}

    print(json.dumps(payload, ensure_ascii=False, indent=2))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved parse debug: {args.output}")


if __name__ == "__main__":
    main()
