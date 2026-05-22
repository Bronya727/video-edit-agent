from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agent.revision import TimelineReviser
from src.datasets.qvhighlights import QVHighlightsLoader
from src.generation.timeline import TimelineGenerator
from src.generation.validator import validate_timeline
from src.nlu.instruction_parser import RuleBasedInstructionParser
from src.nlu.query_expansion import QueryExpander
from src.ranking.reranker import SegmentReranker
from src.retrieval.prediction_backend import PredictionRetrievalBackend


@dataclass(frozen=True)
class PipelineConfig:
    split: str = "val"
    qid: str | None = None
    candidate_top_k: int = 10


def choose_sample(samples: list[dict[str, Any]], qid: str | None) -> dict[str, Any]:
    if qid is None:
        return samples[0]
    for sample in samples:
        if str(sample["qid"]) == str(qid):
            return sample
    raise ValueError(f"qid not found in split: {qid}")


def summarize_sample(sample: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": sample["sample_id"],
        "qid": sample["qid"],
        "video_id": sample["video_id"],
        "query": sample["query"],
        "duration": sample["duration"],
    }


class VideoEditingPipeline:
    def __init__(self, pred_path: str | Path, config: PipelineConfig | None = None) -> None:
        self.pred_path = Path(pred_path)
        self.config = config or PipelineConfig()
        self.parser = RuleBasedInstructionParser()
        self.expander = QueryExpander()
        self.loader = QVHighlightsLoader()
        self.backend = PredictionRetrievalBackend(self.pred_path)
        self.reranker = SegmentReranker()
        self.generator = TimelineGenerator()
        self.reviser = TimelineReviser()

    def run(self, instruction: str, feedback: str | None = None) -> dict[str, Any]:
        intent = self.parser.parse(instruction)
        query_expansion = self.expander.expand(intent)
        samples = self.loader.load(self.config.split)
        sample = choose_sample(samples, self.config.qid)
        candidates = self.backend.retrieve(sample, top_k=self.config.candidate_top_k)
        ranked_segments = self.reranker.rerank(candidates)
        timeline_result = self.generator.generate(intent, ranked_segments)
        validation = validate_timeline(timeline_result)

        payload: dict[str, Any] = {
            "instruction": instruction,
            "pipeline_steps": [
                "parse_instruction",
                "expand_query",
                "retrieve_segments",
                "rerank_segments",
                "generate_timeline",
                "validate_timeline",
            ],
            "config": {
                "split": self.config.split,
                "qid": self.config.qid,
                "candidate_top_k": self.config.candidate_top_k,
                "prediction_path": str(self.pred_path),
            },
            "intent": intent,
            "query_expansion": query_expansion,
            "sample": summarize_sample(sample),
            "retrieval": {
                "num_candidates": len(candidates),
                "top_candidates": [candidate.to_dict() for candidate in candidates[:5]],
            },
            "rerank": {
                "num_ranked_segments": len(ranked_segments),
                "top_ranked_segments": [segment.to_dict() for segment in ranked_segments[:5]],
            },
            "timeline_result": timeline_result,
            "validation": validation,
        }

        if feedback:
            revision = self.reviser.revise(
                timeline_payload=timeline_result,
                feedback=feedback,
                ranked_segments=ranked_segments,
            )
            payload["feedback"] = feedback
            payload["pipeline_steps"].append("revise_timeline")
            payload["revision"] = revision

        return payload
