from dataclasses import dataclass
from typing import Any

from src.ranking.editability import compute_editability
from src.retrieval.candidates import SegmentCandidate


@dataclass(frozen=True)
class RerankWeights:
    query_relevance: float = 0.35
    highlight: float = 0.25
    role: float = 0.20
    editability: float = 0.15
    visual_audio: float = 0.05


def infer_role_score(candidate: SegmentCandidate) -> float:
    query = candidate.query.lower()
    if any(token in query for token in ("opening", "beginning", "start", "hook")):
        if candidate.video_duration:
            position = candidate.start / candidate.video_duration
            return 1.0 if position <= 0.35 else 0.45
    if any(token in query for token in ("ending", "conclusion", "final")):
        if candidate.video_duration:
            position = candidate.end / candidate.video_duration
            return 1.0 if position >= 0.65 else 0.45
    return 0.5


@dataclass(frozen=True)
class RankedSegment:
    candidate: SegmentCandidate
    final_score: float
    score_breakdown: dict[str, float]

    def to_prediction_window(self) -> list[float]:
        return [self.candidate.start, self.candidate.end, self.final_score]

    def to_dict(self) -> dict[str, Any]:
        payload = self.candidate.to_dict()
        payload["final_score"] = self.final_score
        payload["score_breakdown"] = self.score_breakdown
        return payload


class SegmentReranker:
    def __init__(self, weights: RerankWeights | None = None) -> None:
        self.weights = weights or RerankWeights()

    def score(self, candidate: SegmentCandidate) -> RankedSegment:
        editability = compute_editability(candidate.start, candidate.end).to_dict()
        query_relevance = candidate.retrieval_score
        highlight = candidate.features.get("highlight_score", 0.5)
        role = infer_role_score(candidate)
        visual_audio = 0.5

        final_score = (
            self.weights.query_relevance * query_relevance
            + self.weights.highlight * highlight
            + self.weights.role * role
            + self.weights.editability * editability["editability_score"]
            + self.weights.visual_audio * visual_audio
        )
        breakdown = {
            "query_relevance": round(query_relevance, 6),
            "highlight": round(highlight, 6),
            "role": round(role, 6),
            "editability": round(editability["editability_score"], 6),
            "visual_audio": round(visual_audio, 6),
            "final_score": round(final_score, 6),
            **editability,
        }
        return RankedSegment(
            candidate=candidate,
            final_score=round(final_score, 6),
            score_breakdown=breakdown,
        )

    def rerank(
        self,
        candidates: list[SegmentCandidate],
        top_k: int | None = None,
    ) -> list[RankedSegment]:
        ranked = [self.score(candidate) for candidate in candidates]
        ranked.sort(key=lambda item: item.final_score, reverse=True)
        return ranked[:top_k] if top_k is not None else ranked
