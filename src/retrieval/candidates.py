from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SegmentCandidate:
    sample_id: str
    qid: str | int
    video_id: str
    query: str
    start: float
    end: float
    retrieval_score: float
    source_rank: int
    video_duration: float | None = None
    features: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_window(self, score: float | None = None) -> list[float]:
        window_score = self.retrieval_score if score is None else score
        return [self.start, self.end, window_score]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "qid": self.qid,
            "video_id": self.video_id,
            "query": self.query,
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "retrieval_score": self.retrieval_score,
            "source_rank": self.source_rank,
            "video_duration": self.video_duration,
            "features": self.features,
            "metadata": self.metadata,
        }
