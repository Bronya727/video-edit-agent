import math
from pathlib import Path
from typing import Any

from src.evaluation.predictions import PredictionLoader, make_sample_key
from src.retrieval.candidates import SegmentCandidate


def bounded_score(value: float) -> float:
    if 0.0 <= value <= 1.0:
        return value
    return 1.0 / (1.0 + math.exp(-value))


def minmax_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    min_value = min(values)
    max_value = max(values)
    if max_value == min_value:
        return [0.5 for _ in values]
    return [(value - min_value) / (max_value - min_value) for value in values]


def window_saliency_score(
    start: float,
    end: float,
    pred_saliency_scores: list[float],
    clip_length: float = 2.0,
) -> float:
    if not pred_saliency_scores or end <= start:
        return 0.5

    normalized_scores = minmax_normalize(pred_saliency_scores)
    clip_start = max(0, int(start // clip_length))
    clip_end = min(len(normalized_scores), int(math.ceil(end / clip_length)))
    if clip_end <= clip_start:
        return 0.5

    window_scores = normalized_scores[clip_start:clip_end]
    return sum(window_scores) / len(window_scores)


class PredictionRetrievalBackend:
    """Mock retrieval backend backed by a Moment-DETR prediction JSONL file."""

    def __init__(self, pred_path: str | Path) -> None:
        self.pred_path = Path(pred_path)
        self.predictions = PredictionLoader().load_jsonl(self.pred_path)
        self.sample_id_index = {item["sample_id"]: item for item in self.predictions}
        self.qid_index = {str(item["qid"]): item for item in self.predictions}

    def get_prediction(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        sample_id = sample.get("sample_id") or make_sample_key(
            sample["qid"], sample["video_id"]
        )
        return self.sample_id_index.get(sample_id) or self.qid_index.get(str(sample["qid"]))

    def retrieve(self, sample: dict[str, Any], top_k: int = 10) -> list[SegmentCandidate]:
        prediction = self.get_prediction(sample)
        if prediction is None:
            return []

        pred_saliency_scores = prediction.get("pred_saliency_scores") or []
        candidates = []
        for rank, window in enumerate(prediction["pred_windows"][:top_k], start=1):
            start, end, raw_score = float(window[0]), float(window[1]), float(window[2])
            features = {
                "raw_retrieval_score": raw_score,
                "highlight_score": window_saliency_score(start, end, pred_saliency_scores),
                "rank_score": 1.0 / rank,
            }
            candidates.append(
                SegmentCandidate(
                    sample_id=prediction["sample_id"],
                    qid=prediction["qid"],
                    video_id=prediction["video_id"],
                    query=prediction.get("query") or sample.get("query") or "",
                    start=start,
                    end=end,
                    retrieval_score=bounded_score(raw_score),
                    source_rank=rank,
                    video_duration=sample.get("duration"),
                    features=features,
                    metadata={"backend": "prediction_jsonl", "pred_path": str(self.pred_path)},
                )
            )
        return candidates
