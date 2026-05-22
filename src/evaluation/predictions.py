import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PredictedWindow:
    start: float
    end: float
    score: float

    def to_list(self) -> list[float]:
        return [self.start, self.end, self.score]


@dataclass(frozen=True)
class QueryPrediction:
    qid: str | int
    video_id: str
    query: str | None
    pred_windows: list[PredictedWindow]
    pred_saliency_scores: list[float]
    raw: dict[str, Any]

    @property
    def sample_id(self) -> str:
        return make_sample_key(self.qid, self.video_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "qid": self.qid,
            "video_id": self.video_id,
            "query": self.query,
            "pred_windows": [window.to_list() for window in self.pred_windows],
            "pred_saliency_scores": self.pred_saliency_scores,
            "raw": self.raw,
        }


def make_sample_key(qid: str | int, video_id: str) -> str:
    return f"{video_id}::{qid}"


class PredictionLoader:
    def load_jsonl(self, path: str | Path) -> list[dict[str, Any]]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Missing prediction file: {path}")

        items = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
                items.append(self.normalize_item(raw))
        return items

    def normalize_item(self, item: dict[str, Any]) -> dict[str, Any]:
        qid = item.get("qid")
        video_id = item.get("vid") or item.get("video_id")
        pred_windows_raw = item.get("pred_relevant_windows") or item.get("pred_windows")

        missing = [
            name
            for name, value in {
                "qid": qid,
                "vid": video_id,
                "pred_relevant_windows": pred_windows_raw,
            }.items()
            if value is None
        ]
        if missing:
            raise ValueError(f"Missing required prediction fields: {missing}. Item: {item}")

        pred_windows = [self._normalize_window(window) for window in pred_windows_raw]
        pred_windows.sort(key=lambda window: window.score, reverse=True)

        pred_saliency_scores = [
            float(score) for score in item.get("pred_saliency_scores", []) or []
        ]

        prediction = QueryPrediction(
            qid=qid,
            video_id=str(video_id),
            query=item.get("query"),
            pred_windows=pred_windows,
            pred_saliency_scores=pred_saliency_scores,
            raw=item,
        )
        return prediction.to_dict()

    @staticmethod
    def _normalize_window(window: list[Any] | tuple[Any, ...]) -> PredictedWindow:
        if len(window) < 2:
            raise ValueError(f"Prediction window must contain at least start/end: {window}")
        start = float(window[0])
        end = float(window[1])
        score = float(window[2]) if len(window) >= 3 else 0.0
        if end < start:
            raise ValueError(f"Prediction window end is before start: {window}")
        return PredictedWindow(start=start, end=end, score=score)
