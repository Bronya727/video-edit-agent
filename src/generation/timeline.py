from dataclasses import dataclass
from typing import Any

from src.ranking.reranker import RankedSegment


DEFAULT_ROLES = ["hook", "key_point", "conclusion"]
ROLE_NAMES = {
    "hook": "开头钩子",
    "key_point": "核心观点",
    "evidence": "论据支撑",
    "conclusion": "总结收尾",
}


@dataclass(frozen=True)
class TimelineSegment:
    start: float
    end: float
    role: str
    score: float
    reason: str
    video_id: str
    source_rank: int

    @property
    def duration(self) -> float:
        return round(max(0.0, self.end - self.start), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": self.duration,
            "role": self.role,
            "score": round(self.score, 6),
            "reason": self.reason,
            "video_id": self.video_id,
            "source_rank": self.source_rank,
        }


def overlaps_any(start: float, end: float, segments: list[TimelineSegment]) -> bool:
    return any(max(0.0, min(end, segment.end) - max(start, segment.start)) > 0 for segment in segments)


def role_candidate_bonus(role: str, ranked_segment: RankedSegment) -> float:
    candidate = ranked_segment.candidate
    if not candidate.video_duration:
        return 0.0
    midpoint = (candidate.start + candidate.end) / 2.0
    position = midpoint / candidate.video_duration
    if role == "hook":
        return max(0.0, 1.0 - position)
    if role == "conclusion":
        return max(0.0, position)
    return 0.5


def trim_candidate_for_role(
    ranked_segment: RankedSegment,
    role: str,
    target_duration: float,
) -> tuple[float, float]:
    candidate = ranked_segment.candidate
    available_duration = max(0.0, candidate.end - candidate.start)
    clip_duration = min(available_duration, target_duration)
    if available_duration <= clip_duration:
        return candidate.start, candidate.end

    if role == "hook":
        start = candidate.start
        end = start + clip_duration
    elif role == "conclusion":
        end = candidate.end
        start = end - clip_duration
    else:
        midpoint = (candidate.start + candidate.end) / 2.0
        start = max(candidate.start, midpoint - clip_duration / 2.0)
        end = start + clip_duration
        if end > candidate.end:
            end = candidate.end
            start = end - clip_duration
    return round(start, 3), round(end, 3)


class TimelineGenerator:
    def __init__(self, min_segment_duration: float = 2.0, max_segment_duration: float = 12.0) -> None:
        self.min_segment_duration = min_segment_duration
        self.max_segment_duration = max_segment_duration

    def generate(
        self,
        intent: dict[str, Any],
        ranked_segments: list[RankedSegment],
    ) -> dict[str, Any]:
        target_duration = float(intent.get("target_duration") or 30)
        roles = intent.get("required_roles") or DEFAULT_ROLES
        roles = [role for role in roles if role in ROLE_NAMES] or DEFAULT_ROLES
        per_role_duration = min(
            self.max_segment_duration,
            max(self.min_segment_duration, target_duration / max(1, len(roles))),
        )

        selected: list[TimelineSegment] = []
        used_source_ranks = set()
        for role in roles:
            segment = self._select_for_role(
                role=role,
                ranked_segments=ranked_segments,
                selected=selected,
                used_source_ranks=used_source_ranks,
                clip_duration=per_role_duration,
            )
            if segment:
                selected.append(segment)
                used_source_ranks.add(segment.source_rank)

        remaining_duration = target_duration - sum(segment.duration for segment in selected)
        while remaining_duration >= self.min_segment_duration:
            segment = self._select_for_role(
                role="key_point",
                ranked_segments=ranked_segments,
                selected=selected,
                used_source_ranks=used_source_ranks,
                clip_duration=min(per_role_duration, remaining_duration),
            )
            if not segment:
                break
            selected.append(segment)
            used_source_ranks.add(segment.source_rank)
            remaining_duration = target_duration - sum(item.duration for item in selected)

        timeline = [segment.to_dict() for segment in selected]
        total_duration = round(sum(segment["duration"] for segment in timeline), 3)
        return {
            "user_intent": intent,
            "timeline": timeline,
            "total_duration": total_duration,
            "title": self._make_title(intent),
            "tags": self._make_tags(intent),
            "summary": self._make_summary(intent, total_duration),
        }

    def _select_for_role(
        self,
        role: str,
        ranked_segments: list[RankedSegment],
        selected: list[TimelineSegment],
        used_source_ranks: set[int],
        clip_duration: float,
    ) -> TimelineSegment | None:
        candidates = sorted(
            ranked_segments,
            key=lambda item: item.final_score + 0.08 * role_candidate_bonus(role, item),
            reverse=True,
        )
        for ranked_segment in candidates:
            candidate = ranked_segment.candidate
            if candidate.source_rank in used_source_ranks:
                continue
            start, end = trim_candidate_for_role(ranked_segment, role, clip_duration)
            if end - start < self.min_segment_duration:
                continue
            if overlaps_any(start, end, selected):
                continue
            return TimelineSegment(
                start=start,
                end=end,
                role=role,
                score=ranked_segment.final_score,
                reason=self._make_reason(role, ranked_segment),
                video_id=candidate.video_id,
                source_rank=candidate.source_rank,
            )
        return None

    @staticmethod
    def _make_reason(role: str, ranked_segment: RankedSegment) -> str:
        role_name = ROLE_NAMES.get(role, role)
        score = ranked_segment.final_score
        highlight = ranked_segment.score_breakdown.get("highlight", 0.0)
        editability = ranked_segment.score_breakdown.get("editability", 0.0)
        return (
            f"该片段适合作为{role_name}，综合得分 {score:.3f}，"
            f"高光相关性 {highlight:.3f}，可剪辑性 {editability:.3f}。"
        )

    @staticmethod
    def _make_title(intent: dict[str, Any]) -> str:
        focus = intent.get("focus") or "视频核心内容"
        platform = intent.get("platform")
        if platform == "xiaohongshu":
            return f"{focus}，真的能提升效率吗？"
        if platform == "douyin":
            return f"{focus}的关键瞬间"
        return str(focus)

    @staticmethod
    def _make_tags(intent: dict[str, Any]) -> list[str]:
        tags = []
        if intent.get("platform"):
            tags.append(str(intent["platform"]))
        if intent.get("style"):
            tags.append(str(intent["style"]))
        tags.extend(str(keyword) for keyword in intent.get("keywords") or [])
        return tags[:8]

    @staticmethod
    def _make_summary(intent: dict[str, Any], total_duration: float) -> str:
        focus = intent.get("focus") or intent.get("original_text") or "用户需求"
        return f"该 timeline 围绕“{focus}”组织片段，总时长约 {total_duration:.1f} 秒。"
