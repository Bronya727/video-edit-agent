import copy
import re
from dataclasses import dataclass, field
from typing import Any

from src.generation.timeline import TimelineSegment, trim_candidate_for_role
from src.generation.validator import validate_timeline
from src.ranking.reranker import RankedSegment


ORDINALS = {
    "一": 0,
    "1": 0,
    "第一": 0,
    "二": 1,
    "2": 1,
    "第二": 1,
    "三": 2,
    "3": 2,
    "第三": 2,
    "四": 3,
    "4": 3,
    "第四": 3,
    "五": 4,
    "5": 4,
    "第五": 4,
}


@dataclass(frozen=True)
class RevisionInstruction:
    feedback: str
    target_duration: int | None = None
    shorten_ratio: float | None = None
    strengthen_hook: bool = False
    platform: str | None = None
    avoid_hard_sell: bool = False
    lock_indices: list[int] = field(default_factory=list)
    replace_indices: list[int] = field(default_factory=list)
    operations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feedback": self.feedback,
            "target_duration": self.target_duration,
            "shorten_ratio": self.shorten_ratio,
            "strengthen_hook": self.strengthen_hook,
            "platform": self.platform,
            "avoid_hard_sell": self.avoid_hard_sell,
            "lock_indices": self.lock_indices,
            "replace_indices": self.replace_indices,
            "operations": self.operations,
        }


class RevisionParser:
    def parse(self, feedback: str, current_duration: float | None = None) -> RevisionInstruction:
        lowered = feedback.lower()
        operations = []
        target_duration = self._parse_duration(lowered)
        shorten_ratio = None

        if target_duration is not None:
            operations.append("set_duration")
        elif any(token in lowered for token in ["再短", "短一点", "缩短", "shorter"]):
            shorten_ratio = 0.8
            if current_duration:
                target_duration = max(3, int(round(current_duration * shorten_ratio)))
            operations.append("shorten")
        elif any(token in lowered for token in ["长一点", "更长", "longer"]):
            shorten_ratio = 1.2
            if current_duration:
                target_duration = int(round(current_duration * shorten_ratio))
            operations.append("lengthen")

        strengthen_hook = any(
            token in lowered for token in ["开头更抓人", "更抓人", "冲突", "hook", "痛点"]
        )
        if strengthen_hook:
            operations.append("strengthen_hook")

        platform = None
        if "小红书" in lowered:
            platform = "xiaohongshu"
            operations.append("update_platform")
        elif "抖音" in lowered or "douyin" in lowered or "tiktok" in lowered:
            platform = "douyin"
            operations.append("update_platform")

        avoid_hard_sell = any(token in lowered for token in ["不要太营销", "别太营销", "不营销"])
        if avoid_hard_sell:
            operations.append("avoid_hard_sell")

        lock_indices = self._parse_indices(lowered, ["保留", "锁定", "keep", "lock"])
        replace_indices = self._parse_indices(lowered, ["换掉", "替换", "不要", "replace"])
        if lock_indices:
            operations.append("lock_segments")
        if replace_indices:
            operations.append("replace_segments")

        return RevisionInstruction(
            feedback=feedback,
            target_duration=target_duration,
            shorten_ratio=shorten_ratio,
            strengthen_hook=strengthen_hook,
            platform=platform,
            avoid_hard_sell=avoid_hard_sell,
            lock_indices=lock_indices,
            replace_indices=replace_indices,
            operations=operations,
        )

    @staticmethod
    def _parse_duration(text: str) -> int | None:
        if "半分钟" in text:
            return 30
        minute_match = re.search(r"(\d+(?:\.\d+)?)\s*(分钟|min|minute|minutes)", text)
        if minute_match:
            return int(round(float(minute_match.group(1)) * 60))
        second_match = re.search(r"(\d+(?:\.\d+)?)\s*(秒|s|sec|second|seconds)", text)
        if second_match:
            return int(round(float(second_match.group(1))))
        return None

    @staticmethod
    def _parse_indices(text: str, verbs: list[str]) -> list[int]:
        indices = []
        clauses = re.split(r"[，,。.;；]", text)
        for clause in clauses:
            if not any(verb in clause for verb in verbs):
                continue
            for token, index in ORDINALS.items():
                if f"第{token}段" in clause or f"{token}段" in clause:
                    indices.append(index)
        return sorted(set(indices))


def timeline_segment_from_dict(segment: dict[str, Any]) -> TimelineSegment:
    return TimelineSegment(
        start=float(segment["start"]),
        end=float(segment["end"]),
        role=str(segment["role"]),
        score=float(segment.get("score", 0.0)),
        reason=str(segment.get("reason", "")),
        video_id=str(segment.get("video_id", "")),
        source_rank=int(segment.get("source_rank", -1)),
    )


def overlaps_existing(start: float, end: float, segments: list[dict[str, Any]], skip_index: int | None = None) -> bool:
    for idx, segment in enumerate(segments):
        if skip_index is not None and idx == skip_index:
            continue
        overlap = max(0.0, min(end, float(segment["end"])) - max(start, float(segment["start"])))
        if overlap > 0:
            return True
    return False


class TimelineReviser:
    def revise(
        self,
        timeline_payload: dict[str, Any],
        feedback: str,
        ranked_segments: list[RankedSegment] | None = None,
    ) -> dict[str, Any]:
        revised = copy.deepcopy(timeline_payload)
        current_duration = float(revised.get("total_duration") or 0.0)
        instruction = RevisionParser().parse(feedback, current_duration=current_duration)

        revised.setdefault("user_intent", {})
        if instruction.target_duration is not None:
            revised["user_intent"]["target_duration"] = instruction.target_duration
        if instruction.platform:
            revised["user_intent"]["platform"] = instruction.platform
        if instruction.avoid_hard_sell:
            revised["user_intent"].setdefault("constraints", {})
            revised["user_intent"]["constraints"]["avoid_hard_sell"] = True

        locked = set(instruction.lock_indices)
        timeline = revised.get("timeline") or []
        if instruction.replace_indices and ranked_segments:
            for index in instruction.replace_indices:
                if index not in locked:
                    self._replace_segment(timeline, index, ranked_segments)

        if instruction.strengthen_hook and ranked_segments:
            hook_index = next((idx for idx, item in enumerate(timeline) if item.get("role") == "hook"), 0)
            if hook_index not in locked:
                self._replace_segment(timeline, hook_index, ranked_segments, preferred_role="hook")

        if instruction.target_duration is not None:
            self._fit_duration(timeline, instruction.target_duration, locked)

        revised["timeline"] = timeline
        revised["total_duration"] = round(
            sum(max(0.0, float(item["end"]) - float(item["start"])) for item in timeline),
            3,
        )
        revised["title"] = self._revise_title(revised)
        revised["tags"] = self._revise_tags(revised)
        revised["summary"] = self._revise_summary(revised, feedback)
        validation = validate_timeline(revised)

        return {
            "revision_instruction": instruction.to_dict(),
            "timeline_result": revised,
            "validation": validation,
        }

    def _replace_segment(
        self,
        timeline: list[dict[str, Any]],
        index: int,
        ranked_segments: list[RankedSegment],
        preferred_role: str | None = None,
    ) -> bool:
        if index < 0 or index >= len(timeline):
            return False

        old_segment = timeline[index]
        role = preferred_role or old_segment.get("role", "key_point")
        target_duration = max(2.0, float(old_segment["end"]) - float(old_segment["start"]))
        old_source_rank = int(old_segment.get("source_rank", -1))
        used_source_ranks = {
            int(segment.get("source_rank", -1))
            for idx, segment in enumerate(timeline)
            if idx != index
        }

        for ranked_segment in ranked_segments:
            candidate = ranked_segment.candidate
            if candidate.source_rank == old_source_rank:
                continue
            if candidate.source_rank in used_source_ranks:
                continue
            start, end = trim_candidate_for_role(ranked_segment, role, target_duration)
            if end - start < 1.0:
                continue
            if overlaps_existing(start, end, timeline, skip_index=index):
                continue
            timeline[index] = {
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
                "role": role,
                "score": ranked_segment.final_score,
                "reason": f"根据反馈替换为更适合“{role}”的片段，综合得分 {ranked_segment.final_score:.3f}。",
                "video_id": candidate.video_id,
                "source_rank": candidate.source_rank,
            }
            return True
        return False

    @staticmethod
    def _fit_duration(timeline: list[dict[str, Any]], target_duration: float, locked: set[int]) -> None:
        current_duration = sum(float(item["end"]) - float(item["start"]) for item in timeline)
        if current_duration <= 0 or current_duration <= target_duration:
            return

        min_duration = 1.5
        adjustable_indices = [idx for idx in range(len(timeline)) if idx not in locked]
        capacities = {}
        for idx in adjustable_indices:
            segment = timeline[idx]
            duration = float(segment["end"]) - float(segment["start"])
            capacities[idx] = max(0.0, duration - min_duration)

        shrink_needed = current_duration - target_duration
        total_capacity = sum(capacities.values())
        if total_capacity > 0:
            shrink_amount = min(shrink_needed, total_capacity)
            for idx in adjustable_indices:
                capacity = capacities[idx]
                if capacity <= 0:
                    continue
                segment = timeline[idx]
                duration = float(segment["end"]) - float(segment["start"])
                shrink = shrink_amount * (capacity / total_capacity)
                new_duration = max(min_duration, duration - shrink)
                if segment.get("role") == "conclusion":
                    segment["start"] = round(float(segment["end"]) - new_duration, 3)
                else:
                    segment["end"] = round(float(segment["start"]) + new_duration, 3)
                segment["duration"] = round(float(segment["end"]) - float(segment["start"]), 3)

        current_duration = sum(float(item["end"]) - float(item["start"]) for item in timeline)
        while current_duration - target_duration > 2.0:
            removable_indices = [
                idx for idx in range(len(timeline)) if idx not in locked and len(timeline) > 1
            ]
            if not removable_indices:
                break
            remove_idx = min(removable_indices, key=lambda idx: float(timeline[idx].get("score", 0.0)))
            current_duration -= float(timeline[remove_idx]["end"]) - float(timeline[remove_idx]["start"])
            timeline.pop(remove_idx)
            locked = {idx - 1 if idx > remove_idx else idx for idx in locked if idx != remove_idx}

    @staticmethod
    def _revise_tags(payload: dict[str, Any]) -> list[str]:
        intent = payload.get("user_intent") or {}
        tags = []
        if intent.get("platform"):
            tags.append(str(intent["platform"]))
        if intent.get("style"):
            tags.append(str(intent["style"]))
        tags.extend(str(keyword) for keyword in intent.get("keywords") or [])
        if intent.get("constraints", {}).get("avoid_hard_sell"):
            tags.append("non_marketing")
        return list(dict.fromkeys(tags))[:8]

    @staticmethod
    def _revise_title(payload: dict[str, Any]) -> str:
        intent = payload.get("user_intent") or {}
        focus = intent.get("focus") or "视频核心内容"
        if intent.get("constraints", {}).get("avoid_hard_sell"):
            return f"{focus}的真实体验"
        if intent.get("platform") == "xiaohongshu":
            return f"{focus}，真的有用吗？"
        if intent.get("platform") == "douyin":
            return f"{focus}的高光瞬间"
        return payload.get("title") or str(focus)

    @staticmethod
    def _revise_summary(payload: dict[str, Any], feedback: str) -> str:
        focus = (payload.get("user_intent") or {}).get("focus") or "用户需求"
        duration = payload.get("total_duration", 0)
        return f"已根据反馈“{feedback}”调整 timeline，围绕“{focus}”组织片段，总时长约 {duration:.1f} 秒。"
