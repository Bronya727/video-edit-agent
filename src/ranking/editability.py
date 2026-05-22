from dataclasses import dataclass


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def duration_score(duration: float) -> float:
    if duration <= 0:
        return 0.0
    if 4.0 <= duration <= 20.0:
        return 1.0
    if duration < 4.0:
        return clamp(duration / 4.0)
    if duration <= 45.0:
        return clamp(1.0 - (duration - 20.0) / 35.0)
    return 0.2


def boundary_score(start: float, end: float, clip_length: float = 2.0) -> float:
    def distance_to_boundary(value: float) -> float:
        remainder = value % clip_length
        return min(remainder, clip_length - remainder)

    max_distance = clip_length / 2.0
    avg_distance = (distance_to_boundary(start) + distance_to_boundary(end)) / 2.0
    return clamp(1.0 - avg_distance / max_distance)


def speech_continuity_score(duration: float) -> float:
    if duration < 2.0:
        return 0.35
    if duration <= 30.0:
        return 0.8
    return 0.65


def semantic_completeness_score(duration: float) -> float:
    if 8.0 <= duration <= 35.0:
        return 0.85
    if 4.0 <= duration < 8.0:
        return 0.65
    if 35.0 < duration <= 60.0:
        return 0.55
    return 0.4


@dataclass(frozen=True)
class EditabilityBreakdown:
    duration_score: float
    boundary_score: float
    speech_continuity_score: float
    semantic_completeness_score: float
    silence_penalty_score: float
    editability_score: float

    def to_dict(self) -> dict[str, float]:
        return {
            "duration_score": self.duration_score,
            "boundary_score": self.boundary_score,
            "speech_continuity_score": self.speech_continuity_score,
            "semantic_completeness_score": self.semantic_completeness_score,
            "silence_penalty_score": self.silence_penalty_score,
            "editability_score": self.editability_score,
        }


def compute_editability(start: float, end: float) -> EditabilityBreakdown:
    duration = max(0.0, end - start)
    duration_value = duration_score(duration)
    boundary_value = boundary_score(start, end)
    speech_value = speech_continuity_score(duration)
    semantic_value = semantic_completeness_score(duration)
    silence_value = 0.8

    final_score = (
        0.30 * duration_value
        + 0.25 * boundary_value
        + 0.20 * speech_value
        + 0.15 * semantic_value
        + 0.10 * silence_value
    )
    return EditabilityBreakdown(
        duration_score=round(duration_value, 6),
        boundary_score=round(boundary_value, 6),
        speech_continuity_score=round(speech_value, 6),
        semantic_completeness_score=round(semantic_value, 6),
        silence_penalty_score=round(silence_value, 6),
        editability_score=round(clamp(final_score), 6),
    )
