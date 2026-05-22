from typing import Any


def validate_timeline(payload: dict[str, Any]) -> dict[str, Any]:
    errors = []
    warnings = []
    intent = payload.get("user_intent") or {}
    timeline = payload.get("timeline") or []
    target_duration = intent.get("target_duration")

    if not timeline:
        errors.append("timeline is empty")

    total_duration = 0.0
    seen_roles = set()
    for idx, segment in enumerate(timeline):
        for field in ("start", "end", "role", "score", "reason"):
            if field not in segment:
                errors.append(f"segment[{idx}] missing field: {field}")
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", 0.0))
        if end <= start:
            errors.append(f"segment[{idx}] end must be greater than start")
        if start < 0:
            errors.append(f"segment[{idx}] start is negative")
        duration = max(0.0, end - start)
        if duration < 1.0:
            warnings.append(f"segment[{idx}] is very short: {duration:.3f}s")
        if duration > 30.0:
            warnings.append(f"segment[{idx}] is long for short-video editing: {duration:.3f}s")
        total_duration += duration
        if segment.get("role"):
            seen_roles.add(segment["role"])

    for i, first in enumerate(timeline):
        for j, second in enumerate(timeline[i + 1 :], start=i + 1):
            if first.get("video_id") != second.get("video_id"):
                continue
            overlap = max(
                0.0,
                min(float(first["end"]), float(second["end"]))
                - max(float(first["start"]), float(second["start"])),
            )
            if overlap > 0:
                errors.append(f"segment[{i}] overlaps segment[{j}] by {overlap:.3f}s")

    required_roles = set(intent.get("required_roles") or [])
    missing_roles = sorted(required_roles - seen_roles)
    if missing_roles:
        warnings.append(f"missing requested roles: {missing_roles}")

    if target_duration:
        target_duration = float(target_duration)
        diff = abs(total_duration - target_duration)
        tolerance = max(3.0, 0.2 * target_duration)
        if diff > tolerance:
            warnings.append(
                f"timeline duration {total_duration:.3f}s differs from target "
                f"{target_duration:.3f}s by {diff:.3f}s"
            )

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "stats": {
            "num_segments": len(timeline),
            "total_duration": round(total_duration, 3),
            "roles": sorted(seen_roles),
        },
    }
