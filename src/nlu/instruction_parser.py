import re
from dataclasses import dataclass, field
from typing import Any


PLATFORM_ALIASES = {
    "xiaohongshu": ["小红书", "xiaohongshu", "rednote"],
    "douyin": ["抖音", "douyin", "tiktok", "tik tok"],
    "bilibili": ["b站", "bilibili", "哔哩哔哩"],
    "youtube": ["youtube", "油管"],
    "kuaishou": ["快手", "kuaishou"],
    "wechat_channels": ["视频号", "微信视频号"],
}

STYLE_PATTERNS = {
    "conflict_hook": ["冲突", "反差", "抓人", "钩子", "痛点", "开头吸引"],
    "tutorial": ["教程", "教学", "步骤", "怎么做", "讲解"],
    "knowledge": ["科普", "知识", "干货", "解释"],
    "product_demo": ["产品", "工具展示", "功能展示", "demo", "演示"],
    "vlog": ["vlog", "日常", "记录"],
    "summary": ["总结", "概括", "回顾"],
}

ROLE_PATTERNS = {
    "hook": ["开头", "前面", "抓人", "冲突", "痛点", "钩子", "吸引"],
    "key_point": ["重点", "核心", "突出", "亮点", "干货", "关键"],
    "evidence": ["案例", "数据", "证明", "对比", "例子"],
    "conclusion": ["结尾", "总结", "收尾", "结论"],
}

STOPWORDS = {
    "帮我",
    "剪",
    "一个",
    "一段",
    "视频",
    "短视频",
    "风格",
    "开头",
    "重点",
    "突出",
    "需要",
    "要有",
    "比较",
    "适合",
    "the",
    "a",
    "an",
    "and",
    "of",
    "to",
    "with",
}


@dataclass(frozen=True)
class UserIntent:
    original_text: str
    task: str = "short_video_generation"
    target_duration: int | None = None
    platform: str | None = None
    style: str | None = None
    focus: str | None = None
    required_roles: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "task": self.task,
            "target_duration": self.target_duration,
            "platform": self.platform,
            "style": self.style,
            "focus": self.focus,
            "required_roles": self.required_roles,
            "keywords": self.keywords,
            "constraints": self.constraints,
            "confidence": self.confidence,
        }


class RuleBasedInstructionParser:
    def parse(self, text: str) -> dict[str, Any]:
        normalized_text = self._normalize_text(text)
        platform = self._detect_platform(normalized_text)
        style = self._detect_style(normalized_text)
        target_duration = self._detect_duration(normalized_text)
        roles = self._detect_roles(normalized_text, style=style)
        focus = self._detect_focus(normalized_text)
        keywords = self._extract_keywords(focus or normalized_text)
        constraints = self._detect_constraints(normalized_text)

        intent = UserIntent(
            original_text=text,
            task=self._detect_task(normalized_text),
            target_duration=target_duration,
            platform=platform,
            style=style,
            focus=focus,
            required_roles=roles,
            keywords=keywords,
            constraints=constraints,
            confidence={
                "target_duration": 0.9 if target_duration is not None else 0.2,
                "platform": 0.85 if platform else 0.2,
                "style": 0.75 if style else 0.2,
                "focus": 0.75 if focus else 0.35,
            },
        )
        return intent.to_dict()

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = text.strip()
        return re.sub(r"\s+", " ", text)

    @staticmethod
    def _detect_task(text: str) -> str:
        lowered = text.lower()
        if any(token in lowered for token in ["剪", "短视频", "clip", "edit"]):
            return "short_video_generation"
        if any(token in lowered for token in ["推荐", "片段", "segment"]):
            return "segment_recommendation"
        if any(token in lowered for token in ["摘要", "总结", "summary"]):
            return "video_summary"
        return "short_video_generation"

    @staticmethod
    def _detect_duration(text: str) -> int | None:
        lowered = text.lower()
        if "半分钟" in lowered:
            return 30
        minute_match = re.search(r"(\d+(?:\.\d+)?)\s*(分钟|min|minute|minutes)", lowered)
        if minute_match:
            return int(round(float(minute_match.group(1)) * 60))
        second_match = re.search(r"(\d+(?:\.\d+)?)\s*(秒|s|sec|second|seconds)", lowered)
        if second_match:
            return int(round(float(second_match.group(1))))
        return None

    @staticmethod
    def _detect_platform(text: str) -> str | None:
        lowered = text.lower()
        for platform, aliases in PLATFORM_ALIASES.items():
            if any(alias.lower() in lowered for alias in aliases):
                return platform
        return None

    @staticmethod
    def _detect_style(text: str) -> str | None:
        lowered = text.lower()
        for style, patterns in STYLE_PATTERNS.items():
            if any(pattern.lower() in lowered for pattern in patterns):
                return style
        return None

    @staticmethod
    def _detect_roles(text: str, style: str | None) -> list[str]:
        lowered = text.lower()
        roles = [
            role
            for role, patterns in ROLE_PATTERNS.items()
            if any(pattern.lower() in lowered for pattern in patterns)
        ]
        if style == "conflict_hook" and "hook" not in roles:
            roles.insert(0, "hook")
        if "key_point" not in roles:
            roles.append("key_point")
        if "conclusion" not in roles:
            roles.append("conclusion")
        return roles

    @staticmethod
    def _detect_focus(text: str) -> str | None:
        patterns = [
            r"(?:重点突出|突出|围绕|主题是|主题为|focus on|about)\s*([^。；;,.，]+)",
            r"(?:讲清楚|说明|表达)\s*([^。；;,.，]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                focus = match.group(1).strip(" ：:，,。.")
                if focus:
                    return focus
        return None

    @staticmethod
    def _detect_constraints(text: str) -> dict[str, Any]:
        lowered = text.lower()
        return {
            "needs_conflict_hook": any(token in lowered for token in ["冲突", "反差", "痛点"]),
            "avoid_hard_sell": any(token in lowered for token in ["不要太营销", "别太营销", "不营销"]),
            "fast_pacing": any(token in lowered for token in ["节奏快", "快节奏", "紧凑"]),
        }

    @staticmethod
    def _extract_keywords(text: str) -> list[str]:
        candidates = re.findall(r"[A-Za-z][A-Za-z0-9_+.-]*|[\u4e00-\u9fff]{2,}", text)
        keywords = []
        for candidate in candidates:
            token = candidate.strip()
            if not token or token.lower() in STOPWORDS or token in STOPWORDS:
                continue
            if token not in keywords:
                keywords.append(token)
        return keywords[:12]
