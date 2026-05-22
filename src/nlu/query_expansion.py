from typing import Any


TERM_EXPANSIONS = {
    "AI": ["人工智能", "AIGC", "大模型", "LLM", "智能工具"],
    "人工智能": ["AI", "AIGC", "大模型", "智能工具"],
    "工具": ["软件", "应用", "工作流", "效率工具"],
    "创作": ["内容生产", "视频制作", "内容创作"],
    "效率": ["提效", "省时间", "自动化", "降本增效"],
    "剪辑": ["视频剪辑", "智能剪辑", "自动剪辑"],
    "字幕": ["ASR", "转写", "自动字幕"],
    "摘要": ["总结", "概括", "内容总结"],
}

STYLE_EXPANSIONS = {
    "conflict_hook": ["痛点开场", "冲突感", "反差", "吸引注意力", "hook"],
    "tutorial": ["步骤讲解", "教程", "操作流程"],
    "knowledge": ["科普", "干货", "知识点"],
    "product_demo": ["功能展示", "产品演示", "工具价值"],
    "summary": ["总结", "提炼重点", "回顾"],
}

PLATFORM_EXPANSIONS = {
    "xiaohongshu": ["小红书", "种草", "生活方式", "强标题"],
    "douyin": ["抖音", "短平快", "强节奏", "热点"],
    "bilibili": ["B站", "知识区", "长视频切片"],
    "youtube": ["YouTube", "intro", "summary"],
}

ROLE_QUERY_HINTS = {
    "hook": ["问题", "痛点", "冲突", "反差", "吸引开头"],
    "key_point": ["核心观点", "重点信息", "关键价值", "主要内容"],
    "evidence": ["案例", "数据", "对比", "证明"],
    "conclusion": ["总结", "结论", "行动建议", "收尾"],
}


def unique_keep_order(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        value = value.strip()
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def expand_terms_from_text(text: str, keywords: list[str]) -> list[str]:
    terms = []
    scan_units = unique_keep_order([text] + keywords)
    for unit in scan_units:
        for term, expansions in TERM_EXPANSIONS.items():
            if term in unit or unit.upper() == term.upper():
                terms.extend(expansions)
    return terms


class QueryExpander:
    def expand(self, intent: dict[str, Any]) -> dict[str, Any]:
        focus = intent.get("focus") or intent.get("original_text") or ""
        keywords = intent.get("keywords") or []
        style = intent.get("style")
        platform = intent.get("platform")
        roles = intent.get("required_roles") or []

        expansion_terms = expand_terms_from_text(focus, keywords)

        if style:
            expansion_terms.extend(STYLE_EXPANSIONS.get(style, []))
        if platform:
            expansion_terms.extend(PLATFORM_EXPANSIONS.get(platform, []))

        expansion_terms = unique_keep_order(expansion_terms)
        base_parts = [focus] + [keyword for keyword in keywords if keyword not in focus]
        base_query = " ".join(unique_keep_order(base_parts))
        expanded_queries = unique_keep_order(
            [
                base_query,
                " ".join(unique_keep_order([base_query] + expansion_terms[:5])),
                " ".join(unique_keep_order(keywords + expansion_terms[:8])),
            ]
        )

        role_queries = {}
        for role in roles:
            hints = ROLE_QUERY_HINTS.get(role, [])
            role_queries[role] = " ".join(unique_keep_order([base_query] + hints))

        return {
            "base_query": base_query,
            "expanded_queries": [query for query in expanded_queries if query],
            "expansion_terms": expansion_terms,
            "role_queries": role_queries,
        }
