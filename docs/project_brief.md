# Project Brief

## 项目名称

基于 LLM-Agent 的智能视频剪辑规划与多模态片段推荐系统

英文名：

LLM-Agent based Intelligent Video Editing Planner with Multimodal Segment Recommendation

## 一句话简介

面向 AI 智能视频剪辑业务场景，构建一个能够理解用户自然语言剪辑需求、调用视频片段检索/高光检测结果、进行业务化重排、生成结构化剪辑时间线，并支持多轮修改的 LLM-Agent 多模型组合算法框架。

## 项目动机

智能剪辑产品不只需要“找到相关片段”，还需要理解用户意图、判断片段角色、控制目标时长、组织开头/重点/结尾，并支持用户反复修改。这个项目把检索模型、高光检测、重排策略、结构化生成和多轮反馈串成一个可评测的算法决策层。

## 技术路线

```text
用户自然语言需求
→ 指令解析
→ Query Expansion
→ 片段检索 / 高光检测结果读取
→ 多特征重排
→ Timeline 生成
→ Timeline 校验
→ 多轮修改
```

当前版本使用 QVHighlights 和 Moment-DETR prediction 作为可评测基础，不从零训练视频模型。

## 数据与评测

主数据集：QVHighlights

已确认 split：

```text
train: 7218
val: 1550
test: 1542
test_with_gt: 1542
subs_train: 235878
```

Moment Retrieval 指标：

- IoU
- Recall@1 / Recall@5
- MR-mAP

Highlight Detection 指标：

- HL-mAP
- HL-Hit1

Agent / Timeline 指标规划：

- JSON Valid Rate
- Duration Satisfaction
- No-overlap Rate
- Timeline Validity
- Revision Success Rate
- Evidence Grounding Rate

## 当前实现模块

| 模块 | 作用 |
|---|---|
| `QVHighlightsLoader` | 读取并规范化 QVHighlights |
| `PredictionLoader` | 读取 Moment-DETR prediction JSONL |
| `moment_retrieval.py` | IoU、Recall@K、MR-mAP |
| `highlight.py` | HL-mAP、HL-Hit1 |
| `PredictionRetrievalBackend` | mock 检索后端 |
| `SegmentReranker` | 融合检索、高光、角色、可剪辑性评分 |
| `RuleBasedInstructionParser` | 规则版用户意图解析 |
| `QueryExpander` | 剪辑领域 query expansion |
| `TimelineGenerator` | 生成结构化剪辑 timeline |
| `validate_timeline` | 校验时长、重叠、角色覆盖 |
| `TimelineReviser` | 支持多轮反馈修改 |
| `VideoEditingPipeline` | 统一编排完整链路 |

## Rerank 设计

当前重排公式：

```text
FinalScore(s, q)
= 0.35 * QueryRelevance
+ 0.25 * HighlightScore
+ 0.20 * RoleScore
+ 0.15 * EditabilityScore
+ 0.05 * VisualAudioScore
```

EditabilityScore 当前由以下特征组成：

```text
0.30 * duration_score
+ 0.25 * boundary_score
+ 0.20 * speech_continuity_score
+ 0.15 * semantic_completeness_score
+ 0.10 * silence_penalty_score
```

## Demo 能力

默认输入：

```text
帮我剪一个 30 秒小红书风格短视频，开头要有冲突感，重点突出 AI 工具提升创作效率。
```

可解析出：

```text
target_duration: 30
platform: xiaohongshu
style: conflict_hook
focus: AI 工具提升创作效率
required_roles: hook, key_point, conclusion
```

可生成：

- 结构化 timeline
- title
- tags
- summary
- 每段推荐 reason
- validator 结果

默认多轮反馈：

```text
再短一点，开头更抓人，保留第一段，换掉第二段。
```

可完成：

- target_duration 从 30 调整到 24
- 保留第一段
- 替换第二段
- 保持 hook / key_point / conclusion 角色覆盖
- 重新校验 timeline

## 当前实验结果

Moment-DETR sample prediction：

```text
MR-full-mAP: 32.2
MR-full-mAP@0.5: 54.96
MR-full-mAP@0.75: 31.01
MR-full-R1@0.5: 53.94
MR-full-R1@0.7: 34.84
HL-min-Fair-mAP: 67.77
HL-min-Fair-Hit1: 66.45
```

Mock rerank 后：

```text
R@1,IoU=0.5: 52.13
R@1,IoU=0.7: 33.35
R@5,IoU=0.5: 75.23
R@5,IoU=0.7: 48.13
MR-full-mAP: 31.41
```

## 当前限制

- 指令解析和多轮修改目前是规则版，还不是 LLM API。
- mock retrieval 目前读取已有 prediction JSONL，不直接跑视频模型 inference。
- timeline reason 目前来自打分解释，不包含真实字幕证据。
- 尚未接入 demo 视频、ASR、可视化界面。

## 后续计划

1. 增加 parser / validator / evaluator 单元测试。
2. 实现 agent 自动评测脚本。
3. 接入 LLM API 做更强的指令解析和反馈理解。
4. 接入 demo 视频与 ASR 字幕，补充证据 grounding。
5. 形成可展示报告、实验表和项目流程图。
