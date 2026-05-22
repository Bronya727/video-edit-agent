# LLM-Agent Video Editing Planner

基于 LLM-Agent 的智能视频剪辑规划与多模态片段推荐系统。

本项目面向 AI 智能视频剪辑业务场景，构建一个能够理解用户自然语言剪辑需求、调用片段检索/高光检测结果、进行可解释重排、生成结构化剪辑 timeline，并支持多轮修改的算法决策层。

当前版本不做完整视频导出、转场、字幕渲染或大模型训练，重点放在可评测的数据入口、模型组合、重排、timeline 规划和多轮修改。

## Current Pipeline

```text
parse_instruction
→ expand_query
→ retrieve_segments
→ rerank_segments
→ generate_timeline
→ validate_timeline
→ revise_timeline
```

## Paths

项目约定路径：

```text
/home/wxr/project/video-edit-agent/
├── code/    # 本仓库代码
├── data/    # QVHighlights / prediction / debug outputs
├── cache/   # pip / conda / HuggingFace / torch cache
└── envs/    # conda env
```

关键数据文件：

```text
/home/wxr/project/video-edit-agent/data/qvhighlights/moment_detr/data/highlight_train_release.jsonl
/home/wxr/project/video-edit-agent/data/qvhighlights/moment_detr/data/highlight_val_release.jsonl
/home/wxr/project/video-edit-agent/data/qvhighlights/moment_detr/data/highlight_test_release.jsonl
/home/wxr/project/video-edit-agent/data/qvhighlights/moment_detr/data/highlight_test_with_gt.jsonl
/home/wxr/project/video-edit-agent/data/qvhighlights/moment_detr/data/subs_train.jsonl
```

## Quick Start

进入代码目录：

```bash
cd /home/wxr/project/video-edit-agent/code
```

使用项目 Python：

```bash
/home/wxr/project/video-edit-agent/envs/videoagent/bin/python --version
```

运行完整 pipeline demo：

```bash
/home/wxr/project/video-edit-agent/envs/videoagent/bin/python scripts/run_pipeline_demo.py
```

无多轮反馈版本：

```bash
/home/wxr/project/video-edit-agent/envs/videoagent/bin/python scripts/run_pipeline_demo.py --no-feedback
```

自定义指令：

```bash
/home/wxr/project/video-edit-agent/envs/videoagent/bin/python scripts/run_pipeline_demo.py \
  --text "帮我剪一个 45 秒抖音快节奏视频，重点突出自动字幕和内容总结，不要太营销。" \
  --feedback "短到 20 秒，更适合抖音。"
```

## Useful Commands

正式检查 QVHighlights 数据：

```bash
/home/wxr/project/video-edit-agent/envs/videoagent/bin/python scripts/inspect_qvhighlights.py
```

评估 Moment-DETR sample prediction：

```bash
/home/wxr/project/video-edit-agent/envs/videoagent/bin/python scripts/evaluate_moment_retrieval.py
```

运行 mock retrieval + rerank：

```bash
/home/wxr/project/video-edit-agent/envs/videoagent/bin/python scripts/run_mock_retrieval_rerank.py
```

单独测试指令解析和 query expansion：

```bash
/home/wxr/project/video-edit-agent/envs/videoagent/bin/python scripts/parse_and_expand_instruction.py
```

单独生成 timeline：

```bash
/home/wxr/project/video-edit-agent/envs/videoagent/bin/python scripts/generate_timeline_demo.py
```

单独测试多轮修改：

```bash
/home/wxr/project/video-edit-agent/envs/videoagent/bin/python scripts/revise_timeline_demo.py
```

## Module Map

```text
src/datasets/qvhighlights.py          # QVHighlightsLoader
src/evaluation/predictions.py         # prediction schema / loader
src/evaluation/moment_retrieval.py    # IoU / Recall@K / MR-mAP
src/evaluation/highlight.py           # HL-mAP / HIT@1
src/retrieval/prediction_backend.py   # mock retrieval backend
src/ranking/editability.py            # editability score
src/ranking/reranker.py               # segment reranker
src/nlu/instruction_parser.py         # rule-based intent parser
src/nlu/query_expansion.py            # query expansion
src/generation/timeline.py            # timeline generator
src/generation/validator.py           # timeline validator
src/agent/revision.py                 # multi-turn timeline revision
src/agent/pipeline.py                 # full pipeline orchestration
```

## Current Results

QVHighlights split statistics:

```text
train: 7218
val: 1550
test: 1542
test_with_gt: 1542
subs_train: 235878
```

Moment-DETR sample prediction evaluation:

```text
MR-full-mAP: 32.2
MR-full-mAP@0.5: 54.96
MR-full-mAP@0.75: 31.01
MR-full-R1@0.5: 53.94
MR-full-R1@0.7: 34.84
HL-min-Fair-mAP: 67.77
HL-min-Fair-Hit1: 66.45
```

Pipeline demo output:

```text
/home/wxr/project/video-edit-agent/data/outputs/debug/pipeline_demo.json
/home/wxr/project/video-edit-agent/data/outputs/debug/pipeline_demo_no_feedback.json
```

## Scope

当前版本做：

- QVHighlights 数据读取与规范化
- Moment-DETR prediction 评测
- mock retrieval backend
- 可解释 rerank
- 用户指令解析
- query expansion
- timeline 生成与校验
- 多轮 timeline 修改
- 统一 pipeline demo

当前版本不做：

- 下载完整视频
- 训练大模型
- 训练 Moment-DETR / Lighthouse
- 完整视频导出
- Gradio / Web UI

## Next Steps

1. 增加单元测试，覆盖 parser、validator、reranker 和 evaluator。
2. 增加 agent 成功率评测脚本，例如 JSON Valid Rate、Duration Satisfaction、Revision Success Rate。
3. 接入真实 LLM API 替换规则版 parser/reviser。
4. 接入真实视频/字幕 demo，展示 ASR + timeline 的端到端样例。
5. 整理实验表格和项目报告，用于实习项目展示。
