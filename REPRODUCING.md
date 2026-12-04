# 复现与文件入口

## 数据和模型

`data/` 提供项目构造的记忆、边界、跨工具与多轮模拟题。基础工具定义和衍生数据来自 [API-Bank](https://huggingface.co/datasets/liminghao1630/API-Bank)。将 `test-data/` 和 `training-data/` 按原目录结构放在 `data/api-bank/` 下。模型路径和 OpenAI 兼容推理地址由运行者提供。

- [置信度接口与评测](code/README_step_confidence.md)
- [V1–V9 记忆结果](results/memory)
- [跨工具和证据核验结果](outputs/课题闭环实验/汇总报告.md)
- [定向回查与多轮拓展](outputs/拓展实验_20261129/汇总报告.md)
- [48 道自然语言题的正式结果](outputs/prose_recovery_qwen8b_v1/报告.md)
- [X11–X13 抽取、独立留出与多轮实验流程](code/README_followup.md)
- [X10–X13 英文实验章节、图表生成与 PDF 编译](paper/evidence/README.md)
- [项目汇报与英文图表](outputs/全量实验总览)

## 使用现有数据重绘图表

```bash
python -m pip install -r requirements-memory.txt
python code/build_all_experiments_report.py --output runs/report
```

此命令使用公开指标重绘四张英文图，生成 PNG、SVG 和 CSV。完整报告中的试跑、复核和回放均有独立记录，重复使用的题目按各实验分母解读。

## 准备和重跑评测

```bash
export CONFAGENT_MODEL_PATH="$PWD/models/Qwen3-8B"
python code/run_memory_closure.py --cohort transfer --no-thinking \
  --prepare-only --output runs/closure-prepare
python code/run_memory_multiturn.py --task-limit 12 \
  --prepare-only --output runs/multiturn-prepare
python -m unittest discover -s tests
```

准备阶段会读取本地模型的配置与分词文件。若要开始推理，移除 `--prepare-only`，指定新的 `--output` 和模型服务的 `--base-url`。记忆 V2–V9 的入口为 `code/run_memory_*.py`。依赖本次新生成请求的离线回放，应使用运行者刚生成的日志。公开结果目录提供合成题目、实验指标及可公开的逐题记录。

自然语言证据核验与原文回查实验可以从公开回复离线复算。

```bash
python code/audit_prose_recovery_run.py
```

题库、对照组和双 GPU 本地重跑方式见[实验说明](code/README_prose_recovery.md)。

## 小组后续分工

1. **组员一**补充双字段边界题，覆盖撤回、当前值覆盖、只缺一个字段，交付包含证据和期望动作的用例。
2. **组员二**用上述用例补充调用前核验回归，比较纠正前后的无依据调用、正确下一步和重复追问。
