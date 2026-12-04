# X11–X13 实验流程

三个阶段按顺序执行。X11 只使用 X10 开发集。X12 在新工具家族上测试 X11 冻结选出的配置。X13 使用已冻结的 24 道多轮题，先跑原流程和调用前核验，再评估三种有上限的核验选择策略。

[X11 开发集结果](../outputs/prose_extraction_development_v1/报告.md) · [X12 独立留出结果](../outputs/prose_recovery_holdout_v1/报告.md) · [X13 多轮结果](../outputs/multiturn_budget_followup_v1/报告.md)

## 环境与运行

正式运行使用 Qwen3-8B BF16 本地权重、PyTorch 2.7.1+cu126、Transformers 4.53.2 和两张 RTX 5880 Ada。令模型目录指向对应的 Qwen3-8B 权重，在已有 GPU 版 PyTorch 的环境中安装 `requirements-followup.txt`。

```bash
python -m pip install -r requirements-followup.txt
python code/run_prose_extraction_development.py --gpus 0 1 --output runs/followup/x11-development
python code/run_prose_recovery_holdout.py --gpus 0 1 \
  --development runs/followup/x11-development/summary.json --output runs/followup/x12-holdout
python code/run_multiturn_followup.py --gpus 0 1 --output runs/followup/x13-multiturn
```

每个阶段冻结题目、模型元数据和代码哈希。指定同一个输出目录重启可复用已完成的请求。阶段 3 先写出 `baseline/summary.json`，再执行 `budget/` 下的策略对照。

## 离线复核

```bash
python -m pip install -r requirements-memory.txt
python code/audit_followup.py
```

复核工具用冻结题库重建模型请求，对照公开响应中的请求哈希，并复算逐题动作与汇总指标。X13 的复核还使用记录的提示词 token 数重建轮次预算。

## 对照和预算

- **X11**。提示词抽取与约束解码共享候选动作、抽取提示和 512 token 输出上限。引用补全仅接收模型已提出的值，并要求同一原文只出现一次、所在分句有唯一且匹配的字段角色。先最小化无依据调用，再比较正确下一步、无效抽取和重复追问，最后按预先固定组序打破平局。
- **X12**。四个新工具家族各 12 题。保留 X10 的候选和抽取基线，并用开发集选出的配置比较无回查、随机回查和定向回查。两回查组使用共同触发条件和可授权的候选池，逐题最多各读一条。回查向模型传入原文。报告逐题配对和按工具家族的结果。
- **X13**。先比较原流程和调用前核验。随后固定模型、模拟器、六轮和 16,384 token 上限，比较随机、固定规则和低生成置信度三种触发方式，每题至多一次核验。置信度取贪心生成 token 概率的几何均值，排除 EOS，阈值为 0.90。概率随正常生成记录。查询和重试占用后续轮数及 token，报告实际次数和开销。相同任务的相同提示复用物理推理，各组独立计算逻辑成本。任务成功要求模拟工具接受最终写入。
