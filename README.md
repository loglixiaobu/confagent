# ConfAgent

## 1. 问题是什么？

ConfAgent 研究工具调用的参数可靠性。智能体收到请求后，需要判断必填参数从哪里来，以及该直接调用、查阅记录，还是向用户追问。

## 2. 问题为什么重要？

猜测地点、日期或记录编号可能导致错误预约或写入。反复询问用户已授权保存的信息，也会增加交互次数。以设备预约为例，有效的领用地点可以复用，地点仍未知时应只询问这一项。

## 3. 现有研究有哪些？

- **工具调用评测。** API-Bank 提供可执行的工具调用基准。我们用其工具定义和衍生任务检查单步参数与后续动作。[API-Bank](https://aclanthology.org/2023.emnlp-main.187/)
- **置信度。** SelfCheckGPT 用多次采样的一致性检测文本幻觉。我们比较一致性、自陈置信度和 logprob 对工具调用错误的区分能力。[SelfCheckGPT](https://aclanthology.org/2023.emnlp-main.557/)
- **智能体记忆。** Reflexion 保存语言反思，MemGPT 管理跨上下文的信息。我们分别检验通用纠错经验和用户授权事实能否帮助填写参数。[Reflexion](https://proceedings.neurips.cc/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html) · [MemGPT](https://arxiv.org/abs/2310.08560)

## 4. 我们解决了什么问题？

用纠错轨迹归纳常见错误，用置信信号选择优先核验的步骤。调用前逐字段检查当前请求、有效的授权记忆和工具返回。当前值优先，匹配用户与字段的有效记忆可以复用。信息不足时，先回查可用记录，再针对仍缺失的字段追问。

## 5. 跑了哪些实验？

| 实验 | 主要结果 |
| --- | --- |
| 步骤置信度 | 同一批 198 次调用上，采样一致性、自陈、logprob 的 AUROC 为 **0.881、0.717、0.635**。新集仅有 1 次调用错误，跨任务校准效果仍待验证。 |
| 经验与事实记忆 | V4 经验示例的编造数 **15/24 → 15/24**。V9 复用授权事实后，双字段正确调用 **0/24 → 24/24**，追问已存字段 **19/24 → 0/24**。 |
| 调用前核验 | 已有结构化证据、关闭思考时，48 道跨工具题的正确下一步 **19/48 → 48/48**，无依据调用 **29/48 → 0/48**。正确下一步包含调用、查询或精准追问。 |
| 定向回查与多轮 | 模拟漏抽约 25% 的证据时，等预算随机回查 **35/48**，定向回查 **42/48**。12 题多轮模拟的任务完成 **6/12 → 12/12**，有无依据写入的任务 **4/12 → 0/12**。 |
| 补充对照 | Q2 多步试跑三组均完成 **9/18**。Q3 的三种单位换算核验策略均完成 **18/18**，核验次数为 **3、9、18**。历史小样本 LoRA 与基线均为 **13/18**。 |

[汇报简版 PDF](outputs/全量实验总览/项目汇报简版.pdf) · [10 页 PPT 制作计划](outputs/全量实验总览/PPT制作计划.md) · [全量实验报告](outputs/全量实验总览/全量实验报告.md) · [图表和指标](outputs/全量实验总览) · [代码和复现](REPRODUCING.md)

## 6. 怎么复现实验？

**用公开结果重绘图表。** 安装依赖后即可重绘四张英文图和生成实验表。

```bash
python -m pip install -r requirements-memory.txt
python code/build_all_experiments_report.py --output runs/report
```

**重跑跨工具核验。** 将 [API-Bank](https://huggingface.co/datasets/liminghao1630/API-Bank) 的 `test-data/` 和 `training-data/` 放到 `data/api-bank/` 下，准备 Qwen3-8B 和兼容推理服务。下面的地址是本机示例，替换成自己的服务地址即可。

```bash
export CONFAGENT_MODEL_PATH="$PWD/models/Qwen3-8B"
python code/run_memory_closure.py --cohort transfer --no-thinking \
  --base-url http://127.0.0.1:8000/v1 --output runs/closure
```

加上 `--prepare-only` 可先冻结题目和配置，无需发起模型请求。V1–V9、多轮入口与测试命令见[完整复现说明](REPRODUCING.md)。
