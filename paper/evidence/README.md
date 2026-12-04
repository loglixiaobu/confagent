# ConfAgent 工具调用核验实验稿

[阅读四页英文 PDF](experiments.pdf) · [LaTeX 主文档](experiments.tex) · [Implementation](implementation.tex) · [Results](results.tex) · [单步实验对照图（矢量 PDF）](generated/prose-transfer.pdf)

这份实验章节回答两个问题。在原文中找到与字段有关的字样，能否让智能体正确派发工具调用？有了结构化工具返回后，在提交前检查一次或每次都检查，能否让它完成更多任务？下列分母分别是单步题目数和完整多轮任务数。

| 阶段 | 对照与观察 | 证据与结论 |
| --- | --- | --- |
| X10　原始单步留出 | 字段核验把无依据调用从 6 降至 0，重复追问从 13 增至 23。随机和定向策略都读了 31 条原文，正确数分别为 27/48 和 31/48。 | 配对多答对 4 题，无退化，双侧精确 *p* = 0.125。图 1 同时呈现正确动作和无依据调用。[报告](../../outputs/prose_recovery_qwen8b_v1/报告.md) |
| X11　开发集选型 | 提示词抽取、JSON 约束、约束加引用补全的正确数分别为 19/24、0/24 和 15/24。三组均无无依据调用。 | 按预先固定的排序选中提示词抽取。表 1 区分解析成功、动作正确和引用修复。[报告](../../outputs/prose_extraction_development_v1/报告.md) |
| X12　新家族独立复测 | 同样各读 40 条，随机和定向组只答对相同的 6/48 题。原流程答对 24/48 题，无依据调用 24 次。随机和定向组分别有 14 和 17 次无依据调用。 | 定向组的 17 次无依据调用都至少把一个字段标签当成参数值。图 1 和表 3 可与 X10 对读。[报告](../../outputs/prose_recovery_holdout_v1/报告.md) |
| X13　结构化多轮 | 每次检查把完成数从 11/24 提至 19/24，出现无依据派发的任务从 8/24 降至 0/24。每题至多检查一次时，固定规则、随机和生成置信度分别完成 18、15、13 题。 | 表 2 并列给出完成数、无依据派发、核验、查询、重复调用和 token 消耗。三种限额策略的实际开销随轨迹变化。[报告](../../outputs/multiturn_budget_followup_v1/报告.md) |

### 图表与案例

图 1 用相同坐标范围和不同形状的标记比较两批 48 题。表 3 报告逐题改善、退化、持平和描述性双侧精确检验。表 4 单列去重后的物理推理用量。四轮合计 503 个请求、310,488 个 token。逐组独立计费的数字见各阶段汇总。

正文中的两条轨迹展示原文怎样改变调用。在 X10 的服装试装题，定向回查找到了取衣柜台编号，随机回查得到的是行政确认。在 X12 的图书调拨题，两个网点值都正确，智能体却把 “booking reference” 填入请求编号。原文中真正的编号是 `LIB-ORDER-708`。可按题号 `prose-costume-fitting-03` 和 `holdout-prose-library-transfer-08` 在逐题记录中定位。[X10 轨迹](../../outputs/prose_recovery_qwen8b_v1/results.json) · [X12 轨迹](../../outputs/prose_recovery_holdout_v1/results.json)

### 版式依据

采用 CCF 人工智能 A 类会议 ACL 的官方 LaTeX 模板，以 preprint 模式生成英文双栏 A4 文档。图表使用编号、图表下方的说明和可在灰度下区分的标记。结果分析参考 ACL 2020 的 CheckList 论文表 1 将具体失败样例与汇总指标并读的做法。[CCF 目录](https://www.ccf.org.cn/Academic_Evaluation/AI/zgjsjxhtjgjxshy/al/2017-04-25/592027.shtml) · [ACLPUB 格式指南](https://acl-org.github.io/ACLPUB/formatting.html) · [固定版本官方模板](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) · [CheckList 论文](https://aclanthology.org/2020.acl-main.442/)

### 从仓库根目录构建

需要 GNU Make、curl、sha256sum，以及含 pdfLaTeX、latexmk、BibTeX、booktabs、microtype 和 inconsolata 的 TeX Live。首次编译会下载并校验固定版本的 ACL 样式和参考文献样式，缓存在本目录的 `build/` 中。已提交的矢量图和表格可以直接用于编译。

```bash
make -C paper/evidence pdf
```

要从四个阶段已发布的 `summary.json` 重新生成全部图表并编译，使用安装了 Matplotlib 的 Python。制图时使用了 Matplotlib 3.10.9。输出文件为 `paper/evidence/experiments.pdf`。

```bash
python3 -m pip install 'matplotlib==3.10.9'
make -C paper/evidence PYTHON=python3
```

逐题审计会用保存的回复重建模型输入和评分，所需的 Python 依赖与实验一致。权重及 GPU 仅在重新运行模型推理时需要。[X10 复现说明](../../code/README_prose_recovery.md) · [X11–X13 复现说明](../../code/README_followup.md)

```bash
python3 -m pip install -r requirements-memory.txt
python3 code/audit_prose_recovery_run.py
python3 code/audit_followup.py
```
