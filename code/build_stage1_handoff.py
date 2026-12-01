#!/usr/bin/env python
"""Build a portable handoff, excluding GPU/service/request logs."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=['confidence_runtime.py','apibank_env.py','step_monitor.py','handoff_integration.py',
         'demo_step_handoff.py','reproduce_handoff_metrics.py']
RESULTS=['metrics.json','test_predictions.jsonl','test_predictions.csv','delivery_results.png','delivery_results.svg',
         '验收结果.md','label_review.json','task_outcomes.jsonl','calibrator_legacy.json','development_rows.jsonl']
README='''# 第一阶段交接：步骤置信度

**用途：输入候选工具调用，输出正确概率和复查建议，供第二阶段同学决定何时检查。** 本包包含可运行接口、CPU 演示及 20 个新任务的验收结果。

评分流程：调用前上下文 → 补采 3 次 → 与候选动作比较 → 一致性 → sigmoid 正确概率。当前规则为三次未完全一致就建议复查；缺分也建议复查。

## 先看这几个文件

| 文件 | 用途 |
|---|---|
| `results/验收结果.md` | 新任务指标、图表读法、开销与局限 |
| `code/step_monitor.py` | `before_call()` 评分；执行后和结束时的异常标记；每任务检查预算 |
| `code/confidence_runtime.py` | 实际补采、动作比较与概率映射 |
| `code/handoff_integration.py` | 接入你自己的检查函数和工具执行函数 |
| `calibrator.json` | 在既有 248 步上拟合的冻结参数 |
| `code/demo_step_handoff.py` | 无 GPU 演示：一致、不一致、环境报错、缺分 |
| `code/reproduce_handoff_metrics.py` | 用逐步结果复算指标，不需要 GPU 或第三方包 |

## 两条命令先跑通

在本目录执行：

```bash
python code/demo_step_handoff.py --calibrator calibrator.json
python code/reproduce_handoff_metrics.py --results results
```

第一条是明确标注的模拟接口演示，不是纠错效果实验。第二条检查复算值是否与保存指标一致。在线评分需要 `openai`、`httpx` 及能提供 Qwen3-8B 的兼容客户端；模型服务由调用方配置。

## 第二阶段怎么接

```python
import sys
sys.path.insert(0, "code")
from step_monitor import StepConfidenceMonitor, ReviewBudget
from handoff_integration import execute_with_review

# client、messages、tools、candidate、api_documents 由现有智能体提供。
monitor = StepConfidenceMonitor("calibrator.json", client=client)
budget = ReviewBudget(max_checks=1)  # 每个任务创建一次，多步共用
score = monitor.before_call(
    messages=messages, tools=tools, candidate=candidate,
    api_documents=api_documents, task_id="task-A", step_id=1,
)
result = execute_with_review(
    candidate=candidate, confidence=score, budget=budget,
    checker=your_checker, execute=your_tool_executor,
)
```

`your_checker(candidate)` 返回检查后动作；缺信息时返回 `None`，此次不执行，任务也不算完成。检查函数需要的需求和历史可通过闭包传入。示例没有内置验证方法或自动纠错策略，由第二阶段同学实现。

**注意四点：**

- `p_correct` 针对原候选调用，不是整个任务的成功概率。动作被修改后，原概率不再代表新动作。
- 调用前只能输入已有历史；当前工具返回放到 `execution_feedback()`，不能倒填到调用前评分。
- 工具报错是风险标记，不自动判模型错误；没有报错也不自动判任务完成。`ending_feedback()` 未确认完成时保留待检查标记。
- 最多一次检查的预算在调用前、调用后和结束检查间共用；补采、检查和重试 token 都要计入成本。

## 第二阶段的最小实验

固定任务、模型和总 token 上限，对比 **不检查 / 随机检查 / 置信度触发检查**。后两组共用同一个检查器，每任务最多检查一次。记录任务完成率、修好数量、误改数量和总开销。先检查参数来源、单位与前置条件，先不做经验记忆或模型训练。

## 当前边界

已完成评分与反馈接口、冻结校准器、接入演示和小规模新任务验收。新测试采用自动规则加同模型复核，保留原标签和修订理由；尚无独立人工金标。某项指标不领先或错误样本少会如实报告，不阻塞课程设计的工程交接。实际纠错收益和递归改进尚待后续实验。
'''


def build(out,target):
    out,target=Path(out),Path(target)
    (target/'code').mkdir(parents=True,exist_ok=True)
    (target/'results').mkdir(exist_ok=True)
    for name in RUNTIME:
        text=(ROOT/'code'/name).read_text()
        (target/'code'/name).write_text(text)
    for name in RESULTS:shutil.copy2(out/name,target/'results'/name)
    shutil.copy2(out/'calibrator.json',target/'calibrator.json')
    (target/'README.md').write_text(README)
    result=subprocess.run([sys.executable,str(target/'code/reproduce_handoff_metrics.py'),
                           '--results',str(target/'results')],check=True,capture_output=True,text=True)
    (target/'results/reproduction_check.json').write_text(result.stdout)
    subprocess.run([sys.executable,str(target/'code/demo_step_handoff.py'),'--calibrator',str(target/'calibrator.json'),
                    '--output',str(target/'results/interface_demo.json')],check=True,capture_output=True,text=True)
    selected=[target/'README.md',target/'calibrator.json']
    selected += [target/'code'/name for name in RUNTIME]
    selected += [target/'results'/name for name in RESULTS+['reproduction_check.json','interface_demo.json']]
    for path in selected:
        if path.suffix in ('.py','.json','.md','.jsonl','.csv','.svg'):
            text=path.read_text()
            if re.search(r'/(?:home\d*|Users)/[\w-]+/|-----BEGIN [A-Z ]*PRIVATE KEY-----', text):
                raise ValueError('Private runtime identifier in selected artifact: '+path.name)
    manifest={str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest() for p in selected}
    (target/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    selected.append(target/'MANIFEST.json')
    archive=target.parent/'第一阶段交接包.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in selected:z.write(p,arcname=str(Path(target.name)/p.relative_to(target)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(selected)
    print(json.dumps({'files':len(selected),'archive':archive.name,'integrity_verified':True},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir',type=Path,default=ROOT/'outputs/confidence_delivery_v2')
    p.add_argument('--target',type=Path,default=ROOT/'handoff_stage1')
    args=p.parse_args();build(args.out_dir,args.target)
