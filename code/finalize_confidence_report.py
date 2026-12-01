#!/usr/bin/env python
"""Create a concise research/thermal report from saved experiment artifacts."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from step_confidence import ROOT, read_jsonl, write_json


def main():
    out=ROOT/'outputs/confidence_v1'
    evaluation=json.loads((out/'evaluation.json').read_text())
    spec=json.loads((out/'frozen_model_spec.json').read_text())
    audit=json.loads((out/'legacy_audit_summary.json').read_text())
    stress=json.loads((out/'stress_evaluation.json').read_text()) if (out/'stress_evaluation.json').exists() else None
    labeled=read_jsonl(out/'labeled.jsonl')
    unknown=Counter(r['label']['reason']for r in labeled if r['label']['y']is None)
    data=[]
    from datetime import datetime
    for row in csv.reader((out/'thermal_samples.csv').open()):
        if len(row)!=5:continue
        data.append((datetime.fromisoformat(row[0].replace('Z','+00:00')).timestamp(),
                     int(row[1]),float(row[2]),float(row[3]),float(row[4])))
    thermal={'limit_celsius':65,'sample_interval_seconds':3,'gpus':{},
             'interlock_events':read_jsonl(out/'thermal_interlock.jsonl')}
    fig,ax=plt.subplots(figsize=(10,3.8))
    t0=min(r[0]for r in data)
    for gpu in (0,1):
        rows=np.array([r for r in data if r[1]==gpu])
        thermal['gpus'][str(gpu)]={'samples':len(rows),'peak_celsius':float(rows[:,2].max()),
            'mean_sampled_utilization_pct':float(rows[:,3].mean()),
            'mean_sampled_power_watts':float(rows[:,4].mean()),
            'samples_above_65c':int((rows[:,2]>65).sum())}
        ax.plot((rows[:,0]-t0)/60,rows[:,2],label=f'GPU {gpu}',linewidth=1)
    ax.axhline(65,color='red',linestyle='--',label='User limit: 65C')
    ax.axhline(63,color='orange',linestyle=':',label='In-request software interlock: 63C')
    ax.set(xlabel='Elapsed monitoring time (minutes)',ylabel='GPU core temperature (C)',title='Physical GPUs 0 and 1: observed temperatures')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'gpu_temperature.png',dpi=170);plt.close(fig)
    write_json(out/'thermal_summary.json',thermal)
    def fmt(value):return '不可估计'if value is None else f'{value:.3f}'
    lines=['# 首轮实施与评估记录','',
        '已完成评测修复、固定参考前缀采集、参数核查、概率模型入口、任务分组评估与温控。',
        '本轮研究的是给定正确历史时的局部 API 调用，不是完整在线任务成功率，也未验证递归改进。','',
        '## 标签审计','',
        f"旧主文件有 198 个步骤，其中 {audit['numeric_representation_total']} 个负标签只涉及数值类型/表示差异；数量含重试。",
        '修复了数值字段比较、`list(str)` schema、可交换的同类调用，以及安全算术表达式比较。',
        '另有明确错误的 gold 公式：点赞数 70、80、90，gold 却写成 `30 / 3`，现按可见数值之和独立验证。',
        '需求缺少地点/日期的 11 个位置未进入初始采集；另外 5 个湿度单位冲突位置单独排除。',
        '湿度问题同时见于[官方实现的单位说明](https://github.com/AlibabaResearch/DAMO-ConvAI/blob/main/api-bank/lv3_apis/clothing_recommandation.py)。',
        '地址更新所需字段已在需求中给出时，允许直接调用更新 API；不强制先查账户。',
        '全部口径修改及其发生时点见 `protocol_amendments.json`，原数据文件保持不变。','',
        '## 自然生成调用：主实验','',
        f"开发集有效调用 {spec['dev_n']} 个，错误 {spec['dev_errors']} 个；留出集采集 {evaluation['test_collected']} 个候选，有效调用 {evaluation['test_labeled']} 个。",
        f"拟合状态：`{evaluation['fit_status']}`。",'']
    if evaluation['fit_status']=='insufficient_label_diversity':
        lines+=['**开发集中缺少错误调用，因此无法训练判别校准器；仅冻结经验正确率基线。**',
                '不能把常数基线的低 ECE/Brier 解读为具备错误识别能力。','']
    lines+=['| 信号/方法 | 留出可比调用数 | 错误数 | AUROC | Brier | ECE |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,m in evaluation['comparisons'].items():
        lines.append(f"| {name} | {m['n']} | {m['errors']} | {fmt(m['AUROC'])} | {fmt(m['Brier'])} | {fmt(m['ECE'])} |")
    lines+=['',f"全体采集候选中未纳入二分类调用指标的原因：`{dict(unknown)}`。",
            '无工具动作、多工具动作和参考歧义均单列，不当作参数错误。未调用工具也不自动等于任务失败，例如直接给出已经可算出的答案。',
            '本轮参考前缀消除了错误历史传播，任务又较简单；这些调用成绩不能与旧的 26% 完整轨迹成功率直接比较。',
            '划分单位是任务，当前属于已检查过基准上的内部留出，不证明跨任务家族泛化。','',
            '![自然调用评估](confidence_evaluation.png)','']
    if stress:
        lines+=['## 单独的参数扰动压力测试','',
                f"留出压力测试含 {stress['test_pairs']} 对样本，每对包含一个正确自然调用和一个改变单个结构化参数的调用。",
                '开发压力对拟合后先冻结模型，再评估留出压力对。它验证基础核查/校准链路，**不能作为自然错误 AUROC 或自然分布校准效果**。',
                '参数来源覆盖率只统计值是否出现在需求或历史中，不验证语义角色、推理或任意单位转换。','',
                '| 方法 | AUROC | Brier | ECE |','| --- | ---: | ---: | ---: |']
        for key in ['constant','raw','platt','cheap_literal_grounding','grounding_platt','fusion']:
            m=stress[key];lines.append(f"| {key} | {fmt(m['AUROC'])} | {fmt(m['Brier'])} | {fmt(m['ECE'])} |")
        lines+=['','人工扰动可能被很便宜的字面来源检查识别，因此高分只说明能识别这类简单错误。',
                '![压力测试](stress_evaluation.png)','']
    lines+=['## GPU 使用与温控','',
            '仅在物理 GPU 0、1 上运行；全局最多一个模型请求。请求间冷却最初为 6 秒，后改为 10 秒；60°C 停发新请求，降到 50°C 后继续。',
            '另设运行中后备温控：63°C 暂停本项目工作进程，55°C 恢复；这不是硬件温度保证。功耗上限未被修改。','',
            '| GPU | 记录到的峰值 | 采样平均利用率 | 超过 65°C 的采样数 |','| --- | ---: | ---: | ---: |']
    for gpu,values in thermal['gpus'].items():
        lines.append(f"| {gpu} | {values['peak_celsius']:.0f}°C | {values['mean_sampled_utilization_pct']:.1f}% | {values['samples_above_65c']} |")
    lines+=['','![GPU 温度](gpu_temperature.png)','',
            '## 下一步最小实验','',
            '先在修复后的环境中采集模型自己的多步轨迹，确认有足够、经审查的自然错误，再拟合和评估主校准器。',
            '如果依旧过易，增加有明确答案的参数计算或工具选择难度，并将派生任务单独命名；不依赖不完整需求制造错误。',
            '在自然错误上证明定位有效后，再做低置信时的一次局部修正及等总成本对照，最后才加入验证后的经验记忆。','',
            '复现步骤见 `code/README_confidence.md`；完整指标与按任务区间见同目录 JSON。']
    (out/'执行总结.md').write_text('\n'.join(lines)+'\n')
    print('Saved',out/'执行总结.md')


if __name__=='__main__':main()
