#!/usr/bin/env python
"""Reproduce the bounded handoff evaluation on CPU; never fit on test labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from confidence_runtime import calibrate_consistency, load_calibrator
from evaluate_minimal_validation import join_validation, probability_metrics, budget_metrics, verification_metrics
from minimal_validation_data import file_sha, read_lines, write_lines
from run_minimal_validation import atomic_json
from step_monitor import StepConfidenceMonitor, execution_feedback, ending_feedback

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = {'raw_consistency': 'Raw consistency', 'p_correct': 'Refitted calibration',
           'legacy_calibrated': 'Legacy calibration', 'training_prior': 'Development prior', 'logprob': 'Logprob'}


def evaluate(out):
    out = Path(out)
    model = load_calibrator(out / 'calibrator.json')
    legacy = load_calibrator(out / 'calibrator_legacy.json')
    manifest = json.loads((out / 'run_manifest.json').read_text())
    assert file_sha(out / 'calibrator.json') == manifest['calibrator_sha256']
    protocol = json.loads((out / 'validation_protocol.json').read_text())
    assert file_sha(out / 'validation_protocol.json') == manifest['protocol_sha256']
    assert json.loads((out / 'collection_complete.json').read_text())['complete']
    steps = read_lines(out / 'validation_steps.jsonl')
    labels = read_lines(out / 'reviewed_labels.jsonl')
    trajectories = read_lines(out / 'validation_trajectories.jsonl')
    outcomes = read_lines(out / 'task_outcomes.jsonl')
    selected = set(protocol['selected_task_ids'])
    assert len(trajectories) == len(outcomes) == len(selected) == 20
    assert {t['task_id'] for t in trajectories} == {t['task_id'] for t in outcomes} == selected
    development = read_lines(out / 'development_rows.jsonl')
    assert not selected & {r['task_id'] for r in development}
    rows, quality = join_validation(steps, labels, model)
    for row in rows:
        row['legacy_calibrated'] = calibrate_consistency(row['raw_consistency'], legacy)['p_correct']
    write_lines(out / 'test_predictions.jsonl', rows)
    with (out / 'test_predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    budget = protocol['comparison_budget']
    counts = Counter(r['reason'] for r in labels if r['y'] == 0)
    usage = defaultdict(lambda: {'requests': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0})
    for request in read_lines(out / 'validation_requests.jsonl'):
        group = usage[request['kind']]
        group['requests'] += 1
        for name in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            group[name] += ((request.get('response') or {}).get('usage') or {}).get(name, 0) or 0
    events = []
    monitor = StepConfidenceMonitor(model)
    for step in steps:
        events.append({'task_id': step['task_id'], 'step_id': step['step_id'],
                       'pre_call': monitor.summarize(step['confidence'], task_id=step['task_id'], step_id=step['step_id']),
                       'post_call': execution_feedback(step['observation'])})
    write_lines(out / 'step_feedback.jsonl', events)
    outcome_map = {r['task_id']: r for r in outcomes}
    ends = []
    for t in trajectories:
        final = t.get('final_response') or {}
        finish = (final.get('choices') or [{}])[0].get('finish_reason')
        # Runtime flags do not receive offline reference-based task labels.
        ends.append({'task_id': t['task_id'],
                     'runtime_feedback': ending_feedback(finish_reason=finish, stop_reason=t['stop_reason']),
                     'offline_task_complete': outcome_map[t['task_id']]['task_complete'],
                     'offline_reason': outcome_map[t['task_id']]['reason']})
    write_lines(out / 'ending_feedback.jsonl', ends)
    statistics = {
        'version': 'course-delivery-v2', 'development_calls': len(development),
        'test_tasks': len(trajectories), 'test_calls': len(rows),
        'correct_calls': sum(r['y'] for r in rows), 'incorrect_calls': sum(1-r['y'] for r in rows),
        'error_tasks': len({r['task_id'] for r in rows if not r['y']}),
        'task_completed': sum(r['task_complete'] for r in outcomes),
        'call_error_reasons': dict(counts),
        'task_failure_reasons': dict(Counter(r['category'] for r in outcomes if not r['task_complete'])),
        'signals': {s: probability_metrics(rows, s, bins=5) for s in SIGNALS},
        'verification': verification_metrics(rows),
        'fixed_budget': {s: budget_metrics(rows, s, fraction=budget['fraction'], seed=budget['tie_seed']) for s in SIGNALS},
        'quality': quality, 'usage': dict(usage),
        'post_call_flagged': sum(e['post_call']['needs_verification'] for e in events),
        'calibrator_unchanged': True, 'recommendations_applied': False,
        'evidence_scope': 'small unseen-record integration test, related task families may overlap; no correction experiment',
        'labels_review': json.loads((out / 'label_review.json').read_text()),
    }
    errors = statistics['incorrect_calls']
    k = statistics['fixed_budget']['raw_consistency']['budget']
    statistics['random_budget_expected_errors'] = errors * k / len(rows)
    atomic_json(out / 'metrics.json', statistics)
    plot(out, statistics)
    report(out, statistics)
    print(json.dumps({k: statistics[k] for k in ('test_tasks','test_calls','correct_calls','incorrect_calls','task_completed')}, ensure_ascii=False))


def plot(out, stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'path'})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    methods = list(SIGNALS)
    names = ['Raw\nconsistency','Refitted\ncalibration','Legacy\ncalibration','Dev\nprior','Logprob']
    values = [stats['signals'][s]['Brier'] for s in methods]
    bars = axes[0].bar(names, values, color=['#e9a23b','#2563eb','#7c93b8','#8c959f','#1d9c88'])
    axes[0].bar_label(bars, fmt='%.3f', padding=3)
    axes[0].set(title='Probability error (lower is better)', ylabel='Brier score', ylim=(0,max(values)*1.25))
    for signal in ['raw_consistency','p_correct','logprob']:
        bins = stats['signals'][signal]['reliability_bins']
        axes[1].plot([b['mean_probability'] for b in bins],[b['accuracy'] for b in bins],'o-',label=SIGNALS[signal])
    axes[1].plot([0,1],[0,1],'--',color='gray')
    axes[1].set(title='Reliability (5 fixed bins)', xlabel='Predicted correctness', ylabel='Observed correctness', xlim=(-.03,1.03),ylim=(-.03,1.03))
    axes[1].legend(fontsize=8)
    selected = stats['verification']['selected']
    captured = stats['verification']['captured_errors']
    axes[2].bar(['Correct calls','Incorrect calls','Flagged calls','Flagged errors'],
                [stats['correct_calls'],stats['incorrect_calls'],selected,captured],color=['#1d9c88','#d74c4c','#e9a23b','#d74c4c'])
    for bar in axes[2].patches:
        axes[2].text(bar.get_x()+bar.get_width()/2,bar.get_height()+.6,str(int(bar.get_height())),ha='center')
    axes[2].set(title='Calls and review suggestions',ylabel='Number of calls',ylim=(0,max(stats['correct_calls'],selected)*1.18+2))
    axes[2].tick_params(axis='x', labelsize=8)
    fig.suptitle(f"Frozen evaluation: {stats['test_tasks']} tasks, {stats['test_calls']} calls, {stats['incorrect_calls']} errors | No corrections applied")
    fig.savefig(out/'delivery_results.png',dpi=190)
    fig.savefig(out/'delivery_results.svg')
    plt.close(fig)


def fmt(value):
    return 'N/A' if value is None else f'{value:.4f}'


def report(out, s):
    v = s['verification']
    lines = ['# 第一阶段课程设计验收结果', '',
             '**交付内容：调用前置信度、调用后异常记录、任务结束标记，以及第二阶段接入示例。**', '',
             f"开发数据复用 248 个调用（207 正、41 负）；重新拟合单变量 sigmoid 后冻结。新测试固定 {s['test_tasks']} 个未执行任务，"
             '不按错误数追加，不用测试标签调参。相关任务类型可能重叠，因此称小规模新任务验收。', '',
             '**标签口径：自动规则＋同一模型在不含置信度的上下文中复核；保留原标签与修改理由。这是课程设计用的暂定标签，尚非独立人工金标。**', '',
             f"按该口径，测试共 **{s['test_calls']} 个调用：{s['correct_calls']} 正、{s['incorrect_calls']} 负**，错误涉及 {s['error_tasks']} 个任务；"
             f"任务完成 **{s['task_completed']}/{s['test_tasks']}**。调用标签与任务完成分别判断。", '',
             '| 信号 | AUROC ↑ | Brier ↓ | ECE ↓ |', '|---|---:|---:|---:|']
    translations = ['原始一致性','本轮冻结校准','旧校准器','开发集常数先验','logprob']
    for name, signal in zip(translations, SIGNALS):
        m=s['signals'][signal]
        lines.append(f"| {name} | {fmt(m['AUROC'])} | {fmt(m['Brier'])} | {fmt(m['ECE'])} |")
    lines += ['', '**指标读法：**AUROC 衡量对错排序；Brier 衡量概率误差；ECE 看预计正确率与实际正确率是否接近。单一类别时 AUROC 不定义。', '',
              f"固定触发规则为三次未全部一致：建议检查 **{v['selected']}/{s['test_calls']}** 个调用，覆盖 **{v['captured_errors']}/{s['incorrect_calls']}** 个错误，"
              f"同时标记 {v['selected_correct_steps']} 个正确调用。这些建议尚未执行纠错。", '',
              '| 最低 20% 步骤预算 | 实际选择数 | 命中错误数 |', '|---|---:|---:|']
    for name,signal in [('一致性','raw_consistency'),('logprob','logprob')]:
        b=s['fixed_budget'][signal]
        lines.append(f"| {name} | {b['budget']} | {b['captured_errors_fixed_seed']} |")
    lines += [f"| 随机选择期望 | {s['fixed_budget']['raw_consistency']['budget']} | {s['random_budget_expected_errors']:.2f} |", '',
              '![Course delivery evaluation](delivery_results.png)', '',
              '**图怎么读：**左图比较概率误差，越低越好；中图越靠近虚线，概率越可靠；右图区分实际对错和建议复查数量。图内英文标注，提供同名 SVG。', '',
              '**执行成本（原始执行和评分，不含离线标签复核）：**']
    for name,value in s['usage'].items():
        lines.append(f"- {name}：{value['requests']} 次请求，{value['total_tokens']:,} token。")
    better=s['signals']['p_correct']['Brier'] < s['signals']['training_prior']['Brier']
    conclusion=('本轮校准的 Brier 低于开发集常数先验。' if better else '本轮校准的 Brier 未胜过开发集常数先验，概率推广仍有限。')
    lines += ['', '**本轮结论：**工程接口已连通。'+conclusion+
              ('错误不足 10 个，排序指标仅作案例观察。' if s['incorrect_calls'] < 10 else '这些结果仍是一次小规模验证。'), '',
              '**边界：**本轮主要验证接口和一小批新任务；自然错误少时不能说明稳定泛化。主动作 token 上限从 2048 提高到 4096，不能把跨批任务完成率差异归为置信度提升。',
              '有限 mock 报错不直接等于调用错误；标签按可见证据复核，未进行独立人工双标。最终回答没有套用工具调用概率。', '',
              '**第二阶段：**使用同一评分器和检查器，对比不检查、随机检查、置信度触发检查；每任务最多检查一次，记录修好/误改数量、任务完成率及总 token。', '',
              '**文件：**`metrics.json` 为完整指标；`test_predictions.csv` 为逐步结果；`step_feedback.jsonl` / `ending_feedback.jsonl` 为接口输出；'
              '`calibrator.json` 为冻结参数；`label_review.json` 保留标签修订依据。']
    (out/'验收结果.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir',type=Path,default=ROOT/'outputs/confidence_delivery_v2')
    evaluate(p.parse_args().out_dir)
