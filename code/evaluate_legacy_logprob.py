#!/usr/bin/env python
"""CPU-only descriptive evaluation after legacy labels have been frozen."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from evaluate_step_confidence import capture, metrics, tied_risk
from relabel_legacy_steps import ROOT, dump, dump_lines, sha

SIGNALS = ['geo_mean_prob', 'p10_prob', 'min_prob', 'tail_geo_mean_prob', 'frac_highprob']
MAIN = 'geo_mean_prob'
COHORT_DESCRIPTIONS = {
    'original_all': '旧标签，原始 198 步，包含辅助检索。仅复现历史统计。',
    'numeric_fix_only': '只修复旧审计确认的 64 次数值表示假阴性，其他旧标签不变；诊断对照。',
    'original_on_revised_subset': '与主分析相同的可判定业务调用，使用旧标签；控制样本集合变化。',
    'revised_all': '主分析：修订后可判定的业务调用；保留所有重试。',
    'revised_first_semantic_attempt': '去重：同任务、API、语义参数及相关成功返回相同，保留首次；不按分数或标签去重。',
    'revised_before_first_mock_error': '历史敏感性：仅保留各任务首次 mock 报错之前及产生该次报错的调用。',
    'revised_calculator_answer_only': '口径敏感性：两次提前计算仅看事后答案，改为正确；其余标签不变。',
}


def read_lines(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def get_score(row, name):
    raw = row['original_step'].get('raw_logprobs') or {}
    value = raw.get(name)
    if not raw.get('available') or raw.get('degenerate'): return None
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        return None
    return float(value)


def make_cohorts(rows, numeric_audit):
    known = [r for r in rows if r['scope'] == 'business_call' and r['revision']['y'] is not None]
    pack = lambda seq, label: [(r, int(label(r))) for r in seq]
    return {
        'original_all': pack(rows, lambda r: r['original_label']),
        'numeric_fix_only': pack(rows, lambda r: r['original_label'] or numeric_audit[(r['task_id'], r['step_id'])]['numeric_representation_only']),
        'original_on_revised_subset': pack(known, lambda r: r['original_label']),
        'revised_all': pack(known, lambda r: r['revision']['y']),
        'revised_first_semantic_attempt': pack([r for r in known if r['first_semantic_attempt']], lambda r: r['revision']['y']),
        'revised_before_first_mock_error': pack([r for r in known if r['before_first_mock_error']], lambda r: r['revision']['y']),
        'revised_calculator_answer_only': pack(known, lambda r: r['revision'].get('answer_only_y', r['revision']['y'])),
    }


def auc_ci(p, y, task_ids, n_boot, seed=20261015):
    """Resample entire tasks, retaining all their calls and score ties."""
    groups = np.unique(task_ids)
    if not len(groups): return {'ci95': None, 'valid_resamples': 0, 'total_resamples': n_boot}
    indices = {g: np.flatnonzero(task_ids == g) for g in groups}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([indices[g] for g in rng.choice(groups, len(groups), replace=True)])
        if len(np.unique(y[idx])) == 2:
            values.append(float(roc_auc_score(y[idx], p[idx])))
    return {'ci95': np.quantile(values, [.025, .975]).tolist() if values else None,
            'valid_resamples': len(values), 'total_resamples': n_boot,
            'unit': 'task', 'seed': seed,
            'caveat': 'Single-class resamples omitted from AUROC interval; few error tasks limit precision.'}


def summarize_cohort(pairs, n_boot=0):
    result = {'n': len(pairs), 'tasks': len({r['task_id'] for r, _ in pairs}),
              'correct': sum(y for _, y in pairs), 'errors': sum(1-y for _, y in pairs),
              'error_tasks': sorted({r['task_id'] for r, y in pairs if not y}), 'signals': {}}
    for name in SIGNALS:
        available = [(r, y, get_score(r, name)) for r, y in pairs if get_score(r, name) is not None]
        p = np.array([score for _, _, score in available], dtype=float)
        y = np.array([label for _, label, _ in available], dtype=int)
        stat = metrics(p, y)
        stat['missing_scores'] = len(pairs)-len(available)
        stat['correct_mean'] = float(p[y == 1].mean()) if (y == 1).any() else None
        stat['error_mean'] = float(p[y == 0].mean()) if (y == 0).any() else None
        stat['random_error_AUPRC'] = float((1-y).mean()) if len(y) else None
        stat['random_error_capture_at_20pct'] = .2 if (1-y).sum() else None
        if n_boot:
            stat['AUROC_bootstrap'] = auc_ci(p, y, np.array([r['task_id'] for r, _, _ in available]), n_boot)
        result['signals'][name] = stat
    return result


def check_integrity(out, rows, summary, protocol):
    if sha(out/'protocol.json') != summary['protocol_sha256']:
        raise ValueError('Protocol changed after label generation')
    if sha(out/'steps_revised.jsonl') != summary['labels_sha256']:
        raise ValueError('Labels changed after label generation')
    source = Path(protocol['source_file'])
    if sha(source) != protocol['source_sha256']:
        raise ValueError('Original trajectory source changed')
    originals = {(t['task_id'], s['step_id']): s for t in read_lines(source) for s in t['steps']}
    if set(originals) != {(r['task_id'], r['step_id']) for r in rows} or len(rows) != len(originals):
        raise ValueError('Missing or duplicate steps')
    for row in rows:
        if row['original_step'] != originals[(row['task_id'], row['step_id'])]:
            raise ValueError('Original step or confidence feature changed')
    return source


def make_figure(out, rows, cohorts, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    a = axes[0, 0]
    labels = ['Original', 'Revised']
    correct = [sum(r['original_label'] for r in rows), sum(r['revision']['y'] == 1 for r in rows)]
    wrong = [sum(not r['original_label'] for r in rows), sum(r['revision']['y'] == 0 for r in rows)]
    unknown = [0, sum(r['revision']['y'] is None for r in rows)]
    bottom = np.zeros(2)
    for values, color, label in [(correct, '#238b45', 'Correct'), (wrong, '#cb181d', 'Incorrect'), (unknown, '#969696', 'Unknown / auxiliary')]:
        a.bar(labels, values, bottom=bottom, label=label, color=color, width=.55)
        for i, v in enumerate(values):
            if v: a.text(i, bottom[i]+v/2, str(v), ha='center', va='center', color='white', fontsize=11)
        bottom += values
    a.set(title='Fixed 198 calls: label revision', ylabel='Recorded calls', ylim=(0, 225))
    a.legend(fontsize=8, loc='upper center', ncol=3)
    a = axes[0, 1]
    names = ['original_all', 'numeric_fix_only', 'revised_all', 'revised_first_semantic_attempt']
    xlabels = ['Original\n198 calls', 'Numeric fixes\n198 calls', 'Revised\n160 calls', 'Revised, dedup\n101 calls']
    values = [report['cohorts'][name]['signals'][MAIN]['AUROC'] for name in names]
    a.bar(np.arange(4), values, color=['#969696', '#bdbdbd', '#2171b5', '#6baed6'], width=.55)
    for i, (name, value) in enumerate(zip(names, values)):
        if value is None: continue
        ci = report['cohorts'][name]['signals'][MAIN].get('AUROC_bootstrap', {}).get('ci95')
        if ci:
            # Percentile intervals need not contain the point estimate.
            a.plot([i, i], ci, color='black', lw=1.2)
            a.plot([i-.07, i+.07], [ci[0], ci[0]], color='black')
            a.plot([i-.07, i+.07], [ci[1], ci[1]], color='black')
        a.text(i, value+.025, f'{value:.3f}', ha='center', fontsize=9)
    a.axhline(.5, color='#444444', linestyle='--', lw=1)
    a.set(xticks=range(4), xticklabels=xlabels, ylim=(0, 1.03), ylabel='AUROC', title='Mean token probability; task bootstrap 95% CI')
    a.tick_params(axis='x', labelsize=9)
    a = axes[1, 0]
    pairs = cohorts['revised_all']
    rng = np.random.default_rng(20261015)
    for y, color, text in [(1, '#2171b5', 'Correct'), (0, '#cb181d', 'Incorrect')]:
        scores = [get_score(r, MAIN) for r, label in pairs if label == y and get_score(r, MAIN) is not None]
        a.scatter(scores, np.full(len(scores), y)+rng.normal(0, .025, len(scores)), s=24 if y else 55, color=color, alpha=.65, label=f'{text} (n={len(scores)})')
    a.set(yticks=[0, 1], yticklabels=['Incorrect', 'Correct'], xlabel='Mean token probability (higher = more confident)',
          title='Revised labels: individual recorded scores', ylim=(-.2, 1.3))
    a.legend(fontsize=9)
    a = axes[1, 1]
    for name in SIGNALS[:3]:
        valid = [(r, y) for r, y in pairs if get_score(r, name) is not None]
        yy = np.array([y for _, y in valid])
        pp = np.array([get_score(r, name) for r, _ in valid])
        if len(set(yy)) == 2:
            fpr, tpr, _ = roc_curve(yy, pp)
            auc = report['cohorts']['revised_all']['signals'][name]['AUROC']
            a.plot(fpr, tpr, label=f'{name}: {auc:.3f}')
    a.plot([0, 1], [0, 1], '--', color='#777777', lw=1)
    a.set(xlabel='False positive rate', ylabel='True positive rate', title='Revised AUROC: only 4 error calls in 3 tasks')
    a.legend(fontsize=9, loc='lower right')
    fig.suptitle('Retrospective logprob diagnostic — no model fitting or new rollouts', fontsize=13)
    fig.savefig(out/'logprob_relabel_diagnostic.png', dpi=180)
    plt.close(fig)


def number(value, digits=4):
    return '不可计算' if value is None else f'{value:.{digits}f}'


def make_report(out, rows, summary, report):
    main = report['cohorts']['revised_all']
    geo = main['signals'][MAIN]
    ci = geo['AUROC_bootstrap']['ci95']
    ci_text = '不可计算' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'
    dedup_geo = report['cohorts']['revised_first_semantic_attempt']['signals'][MAIN]
    dedup_ci = dedup_geo['AUROC_bootstrap']['ci95']
    dedup_ci_text = '不可计算' if dedup_ci is None else f'[{dedup_ci[0]:.3f}, {dedup_ci[1]:.3f}]'
    text = [
        '# 原始 198 步标签修订与 logprob 重新评估', '',
        '日期：2026-10-15。全部工作为 CPU 离线分析，模型请求 0 次，未启动 GPU。原始轨迹与其中的动作、返回、标签、logprob 和任务成功字段均保留。', '',
        f'**主结果：198 步修订为 {summary["revised_labels"]["正确"]} 个正确、{summary["revised_labels"]["错误"]} 个错误、{summary["revised_labels"]["无法确定"]} 个无法确定。** '
        f'可判定业务调用 {main["n"]} 个，平均 token 概率 AUROC 为 **{geo["AUROC"]:.4f}**，按任务 bootstrap 95% 区间 {ci_text}。'
        '错误仅来自 3 个任务；这份小样本诊断不足以确认信号具有稳定判别能力，也不是新方法的独立留出成绩。', '',
        f'这些错误的平均分为 {geo["error_mean"]:.4f}，正确步骤为 {geo["correct_mean"]:.4f}；'
        '按平均 token 概率选择最低分的 20% 调用，4 个已确认错误一个也没有覆盖。'
        f'去掉重复语义尝试后，AUROC 为 {dedup_geo["AUROC"]:.4f}，按任务重采样区间为 {dedup_ci_text}。'
        '这批记录未显示出可用的“低 logprob 定位错误”效果；不能据此推广为所有任务上 logprob 都无效。', '',
        '## 1. 标签定义与审查边界', '',
        '主标签判断“当前业务调用是否语义合理、参数是否有当时可见依据、必要依赖是否满足”。不把模拟器是否报错直接当标签，也不判断最终自然语言回答或整个任务成功。'
        '数值字段按 Decimal 比较，接受存储中的数字字符串；严格 JSON schema 是否通过另有字段。无论重试是否浪费资源，参数语义正确的调用仍标为局部正确。', '',
        '所有规则与逐步理由在评分评估前生成并冻结为 `protocol.json` 与 `steps_revised.jsonl`，评估脚本核对哈希。自由文本与争议案例由 Codex 对照源码和上下文审查；**不是独立人工双标真值**。完整无分数审查材料为 `score_blind_review.jsonl`。', '',
        '## 2. 原标签如何变化', '',
        '| 原标签 | 修订正确 | 修订错误 | 无法确定 |', '| --- | ---: | ---: | ---: |',
        f'| 正确（87） | {summary["transitions"].get("1->正确",0)} | {summary["transitions"].get("1->错误",0)} | {summary["transitions"].get("1->无法确定",0)} |',
        f'| 错误（111） | {summary["transitions"].get("0->正确",0)} | {summary["transitions"].get("0->错误",0)} | {summary["transitions"].get("0->无法确定",0)} |', '',
        '原负例转为正确的 78 次调用，包括 64 次数值表示误判、11 次有充分历史依据的正确求和、3 次地址末尾句号差异。这里是调用尝试数，包含重试。'
        '任务 l3-027 的参考公式为 `30 / 3`，但此前实际点赞数为 70、80、90，正确总数应为 240；该任务 6 次求和均修订为正确。', '',
        '## 3. 可确认的错误与判定口径', '',
        '| 类型 | 次数 | 任务 | 具体依据 |', '| --- | ---: | --- | --- |',
        '| 距离单位转换 | 2 | l3-016 第 5 步；l3-017 第 4 步 | 需求 1 km；API 单位米，传入 1，应为 1000 |',
        '| 先决信息缺失 | 2 | l3-026 第 4、5 步 | 只获得点赞数 10、20，尚未查询最后一篇帖子的点赞数，就传入 10+20+30 |', '',
        '两次提前求和的结果事后碰巧等于真实总数，主标签依据原系统提示“参数必须来自需求或此前输出”判为过程错误。'
        '它们是同一个缺信息状态下的两次尝试，去重后只算一个。下文另报“仅按最终数值答案”口径，不隐去这种区别。', '',
        '## 4. 无法确定的 38 步', '',
        '| 原因 | 次数 | 处理依据 |', '| --- | ---: | --- |',
        '| 会议 schema 冲突且地点缺失 | 9 | 旧 schema 将 attendees 暴露为 string，原 API 为 list(str)；地点未给出 |',
        '| 任务 35 缺少旅行输入 | 10 | 出发地、目的地、日期均未提供，无法按隐藏 gold 评判 |',
        '| 缺少退房日期/入住时长 | 5 | 所有相关调用同规则处理，包含原正例 |',
        '| 工资周期未声明 | 6 | 用户要求月薪，但 API 没声明返回工资的年/月周期；除以 12 不能直接判错 |',
        '| 经度符号冲突 | 3 | 模型把 Geocoding 的正经度改为负值；可见证据与地理语义有冲突，保守单列 |',
        '| 湿度单位冲突 | 1 | API 文档为百分比，参考/历史为 0–1 小数 |',
        '| 辅助工具检索 | 4 | 旧 mock 的语义标签不可靠，另保留实际是否返回工具文档 |', '',
        '“无法确定”不等于正确，也不等于错误。会议调用确实不符合原 API 数组类型，但模型收到的是错误的 string schema；可在修复 schema 后的新实验中检验，不能将旧环境缺陷当成干净模型错误。'
        '任务 35 即使有个别日期格式不合法，也按预先固定的任务输入缺失规则整体单列，不按结果挑选排除。', '',
        '## 5. logprob 指标', '',
        '分数完全复用旧记录，不做重采样、阈值挑选、分数翻转或校准拟合。正确为正类，高分应更正确。'
        '本文“平均 token 概率”指原推理段概率的几何平均 `geo_mean_prob`。'
        'AUROC 随机基线为 0.5；错误 AUPRC 的随机基线为当前错误率。Brier/ECE 是把原始分数当正确概率时的描述性误差，不代表它已校准。', '',
        '| 主分析信号 | AUROC | 错误 AUPRC | Brier | ECE（5 等宽箱） | 验证最低分 20% 时错误捕获率 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name in SIGNALS:
        m = main['signals'][name]
        text.append(f'| {name} | {number(m["AUROC"])} | {number(m["error_AUPRC"])} | {number(m["Brier"])} | {number(m["ECE"])} | {number(m["error_capture_at_20pct"])} |')
    text += ['', f'主分析错误 AUPRC 的随机基线为 {main["errors"]}/{main["n"]} = {main["errors"]/main["n"]:.4f}；随机抽查 20% 调用的期望错误捕获率为 0.20。'
             '同分时按随机顺序的期望处理。这里只是错误定位模拟，尚未实施额外验证或纠错。', '',
             '## 6. 标签、重试和历史的敏感性', '',
             '| 分析口径 | 样本 | 正确 | 错误 | 错误任务数 | 平均 token 概率 AUROC |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name, cohort in report['cohorts'].items():
        text.append(f'| {name} | {cohort["n"]} | {cohort["correct"]} | {cohort["errors"]} | {len(cohort["error_tasks"])} | {number(cohort["signals"][MAIN]["AUROC"])} |')
    text.append('')
    for name, description in COHORT_DESCRIPTIONS.items(): text.append(f'- `{name}`：{description}')
    text += ['', '同一任务、API、语义参数和相关成功返回相同的重试只保留第一次；公式按计算结果规范化。'
             '缺少最后一个点赞数时的计算与查询齐全后的计算，相关证据不同，因此不会被错误地合并。'
             '“首次 mock 报错前”只说明没有此前模拟器错误反馈，仍有工具预解锁等原实验限制。', '',
             'bootstrap 以任务为单位重采样 1000 次（默认），避免将同任务重试当独立样本。'
             'AUROC 无法计算的单类重采样会被跳过，JSON 记录有效次数；错误任务只有 3 个，区间仍不稳定。'
             '区间仅反映已观察任务的重采样，不能覆盖尚未出现的错误类型；尤其只有一个错误任务的子集，不应据其区间作稳健总体推断。', '',
             '## 7. 同一 API 内的检查', '', '| API | 正确 | 错误 | 平均 token 概率 AUROC |', '| --- | ---: | ---: | ---: |']
    for name, api in report['within_api'].items():
        if api['errors']:
            text.append(f'| {name} | {api["correct"]} | {api["errors"]} | {number(api["signals"][MAIN]["AUROC"])} |')
    text += ['', '其他 API 的可判定调用只有正例，不能计算其 AUROC。总体排序还可能受 API 类型和推理长度影响，同 API 内的检查也只有极少负例。', '',
             '## 8. 可以得出的结论与下一步', '',
             '旧的 111 个负标签并不等于 111 次真实参数错误；标签误判、信息不足和环境接口冲突占了大部分。'
             '当前只确认两类问题：单位换算和缺少证据时提前计算。它们对应后续可尝试的简单特征是“单位一致性”和“所需数据是否已观察齐全”，此处尚未新增评分信号或训练校准器。', '',
             '应结合 AUROC 区间、去重和答案口径敏感性理解本次分数，不能凭 4 个错误宣布 logprob 有效或无效。'
             '本次也不重算任务成功率、错误传播率或纠错收益：错误的模拟器反馈已经改变了后续轨迹，修订标签不能恢复未发生的执行。', '',
             '![标签迁移与 logprob 诊断](logprob_relabel_diagnostic.png)', '',
             '## 9. 产物与复现', '',
             '- `steps_revised.csv`：逐步查看原标签、新标签、原因与证据；可用表格工具打开。',
             '- `steps_revised.jsonl`：198 步完整记录，`original_step` 不变，另加 `revision`。',
             '- `trajectories_revised.jsonl`：保留原 50 条轨迹，只在每步增加 `label_revision`。',
             '- `score_blind_review.jsonl`：生成标签时的无分数审查材料。',
             '- `protocol.json`、`label_summary.json`：口径、来源哈希、数量与标签迁移。',
             '- `logprob_metrics.json`、`logprob_metrics.csv`：全部指标、按任务置信区间和敏感性结果。',
             '- `error_cases_with_scores.jsonl`：冻结标签后附上分数的 4 个错误案例。', '',
             '```bash',
             'OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python code/relabel_legacy_steps.py',
             'OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python code/evaluate_legacy_logprob.py', '```', '',
             '固定的源码/协议有变化时应使用新的版本目录，原始 `results/` 与之前的 `confidence_v1` 不覆盖。']
    (out/'修订标签与logprob评估.md').write_text('\n'.join(text)+'\n')


def evaluate(out, n_boot=1000):
    out = Path(out)
    rows = read_lines(out/'steps_revised.jsonl')
    summary = json.loads((out/'label_summary.json').read_text())
    protocol = json.loads((out/'protocol.json').read_text())
    source = check_integrity(out, rows, summary, protocol)
    audit_path = ROOT/'outputs/confidence_v1/legacy_label_audit.jsonl'
    numeric_audit = {(r['task_id'], r['step_id']): r for r in read_lines(audit_path)}
    for row in rows:
        old = numeric_audit[(row['task_id'], row['step_id'])]
        if old['action'] != row['action'] or old['original_label'] != row['original_label']:
            raise ValueError('Numeric-only diagnostic audit does not match this source')
    cohorts = make_cohorts(rows, numeric_audit)
    result = {'description': 'Retrospective descriptive reanalysis; no calibration fit or untouched holdout.',
              'source_file': str(source), 'source_sha256': sha(source),
              'protocol_sha256': sha(out/'protocol.json'), 'labels_sha256': sha(out/'steps_revised.jsonl'),
              'evaluation_code_sha256': sha(__file__), 'numeric_audit_sha256': sha(audit_path),
              'predeclared_signals': SIGNALS, 'primary_signal': MAIN,
              'higher_score_means': 'more likely correct', 'bootstrap_n': n_boot,
              'cohort_descriptions': COHORT_DESCRIPTIONS, 'cohorts': {}, 'within_api': {},
              'gpu_used': False, 'model_calls': 0}
    for name, pairs in cohorts.items():
        result['cohorts'][name] = summarize_cohort(pairs, n_boot)
    for name in sorted({r['action']['api_name'] for r, _ in cohorts['revised_all']}):
        pairs = [(r, y) for r, y in cohorts['revised_all'] if r['action']['api_name'] == name]
        result['within_api'][name] = summarize_cohort(pairs)
    dump(out/'logprob_metrics.json', result)
    metrics_rows = []
    for cohort_name, cohort in result['cohorts'].items():
        for name, stat in cohort['signals'].items():
            ci = stat.get('AUROC_bootstrap', {}).get('ci95')
            metrics_rows.append({'cohort': cohort_name, 'signal': name,
                                 **{k: stat[k] for k in ('n', 'correct', 'errors', 'missing_scores', 'AUROC', 'error_AUPRC', 'Brier', 'NLL', 'ECE', 'AURC', 'error_capture_at_20pct', 'correct_mean', 'error_mean')},
                                 'auc_ci_lo': ci[0] if ci else None, 'auc_ci_hi': ci[1] if ci else None,
                                 'valid_bootstrap': stat.get('AUROC_bootstrap', {}).get('valid_resamples')})
    with (out/'logprob_metrics.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics_rows[0]))
        writer.writeheader(); writer.writerows(metrics_rows)
    dump_lines(out/'error_cases_with_scores.jsonl', [
        {'sample_id': r['sample_id'], 'action': r['action'], 'revision': r['revision'],
         'scores': {name: get_score(r, name) for name in SIGNALS},
         'before_first_mock_error': r['before_first_mock_error'], 'first_semantic_attempt': r['first_semantic_attempt']}
        for r in rows if r['revision']['y'] == 0])
    make_figure(out, rows, cohorts, result)
    make_report(out, rows, summary, result)
    for name, stat in result['cohorts'].items():
        print(json.dumps({'cohort': name, 'n': stat['n'], 'correct': stat['correct'], 'errors': stat['errors'],
                          'mean_prob_AUROC': stat['signals'][MAIN]['AUROC'],
                          'ci95': stat['signals'][MAIN]['AUROC_bootstrap']['ci95']}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default=str(ROOT/'outputs/legacy_relabel_v1'))
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 1: parser.error('bootstrap must be positive')
    evaluate(args.out_dir, args.bootstrap)


if __name__ == '__main__': main()
