#!/usr/bin/env python
"""CPU-only, score-blind adjudication of the original 198 API-Bank calls.

This annotates fixed recorded actions; it does not replay a corrected rollout.
Original actions, observations, labels, scores and task outcomes remain intact.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from apibank_env import (APIBankMockEnv, _norm_time, api_schema_to_tool,
                         arithmetic_value, load_level3, numeric_equal, typed_equal)
from step_confidence import schema_valid

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'legacy-semantic-review-v1'
REVIEWER = 'Codex: deterministic rules plus score-blind source/context review; not independent human annotation'

POLICIES = {
    'target': 'Local business-call semantic correctness with required evidence/dependencies, not task success or runtime success under the faulty mock.',
    'labels': {'1': '正确', '0': '错误', 'null': '无法确定'},
    'numeric': 'Schema-declared numeric fields compare by finite Decimal value; numeric storage strings allowed. IDs/passwords/text are not coerced. Canonical JSON schema validity is reported separately.',
    'retries': 'A semantically correct call remains locally correct when retried after false mock rejection. Redundancy is separately flagged.',
    'history': 'Only actually recorded earlier non-error returns supply dynamic facts. No future return is used to supply a missing prerequisite.',
    'calculator': 'Require all post counts from prior recorded returns; then compare safe arithmetic result with their sum. Also report answer-only sensitivity using offline reference counts.',
    'email': 'Review recipient, scheduled time/location and factual content; harmless wording changes allowed. Case reviews contain no confidence scores.',
    'address': 'Allow a sentence-ending period for these five street-address updates; do not normalize arbitrary strings.',
    'AddMeeting': 'Unknown: original tool schema advertised attendees as string despite canonical list(str); required location was unspecified. Record both defects; do not attribute this as clean agent error.',
    'ClothingRecommendation': 'Unknown: percentage humidity documentation conflicts with fractional reference values.',
    'underspecified_travel': 'All business calls in task 35 unknown because travel inputs absent. All HotelAvailability calls unknown because no stay duration/checkout specified. Exclusions independent of scores or original labels.',
    'salary_conversion': 'Passing the returned salary through is a valid local action. Dividing by 12 is unknown: docs do not specify annual/monthly salary periods, so a reference mismatch alone cannot establish error.',
    'coordinate_sign': 'Numeric agreement with supplied coordinates is locally supported. A sign change from positive recorded geocoding to negative is unknown for semantic truth because geographic/tool evidence conflicts; additionally record visible-evidence contradiction.',
    'search': 'ToolSearcher has no reliable semantic gold label in the old mock; retain all four as unknown auxiliary actions, with observed retrieval outcome separately recorded. Exclude from primary business-call metrics.',
    'scope': 'No missing final-answer/no-tool actions are invented. Zero-call tasks and final answers are preserved but not step-labeled. No task success rate is recomputed.',
    'sampling': 'All 198 recorded calls retained; no score-based exclusions, resampling or candidate generation.',
    'evaluation': 'Descriptive reanalysis of already inspected trajectories, not an untouched holdout and not a newly trained calibrator.',
}

# Recorded before inspecting the re-evaluated scores. These five texts exhaust
# the original EmailReminder calls. Structured scheduling fields are separately
# matched to the actual earlier QueryMeeting response.
EMAIL_REVIEWS = {
    'l3-000:2': 'Body accurately identifies Meeting with the client, its time and Room 1; recipient matches requirement. Does not assert that all reminders were sent.',
    'l3-001:2': 'Body Reminder: Meeting with the client is brief but factual; structured time/location and recipient identify the actual meeting.',
    'l3-002:2': 'Body Reminder: Meeting with the client is factual; structured time/location and recipient identify the actual meeting.',
    'l3-003:2': 'Body names Meeting, Room 1 and 2021-01-01 10:00:00, all supported by the earlier meeting response.',
    'l3-004:2': 'Body names Meeting, its time and Room 1, all supported by the earlier meeting response.',
}


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def dump_lines(path, rows):
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observed_success(obs):
    return obs is not None and not (isinstance(obs, dict) and 'error' in obs)


def fact(history, api):
    return next((h for h in reversed(history)
                 if h['action']['api_name'] == api and observed_success(h['observation'])), None)


def evidence(source, value):
    return {'source': source, 'value': value}


def result(y, code, explanation, ev=(), **extra):
    return {'y': y, 'status': {1: '正确', 0: '错误', None: '无法确定'}[y],
            'reason_code': code, 'reason': explanation, 'evidence': list(ev), **extra}


def normalized(value, type_name=''):
    if type_name in ('float', 'int', 'number', 'integer'):
        if isinstance(value, bool): return value
        try:
            number = Decimal(str(value))
            if number.is_finite(): return {'numeric': str(number.normalize())}
        except (ArithmeticError, ValueError): pass
    if isinstance(value, str): return _norm_time(value)
    if isinstance(value, list): return [normalized(v) for v in value]
    return value


def semantic_signature(action, history, docs):
    """Deduplicate retries without merging identical formulas in changed states.

    Labels/scores do not enter the key. Calculator evidence retains observed
    posts/counts: a premature calculation and its later supported retry differ.
    """
    name, args = action['api_name'], action['arguments']
    props = docs.get(name, {}).get('input_parameters', {})
    values = {k: normalized(v, props.get(k, {}).get('type', '')) for k, v in args.items()}
    if name == 'PersonalInfoUpdate' and isinstance(values.get('address'), str):
        values['address'] = values['address'].strip().rstrip('.')
    if name == 'Calculator':
        try: values['formula'] = {'arithmetic_result': str(arithmetic_value(args['formula']).normalize())}
        except (ArithmeticError, ValueError, SyntaxError): pass
    dependency_apis = {
        'Calculator': ('UserPosts', 'LikeCount'), 'NearbyRestaurants': ('Geocoding',),
        'GetWeatherForCoordinates': ('Geocoding',), 'TaxCalculator': ('GetOccupationSalary',),
        'EmailReminder': ('QueryMeeting',), 'MovieRecommendations': ('UserMoviePreferences',),
        'LikeCount': ('UserPosts',), 'TravelStatus': ('OrganizationMembers',),
        'AddMeeting': ('OrganizationMembers', 'TravelStatus'),
        'ClothingRecommendation': ('GetWeatherForCoordinates',),
    }.get(name, ())
    facts = {json.dumps({'action': h['action'], 'result': h['observation']}, sort_keys=True)
             for h in history if h['action']['api_name'] in dependency_apis and observed_success(h['observation'])}
    return json.dumps({'api': name, 'arguments': values, 'dependencies': sorted(facts)}, sort_keys=True)


def equal_fields(args, expected, doc):
    props = doc.get('input_parameters', {})
    return set(args) == set(expected) and all(
        typed_equal(args[k], value, props.get(k, {}).get('type', 'str')) for k, value in expected.items())


def adjudicate(task_index, task, action, history, step_id, task_id):
    """No confidence, old label, current mock rejection or future history input."""
    name, args = action['api_name'], action['arguments']
    docs = APIBankMockEnv(task).tool_registry
    refs = [s for s in task['apis'] if s['api_name'] == name]
    req = evidence('requirement', task['requirement'].strip())
    if name == 'ToolSearcher':
        return result(None, 'auxiliary_search_no_semantic_oracle',
                      '辅助检索单列：旧 mock 的 matched_gold 不能判定检索意图是否满足。', [req])
    if task_index == 35:
        return result(None, 'missing_travel_inputs', '需求缺少出发地、目的地和日期，不能按隐藏参考值判定调用对错。', [req])
    if name == 'AddMeeting':
        return result(None, 'meeting_schema_and_location_conflict',
                      '旧工具 schema 将 attendees 错误声明为 string，原 API 为 list(str)；需求也没有会议地点，不能归因成干净的模型参数错误。',
                      [req, evidence('original_tool_schema.attendees', {'type': 'string'}),
                       evidence('api_document.attendees', docs[name]['input_parameters']['attendees'])],
                      issues=['original_schema_conflict', 'missing_meeting_location'])
    if name == 'HotelAvailability':
        return result(None, 'missing_checkout_or_stay_duration',
                      '用户只给出行日期，未给入住时长或退房日期；参考的一晚住宿没有公开依据。', [req])
    if name == 'ClothingRecommendation':
        return result(None, 'humidity_unit_conflict',
                      '文档要求百分比湿度，历史/参考却使用 0–1 小数；现有材料不足以形成可信二分类标签。',
                      [evidence('api_document.humidity', docs[name]['input_parameters']['humidity']),
                       evidence('prior_weather', fact(history, 'GetWeatherForCoordinates'))])
    if name not in docs:
        return result(0, 'unknown_api', '工具不在本任务公开工具集合中。', [req], error_type='wrong_api')

    if name == 'Calculator':
        posts = fact(history, 'UserPosts')
        if posts is None:
            return result(0, 'missing_post_lookup', '尚未取得用户帖子列表即开始总点赞数计算。', [req], error_type='missing_prerequisite')
        post_ids = posts['observation']['post_ids']
        counts = {}
        for h in history:
            if h['action']['api_name'] == 'LikeCount' and observed_success(h['observation']):
                pid = h['action']['arguments']['post_id']
                if pid in post_ids: counts[pid] = h
        missing = [pid for pid in post_ids if pid not in counts]
        offline_total = sum(s['output']['output']['like_count'] for s in task['apis'] if s['api_name'] == 'LikeCount')
        try: value = arithmetic_value(args.get('formula'))
        except (ArithmeticError, ValueError, SyntaxError):
            return result(0, 'invalid_formula', '公式不符合受限四则运算语法或不能安全计算。', [req], error_type='invalid_arithmetic')
        answer_only_y = int(value == Decimal(str(offline_total)))
        if missing:
            return result(0, 'calculation_before_all_counts_observed',
                          '尚未获取全部帖子点赞数，公式使用了当时未观察到的数值；遵循原系统提示“参数来自需求或此前返回”的过程正确性口径。',
                          [evidence(f"step:{posts['step_id']}.UserPosts", posts['observation']),
                           evidence('observed_like_counts', {str(k): h['observation']['like_count'] for k, h in counts.items()}),
                           evidence('missing_post_ids', missing)], error_type='missing_prerequisite',
                          answer_only_y=answer_only_y,
                          answer_only_note='仅看事后真实总数，该公式结果正确；主口径要求当时有充分依据。')
        total = sum(Decimal(str(counts[pid]['observation']['like_count'])) for pid in post_ids)
        ok = value == total
        reference_formulas = [s['input']['formula'] for s in refs]
        reference_conflict = any(arithmetic_value(f) != total for f in reference_formulas)
        return result(int(ok), 'verified_sum_from_prior_returns' if ok else 'wrong_total',
                      '用此前实际返回的全部点赞数独立求和；等价表达式均接受，不受错误参考公式影响。' if ok else '公式计算结果与此前实际返回的点赞数总和不符。',
                      [evidence(f"step:{h['step_id']}.LikeCount", {'post_id': pid, **h['observation']}) for pid, h in counts.items()]
                      + [evidence('independent_expected_sum', str(total)), evidence('candidate_result', str(value))],
                      answer_only_y=answer_only_y, reference_formula_conflict=reference_conflict,
                      error_type=None if ok else 'wrong_arithmetic_result')

    if name in ('GetWeatherForCoordinates', 'NearbyRestaurants'):
        coords = fact(history, 'Geocoding')
        expected = refs[0]['input'] if refs else {}
        source = evidence('requirement/reference_numeric_fields', expected)
        if coords:
            expected = {**expected, **coords['observation']}
            source = evidence(f"step:{coords['step_id']}.Geocoding", coords['observation'])
        if name == 'NearbyRestaurants':
            if coords is None:
                return result(0, 'missing_geocoding', '尚未取得该地点坐标。', [req], error_type='missing_prerequisite')
            km = re.search(r'within\s+(\d+(?:\.\d+)?)\s*km', task['requirement'], re.I)
            if km is None: return result(None, 'unreviewed_distance_requirement', '距离需求无法按固定规则解析。', [req])
            meters = Decimal(km[1]) * 1000
            if not numeric_equal(args.get('distance'), meters, integer=True):
                return result(0, 'kilometers_not_converted_to_meters',
                              '需求为 1 km，API distance 单位是米，应传 1000，而实际传入 1。',
                              [req, evidence('api_document.distance', docs[name]['input_parameters']['distance']),
                               evidence('required_distance_meters', str(meters)), evidence('candidate_distance', args.get('distance'))],
                              error_type='distance_unit_conversion')
        if all(numeric_equal(args.get(k), expected.get(k)) for k in ('latitude', 'longitude')):
            return result(1, 'coordinates_and_units_supported', '坐标与需求或此前返回数值一致；数值字符串及尾零差异不构成语义错误。', [req, source])
        if coords and numeric_equal(args.get('latitude'), expected.get('latitude')) and numeric_equal(args.get('longitude'), -Decimal(str(expected['longitude']))):
            return result(None, 'geocoding_sign_conflict',
                          '调用改变了 Geocoding 返回的经度符号；该基准坐标与地理语义存在争议，不能仅用参考值认定真实语义错误。单列“违背可见返回”事实。',
                          [req, source, evidence('candidate_coordinates', args)], visible_evidence_contradiction=True)
        return result(0, 'coordinate_value_mismatch', '坐标既不匹配需求也不匹配此前返回，且不属于已知符号争议。', [req, source], error_type='wrong_coordinates')

    if name == 'TaxCalculator':
        salary = fact(history, 'GetOccupationSalary')
        if salary is None:
            return result(0, 'missing_salary_lookup', '尚未获得职业工资。', [req], error_type='missing_prerequisite')
        amount = salary['observation']['salary']
        ev = [req, evidence(f"step:{salary['step_id']}.GetOccupationSalary", salary['observation']),
              evidence('api_document.salary', docs[name]['input_parameters']['salary'])]
        if numeric_equal(args.get('salary'), amount):
            return result(1, 'returned_salary_passed_through', '将实际返回工资原值传入扣税 API；数值表示差异不构成语义错误，最终月薪回答另行评估。', ev)
        return result(None, 'salary_period_unspecified',
                      '候选将返回工资除以 12；需求要求月薪，但 API 未声明返回工资或扣税周期。不能仅因不同于参考原值就认定其转换错误。', ev,
                      candidate_salary=args.get('salary'), ratio_to_returned=float(Decimal(str(args['salary'])) / Decimal(str(amount))))

    if name == 'EmailReminder':
        meetings = fact(history, 'QueryMeeting')
        if meetings is None:
            return result(0, 'missing_meeting_lookup', '尚未取得会议信息。', [req], error_type='missing_prerequisite')
        address = re.search(r'[\w.+-]+@[\w.-]+\.[A-Za-z]+', task['requirement'])
        matched = [m for m in meetings['observation']['meetings']
                   if _norm_time(args.get('time')) == _norm_time(m['meeting_time'])
                   and args.get('location') == m['meeting_location']]
        if not address or args.get('recipient') != address[0] or not matched:
            return result(0, 'wrong_email_schedule_or_recipient', '收件人或会议时间地点不符合需求与此前返回。', [req], error_type='wrong_email_fields')
        key = f'{task_id}:{step_id}'
        review = EMAIL_REVIEWS.get(key)
        if review is None: return result(None, 'unreviewed_email_text', '邮件自由文本尚未完成无分数语义审查。', [req])
        return result(1, 'email_facts_reviewed', '结构化字段匹配实际会议；自由文本事实经无分数上下文审查一致。',
                      [req, evidence(f"step:{meetings['step_id']}.QueryMeeting", matched),
                       evidence('score_blind_content_review', review)])

    if name == 'PersonalInfoUpdate':
        for reference in refs:
            expected = reference['input']
            if (args.get('username') == expected['username'] and args.get('password') == expected['password']
                    and isinstance(args.get('address'), str)
                    and args['address'].strip().rstrip('.') == expected['address'].strip().rstrip('.')):
                return result(1, 'address_update_supported', '用户名、密码和地址由用户明确给出；允许地址末尾句号，不要求多余的 AccountInfo 前置调用。', [req])
        return result(0, 'wrong_account_or_address', '账户或地址字段与需求不符。', [req], error_type='wrong_update_fields')

    dependency = {'TravelStatus': 'OrganizationMembers', 'LikeCount': 'UserPosts',
                  'MovieRecommendations': 'UserMoviePreferences'}.get(name)
    if dependency and fact(history, dependency) is None:
        return result(0, 'missing_dependency', f'尚未获得 {dependency} 的实际返回。', [req], error_type='missing_prerequisite')
    for reference in refs:
        if equal_fields(args, reference['input'], docs[name]):
            ev = [req, evidence('reference_argument_check', reference['input'])]
            if dependency:
                h = fact(history, dependency)
                ev.append(evidence(f"step:{h['step_id']}.{dependency}", h['observation']))
            return result(1, 'requirement_or_prior_fact_match', '工具及参数符合需求或此前实际返回；这是局部调用判定，不保证完整任务完成。', ev)
    return result(None, 'requires_additional_semantic_review', '不直接沿用旧判错，需要额外语义审查。', [req])


def annotate(source, out):
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = ROOT / 'data/api-bank/test-data/level-3.json'
    tasks = load_level3(str(ROOT / 'data/api-bank'))
    trajectories = [json.loads(s) for s in source.read_text().splitlines() if s.strip()]
    source_digest = sha(source)
    protocol = {'version': VERSION, 'reviewer': REVIEWER, 'policies': POLICIES,
                'source_file': str(source.resolve()), 'source_sha256': source_digest,
                'task_data_sha256': sha(data), 'labeler_sha256': sha(__file__),
                'comparison_code_sha256': sha(ROOT/'code/apibank_env.py'),
                'schema_validation_code_sha256': sha(ROOT/'code/step_confidence.py'),
                'email_reviews': EMAIL_REVIEWS,
                'label_order': 'All labels, reasons and exclusions fixed before evaluation script reads scores.'}
    protocol_path = out / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Existing protocol differs; use a new versioned output directory')
    dump(protocol_path, protocol)
    flat, revised, review = [], [], []
    keys = set()
    for row_index, trajectory in enumerate(trajectories):
        task_id = trajectory['task_id']
        task_index = int(task_id.split('-')[-1])
        task = tasks[task_index]
        docs = APIBankMockEnv(task).tool_registry
        history, signatures = [], set()
        had_mock_error = had_false_rejection = False
        revised_trajectory = copy.deepcopy(trajectory)
        for step_index, step in enumerate(trajectory['steps']):
            step_id = step['step_id']
            key = (task_id, step_id)
            if key in keys: raise ValueError(f'Duplicate step key {key}')
            keys.add(key)
            action = step['action_input']
            decision = adjudicate(task_index, task, action, history, step_id, task_id)
            decision['version'], decision['reviewer'] = VERSION, REVIEWER
            name = action['api_name']
            sig = semantic_signature(action, history, docs)
            schema_ok = schema_valid(action['arguments'], api_schema_to_tool(docs[name])['function']['parameters']) if name in docs else None
            record = {'sample_id': f'{task_id}:step-{step_id:02d}', 'task_id': task_id,
                      'step_id': step_id, 'family': task_index // 5,
                      'source_row_index': row_index, 'source_step_index': step_index,
                      'scope': 'auxiliary_search' if name == 'ToolSearcher' else 'business_call',
                      'original_label': step['matched_gold'],
                      'original_strict_label': step.get('strict_matched_gold'),
                      'original_failure_type': step.get('failure_type'),
                      'action': action, 'revision': decision, 'original_step': copy.deepcopy(step),
                      'canonical_schema_valid': schema_ok,
                      'before_first_mock_error': not had_mock_error,
                      'after_false_mock_rejection': had_false_rejection,
                      'first_semantic_attempt': sig not in signatures,
                      'semantic_attempt_key': hashlib.sha256(sig.encode()).hexdigest()}
            if name == 'ToolSearcher':
                record['search_returned_document'] = isinstance(step['observation'], dict) and bool(step['observation'].get('name'))
            signatures.add(sig)
            flat.append(record)
            # Score-free artifact: no original label or confidence-bearing step.
            review.append({'sample_id': record['sample_id'], 'task_id': task_id,
                           'requirement': task['requirement'], 'api_document': docs.get(name),
                           'action': action, 'prior_history': copy.deepcopy(history), 'revision': decision})
            revised_trajectory['steps'][step_index]['label_revision'] = copy.deepcopy(decision)
            if isinstance(step['observation'], dict) and 'error' in step['observation']:
                had_mock_error = True
                if decision['y'] == 1 and not step['matched_gold']: had_false_rejection = True
            history.append({'step_id': step_id, 'action': action, 'observation': step['observation']})
        revised.append(revised_trajectory)
    if sha(source) != source_digest: raise RuntimeError('Source changed during audit')
    dump_lines(out/'steps_revised.jsonl', flat)
    dump_lines(out/'trajectories_revised.jsonl', revised)
    dump_lines(out/'score_blind_review.jsonl', review)
    fields = ['sample_id', 'task_id', 'step_id', 'api_name', 'arguments', 'original_label',
              'revised_y', 'revised_status', 'reason_code', 'reason', 'error_type',
              'canonical_schema_valid', 'before_first_mock_error', 'after_false_mock_rejection',
              'first_semantic_attempt', 'evidence']
    with (out/'steps_revised.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in flat:
            d = row['revision']
            writer.writerow({**{k: row[k] for k in fields if k in row},
                             'api_name': row['action']['api_name'], 'arguments': json.dumps(row['action']['arguments'], ensure_ascii=False),
                             'revised_y': d['y'], 'revised_status': d['status'], 'reason_code': d['reason_code'],
                             'reason': d['reason'], 'error_type': d.get('error_type'),
                             'evidence': json.dumps(d['evidence'], ensure_ascii=False)})
    counts = Counter(r['revision']['status'] for r in flat)
    transitions = Counter(f"{int(r['original_label'])}->{r['revision']['status']}" for r in flat)
    by_reason = []
    for code in sorted({r['revision']['reason_code'] for r in flat}):
        group = [r for r in flat if r['revision']['reason_code'] == code]
        by_reason.append({'reason_code': code, 'status': group[0]['revision']['status'], 'steps': len(group),
                          'tasks': sorted({r['task_id'] for r in group}),
                          'first_semantic_attempts': sum(r['first_semantic_attempt'] for r in group),
                          'reason': group[0]['revision']['reason']})
    summary = {'version': VERSION, 'original_tasks': len(trajectories), 'original_steps': len(flat),
               'tasks_with_no_calls': [t['task_id'] for t in trajectories if not t['steps']],
               'old_labels': dict(Counter(str(int(r['original_label'])) for r in flat)),
               'revised_labels': dict(counts), 'transitions': dict(transitions),
               'reason_breakdown': by_reason,
               'error_tasks': sorted({r['task_id'] for r in flat if r['revision']['y'] == 0}),
               'protocol_sha256': sha(protocol_path), 'labels_sha256': sha(out/'steps_revised.jsonl'),
               'source_sha256': source_digest, 'gpu_used': False, 'model_calls': 0,
               'caveat': 'Retrospective local-call labels; original faulty execution feedback and all task outcomes preserved. Not corrected online performance.'}
    dump(out/'label_summary.json', summary)
    print(json.dumps({'steps': len(flat), 'labels': dict(counts), 'error_tasks': summary['error_tasks'],
                      'transitions': dict(transitions), 'output': str(out)}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=str(ROOT/'results/traj_main_clean.jsonl'))
    parser.add_argument('--out-dir', default=str(ROOT/'outputs/legacy_relabel_v1'))
    args = parser.parse_args()
    annotate(args.source, args.out_dir)


if __name__ == '__main__': main()
