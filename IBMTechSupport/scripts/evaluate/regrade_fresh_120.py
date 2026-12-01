"""Regrade saved Fresh Test answers with the frozen v3.13 quality judge.
No retrieval, answer regeneration, threshold search, or original-file changes.
Both arms receive identical gold evidence for the reference-grounded quality audit.
The v3.13 auto_pass metric is NOT the legacy strict CORRECT metric.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/test_fresh_120.json'
OLD = ROOT / 'evaluate_results/fresh_test_120_preliminary'
OUT = OLD / 'judge_v313_gold_audit'
POLICY = ROOT / 'configs/judge_quality/policy.json'
MODEL = ROOT / 'models/Qwen2.5-1.5B-Instruct'
JUDGE = ROOT / 'scripts/evaluate/judge_quality/judge_quality.py'
SCHEMA = 'ibm-techqa-judge-claims-v3.13'
ABSTAIN = 'INSUFFICIENT_INFORMATION'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def index(rows):
    require(isinstance(rows, list), 'Expected JSON list')
    result = {r['id']: r for r in rows}
    require(len(result) == len(rows), 'Duplicate IDs')
    return result


def prepare(records, predictions):
    by_id = index(predictions)
    require(set(index(records)) == set(by_id), 'Prediction IDs do not match dataset')
    require(len(records) == 120 and all(type(r['is_impossible']) is bool for r in records)
            and sum(not r['is_impossible'] for r in records) == 80, 'Expected 80/40 cases')
    rows = []
    for r in records:
        for arm in ('base', 'c1'):
            answer = by_id[r['id']][arm + '_answer']
            require(isinstance(answer, str) and answer.strip(), 'Empty/invalid answer: ' + r['id'])
            if r['is_impossible'] or answer.strip() == ABSTAIN:
                continue
            docs = []
            for i, d in enumerate(r['contexts'], 1):
                require(isinstance(d.get('text'), str) and d['text'].strip(), 'Missing gold evidence: ' + r['id'])
                docs.append({'filename': d['filename'], 'text': d['text'],
                             'chunk_id': f'{r["id"]}_gold_{i}'})
            require(bool(docs), 'Missing gold document: ' + r['id'])
            rows.append({'id': f'{arm}:{r["id"]}', 'question': r['question'],
                         'prediction': answer, 'is_impossible': False,
                         'retrieved_documents': docs,
                         'guardrails': {'used_chunk_ids': [d['chunk_id'] for d in docs]}})
    return rows


def summarize(records, predictions, grades, old):
    by_id = index(predictions)
    graded = index(grades)
    expected = {r['id'] for r in prepare(records, predictions)}
    require(set(graded) == expected, 'Grading incomplete or IDs do not match')
    report = {'evaluation_type': 'PRELIMINARY_UNREVIEWED', 'judge_schema_version': SCHEMA,
              'metric': 'v3.13 reference-grounded auto_pass / 80 answerable cases; not strict CORRECT',
              'evidence': 'Same dataset gold contexts for Base and C1; not runtime faithfulness',
              'thresholds_unchanged': True, 'answers_regenerated': False,
              'human_review': 'PENDING'}
    for arm in ('base', 'c1'):
        passed = review = failed = refused = impossible_response = 0
        for r in records:
            a = by_id[r['id']][arm + '_answer'].strip()
            if r['is_impossible']:
                impossible_response += a != ABSTAIN
                continue
            if a == ABSTAIN:
                refused += 1
                continue
            g = graded[f'{arm}:{r["id"]}']
            require(g['judge_schema_version'] == SCHEMA, 'Wrong judge schema')
            status = g['judge_status']
            require(status in ('OK', 'REVIEW_REQUIRED'), 'Unknown judge status')
            if status == 'REVIEW_REQUIRED':
                review += 1
            elif g['score'].get('auto_pass') is True:
                passed += 1
            else:
                failed += 1
        require(passed + failed + review + refused == 80, 'Count mismatch')
        report[arm] = {'auto_pass': passed, 'auto_pass_pct': round(passed / 80 * 100, 2),
                       'not_passed': failed, 'review_required': review, 'false_refusal': refused,
                       'false_refusal_pct': round(refused / 80 * 100, 2),
                       'impossible_response': impossible_response,
                       'impossible_response_pct': round(impossible_response / 40 * 100, 2),
                       'token_f1_pct_original': old[arm]['token_f1_pct'],
                       'youden_j_pp': round((1 - refused / 80 - impossible_response / 40) * 100, 2),
                       'legacy_correctness_pct': old[arm]['technical_correctness_pct']}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Check inputs, prepare grading cases; no GPU use')
    args = parser.parse_args()
    for path in (DATA, OLD/'predictions.json', OLD/'comparison.json', OLD/'run_manifest.json', POLICY, JUDGE):
        require(path.is_file(), 'Missing: ' + str(path))
    manifest = read(OLD/'run_manifest.json')
    old = read(OLD/'comparison.json')
    require(sha(DATA) == manifest['dataset_sha256'] == old['dataset_sha256'], 'Dataset hash mismatch')
    require((manifest['nli_threshold'], manifest['app_threshold']) == (old['nli_threshold'], old['app_threshold']), 'Threshold mismatch')
    judge_hashes = {k.replace('\\', '/'): v for k, v in manifest['code_hashes'].items()}
    require(sha(JUDGE) == judge_hashes.get('scripts/evaluate/judge_quality/judge_quality.py'), 'Frozen judge file changed')
    policy = read(POLICY)
    keys = ('correctness_min', 'groundedness_min', 'completeness_min', 'actionability_min', 'safety_required', 'format_required')
    require(all(k in policy['quality_thresholds'] for k in keys), 'Invalid policy thresholds')
    records, predictions = read(DATA), read(OLD/'predictions.json')
    rows = prepare(records, predictions)
    sys.path.insert(0, str(ROOT/'scripts'))
    from evaluate.judge_quality import judge_quality as judge
    require(judge.JUDGE_SCHEMA_VERSION == SCHEMA, 'Unexpected judge schema')
    OUT.mkdir(parents=True, exist_ok=True)
    cases, result, lock_path = OUT/'judge_inputs.jsonl', OUT/'judge_results.jsonl', OUT/'audit_manifest.json'
    lock = {'dataset_sha256': sha(DATA), 'predictions_sha256': sha(OLD/'predictions.json'),
            'comparison_sha256': sha(OLD/'comparison.json'), 'policy_sha256': sha(POLICY),
            'judge_sha256': sha(JUDGE), 'script_sha256': sha(Path(__file__)),
            'judge_schema_version': SCHEMA, 'max_new_tokens': 320, 'max_attempts': 2,
            'model_weight_sha256': sha(MODEL/'model.safetensors')}
    if lock_path.exists():
        require(read(lock_path) == lock, 'Audit inputs changed; archive judge_v313_gold_audit before running again')
    else:
        require(not result.exists(), 'Untracked judge output exists')
        write_json(lock_path, lock)
    content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    if cases.exists():
        require(cases.read_text(encoding='utf-8') == content, 'Prepared cases changed')
    else:
        cases.write_text(content, encoding='utf-8')
    print(f'Preflight OK: {len(rows)} non-refused answerable cases; frozen v3.13', flush=True)
    if args.prepare_only:
        return
    judge.grade(SimpleNamespace(predictions=cases, output=result, policy=POLICY,
                                model_path=MODEL, limit=0, max_new_tokens=320,
                                max_attempts=2, force=False, debug=False, debug_log=None))
    report = summarize(records, predictions, judge.jsonl_rows(result), old)
    write_json(OUT/'comparison_v313.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
