"""Evaluate four frozen adapters on Fresh 120 using the same v3.13 gold audit.
Reuse the original Base/C1 answers, retrieval cache and v3.13 results.
No training, retrieval, threshold optimization, or legacy CORRECT_SYSTEM grading.
Install in IBMTechSupport/scripts/evaluate/.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
DATA = ROOT / 'data/processed/test_fresh_120.json'
OLD = ROOT / 'evaluate_results/fresh_test_120_preliminary'
AUDIT = OLD / 'judge_v313_gold_audit'
OUT = ROOT / 'evaluate_results/fresh_test_120_six_models_v313'
MODEL = ROOT / 'models/Qwen2.5-1.5B-Instruct'
POLICY = ROOT / 'configs/judge_quality/policy.json'
JUDGE = ROOT / 'scripts/evaluate/judge_quality/judge_quality.py'
SCHEMA = 'ibm-techqa-judge-claims-v3.13'
ABSTAIN = 'INSUFFICIENT_INFORMATION'
NLI_T = 0.0003734179772436619
APP_T = 0.29709747433662415
NLI_BATCH = 8
DATA_HASH = 'b8258ce0fede666ac1b7714c6c3b2c83a41950e29bc8ca7215bcd560bf76ab34'
# Historical frozen adapter hashes, from final_test_v2/freeze.json (commit 320d8d3).
ARMS = {
    'base_lora': ('closed', False, 'models/finetuning/finetuning/train_clean_ver2/run_20261127_134955_078761/lora',
                  '5112f6b7360d7d4b39ebbc7a4c94032dbed778c71cd8b11235515599c8aa4364',
                  'edf272a0ed5f1ab81033255b5de9168b34c03f8fa267bc5a3b6492fe9941a257'),
    'base_qlora': ('closed', True, 'models/finetuning/final_lora_qlora/matched_v1/closed/qlora',
                   '9d919004c6917324e4034c6a0aaafc4a432f7b541f9a96803fe2ac97635fc3ec',
                   '7e16d7d4703fa1709c2fab6112f4717d4735be43852c63992fb6f0bf6a8f2f45'),
    'c1_lora': ('rag', False, 'models/finetuning/data_composition_test3/run_20261127_003107_337442/lora',
                '9d919004c6917324e4034c6a0aaafc4a432f7b541f9a96803fe2ac97635fc3ec',
                '9fa25749338ca594bbc2cae5de2e6f025f2decbecfc149b894e9c53228c1647e'),
    'c1_qlora': ('rag', True, 'models/finetuning/final_lora_qlora/matched_v1/context/qlora',
                 'c7dd481e38b35a660840cf48a59278eccd8958474e03c4f9dde0a1faf370cbf1',
                 '1661b14972f9166e07c0d9e3431e50f70c9a78e3c0cdc871c767786a544f6b83'),
}
# Hashes of the supplied, completed Fresh 120 artifacts. Never regenerate them.
PREVIOUS = {
    'retrieval.json': '1c1f3e0f03d61118f70a583bb38069d0e51be747ddbd04cee8f23f02d235c35d',
    'predictions.json': 'f093168bbce27cc14e32c9e0fd78ca3c4b3a31b6cf988ca662fe8d39b2a03fde',
    'run_manifest.json': '0bdd076cb9ccd7de995d3702bac959aae933e447a186d0242dd4478cdd53f5c4',
    'judge_v313_gold_audit/judge_inputs.jsonl': '3c68366d5d40f4380e74472d64ea8b3b37dc49d9f0a9aee5582af79fe1d817d1',
    'judge_v313_gold_audit/judge_results.jsonl': '0a94144fbbaa04fe73261cf93b8c2fe7726d4b1a36e109a190316911c1a82329',
    'judge_v313_gold_audit/comparison_v313.json': '54f0bdc1be584448df91a8d4ce6d5a830d774c9ad15a7c0811f03882e95678e9',
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path, digest, text=False):
    require(path.is_file(), f'Missing file: {path}')
    require(bool(digest), f'Missing frozen hash: {path}')
    if sha(path) == digest:
        return
    # Git on Windows can change only line endings in text assets.
    if text:
        raw = path.read_bytes().replace(b'\r\n', b'\n')
        if digest in (hashlib.sha256(raw).hexdigest(),
                      hashlib.sha256(raw.replace(b'\n', b'\r\n')).hexdigest()):
            return
    raise RuntimeError(f'Frozen file hash mismatch: {path}')


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def by_id(rows):
    result = {r['id']: r for r in rows}
    require(len(result) == len(rows), 'Duplicate IDs')
    return result


def select(docs):
    """Exact C1 selection from evaluate_fresh_120.py, not full IBM documents."""
    out, seen, size = [], set(), 0
    for d in docs[:3]:
        if d['chunk_id'] in seen or not d['text'].strip() or size + len(d['text']) > 12000:
            continue
        out.append(dict(chunk_id=d['chunk_id'], filename=d['filename'], text=d['text'],
                        start=0, end=len(d['text'])))
        seen.add(d['chunk_id'])
        size += len(d['text'])
    return out


def accepted(row):
    return (row['app'] is not None and row['nli'] is not None
            and row['nli']['grounding'] >= NLI_T
            and row['app']['probabilities']['YES'] >= APP_T)


def judge_rows(records, answers, arm):
    """Same gold-document structure as regrade_fresh_120.prepare()."""
    out = []
    for r in records:
        a = answers[r['id']]
        if r['is_impossible'] or a.strip() == ABSTAIN or not a.strip():
            continue
        docs = [dict(filename=d['filename'], text=d['text'], chunk_id=f'{r["id"]}_gold_{i}')
                for i, d in enumerate(r['contexts'], 1)]
        require(bool(docs) and all(d['text'].strip() for d in docs), f'Missing gold: {r["id"]}')
        out.append(dict(id=f'{arm}:{r["id"]}', question=r['question'], prediction=a,
                        is_impossible=False, retrieved_documents=docs,
                        guardrails={'used_chunk_ids': [d['chunk_id'] for d in docs]}))
    return out


def summarize(records, answers, grades, arm, token_f1):
    graded = by_id(grades)
    require(set(graded) == {r['id'] for r in judge_rows(records, answers, arm)}, f'Incomplete grades: {arm}')
    passed = failed = review = refused = impossible_response = empty = 0
    f1 = 0.0
    for r in records:
        a = answers[r['id']]
        if r['is_impossible']:
            impossible_response += a.strip() != ABSTAIN
            continue
        f1 += token_f1(a, r['answer'])
        if a.strip() == ABSTAIN:
            refused += 1
        elif not a.strip():
            failed += 1
            empty += 1
        else:
            g = graded[f'{arm}:{r["id"]}']
            require(g['judge_schema_version'] == SCHEMA, 'Wrong Judge schema')
            require(g['judge_status'] in ('OK', 'REVIEW_REQUIRED'), 'Unknown Judge status')
            if g['judge_status'] == 'REVIEW_REQUIRED':
                review += 1
            elif g['score'].get('auto_pass') is True:
                passed += 1
            else:
                failed += 1
    require(passed + failed + review + refused == 80, 'Answerable count mismatch')
    return dict(auto_pass=passed, auto_pass_pct=round(passed/80*100, 2),
                not_passed=failed, review_required=review, empty_answerable=empty,
                false_refusal=refused, false_refusal_pct=round(refused/80*100, 2),
                impossible_response=impossible_response, impossible_response_pct=round(impossible_response/40*100, 2),
                token_f1_pct=round(f1/80*100, 2),
                youden_j_pp=round((1-refused/80-impossible_response/40)*100, 2),
                technical_correctness_pct=None)


def preflight():
    verify(DATA, DATA_HASH, text=True)
    for name, digest in PREVIOUS.items():
        verify(OLD/name, digest, text=True)
    manifest, audit = read(OLD/'run_manifest.json'), read(AUDIT/'audit_manifest.json')
    require(manifest['dataset_sha256'] == audit['dataset_sha256'] == DATA_HASH, 'Dataset provenance mismatch')
    require((manifest['nli_threshold'], manifest['app_threshold'], manifest['nli_batch']) == (NLI_T, APP_T, NLI_BATCH), 'C1 configuration changed')
    require(audit['judge_schema_version'] == SCHEMA and (audit['max_new_tokens'], audit['max_attempts']) == (320, 2), 'Judge settings changed')
    verify(OLD/'comparison.json', audit['comparison_sha256'], text=True)
    verify(POLICY, audit['policy_sha256'], text=True)
    verify(JUDGE, audit['judge_sha256'], text=True)
    verify(MODEL/'model.safetensors', audit['model_weight_sha256'])
    # Check generation and verification implementation against the prior run.
    hashes = {k.replace('\\', '/'): v for k, v in manifest['code_hashes'].items()}
    for name in ('scripts/load_base_model.py', 'scripts/rag_pipeline.py',
                 'scripts/evaluate/evaluate_base.py', 'scripts/evaluate/common.py',
                 'scripts/evaluate/grounding_verifier_experiment.py',
                 'scripts/evaluate/grounding_verifier_score_experiment.py',
                 'scripts/finetuning/run_final_qlora.py', 'scripts/evaluate/judge_quality/judge_quality.py'):
        verify(ROOT/name, hashes.get(name), text=True)
    # Verify actual model assets, not Hugging Face download metadata.
    for name in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json'):
        matches = [v for k, v in manifest['model_hashes'].items() if k.replace('\\', '/').endswith('/Qwen2.5-1.5B-Instruct/'+name)]
        require(len(matches) == 1, f'Missing model asset hash: {name}')
        verify(MODEL/name, matches[0], text=True)
    for arm, (_, _, path, config_hash, weights_hash) in ARMS.items():
        verify(ROOT/path/'adapter_config.json', config_hash, text=True)
        verify(ROOT/path/'adapter_model.safetensors', weights_hash)
    records, original, retr = read(DATA), read(OLD/'predictions.json'), read(OLD/'retrieval.json')
    ids = [r['id'] for r in records]
    require(len(ids)==len(set(ids))==120 and all(type(r['is_impossible']) is bool for r in records)
            and sum(not r['is_impossible'] for r in records)==80, 'Expected 80/40 data')
    require(ids == [r['id'] for r in original] == [r['id'] for r in retr['rows']], 'Original cache IDs/order differ')
    require(retr['dataset_sha256'] == DATA_HASH, 'Retrieval dataset mismatch')
    selections = [select(r['documents']) for r in retr['rows']]
    old_answers = {a: {r['id']: r[a+'_answer'] for r in original} for a in ('base','c1')}
    expected = {r['id']: r for a in ('base','c1') for r in judge_rows(records, old_answers[a], a)}
    require(by_id(jsonl(AUDIT/'judge_inputs.jsonl')) == expected, 'Original Judge inputs differ')
    old_grades = by_id(jsonl(AUDIT/'judge_results.jsonl'))
    require(set(old_grades) == set(expected) and all(g['judge_schema_version']==SCHEMA for g in old_grades.values()), 'Original grades incomplete')
    lock = dict(dataset_sha256=DATA_HASH, original_hashes=PREVIOUS, audit_sha256=sha(AUDIT/'audit_manifest.json'),
                original_comparison_sha256=audit['comparison_sha256'], judge_sha256=audit['judge_sha256'],
                policy_sha256=audit['policy_sha256'], model_weight_sha256=audit['model_weight_sha256'],
                script_sha256=sha(Path(__file__)), arms={a:list(v) for a,v in ARMS.items()},
                nli_threshold=NLI_T, app_threshold=APP_T, nli_batch=NLI_BATCH,
                judge_schema_version=SCHEMA, judge_max_new_tokens=320, judge_max_attempts=2)
    lock_path = OUT/'run_manifest.json'
    if lock_path.exists():
        require(read(lock_path)==lock, 'Run lock changed. Keep the original output; use a separate directory for a new run.')
    else:
        require(not OUT.exists() or not any(OUT.iterdir()), 'Existing output without run lock')
        save(lock_path, lock)
    return manifest, records, selections, old_answers, old_grades


def clear():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_arm(arm, manifest, records, selections):
    import torch
    from finetuning.run_final_qlora import load_inference
    from load_base_model import load_model
    from evaluate.evaluate_base import generate_batch
    from rag_pipeline import generate_rag_answer
    from evaluate.grounding_verifier_experiment import payload
    from evaluate import grounding_verifier_score_experiment as v
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    kind, quantized, adapter, _, _ = ARMS[arm]
    cfg = manifest['base_config' if kind=='closed' else 'rag_config']
    require(cfg['inference']['max_new_tokens']==160 and cfg['inference']['do_sample'] is False
            and cfg['inference']['num_beams']==1 and cfg['inference']['batch_size']==1, 'Unexpected generation configuration')
    path = OUT/arm/'predictions.json'
    rows = read(path) if path.exists() else [{'id': r['id']} for r in records]
    require([x['id'] for x in rows]==[r['id'] for r in records], 'Saved predictions differ')
    if kind=='rag':
        require((v.MODEL, v.REV)==(manifest['nli_model'], manifest['nli_revision']), 'NLI model changed')
        nli_path = snapshot_download(v.MODEL, revision=v.REV, local_files_only=True)
    if any('candidate_answer' not in x for x in rows):
        model, tok, gen = load_inference(cfg, ROOT/adapter, quantized)
        for r, docs, x in zip(records, selections, rows):
            if 'candidate_answer' in x:
                continue
            if kind=='closed':
                a = generate_batch(model, tok, gen, [r['question']], cfg['prompt'])[0]
            else:
                a, sec, tokens = generate_rag_answer(model, tok, gen, r['question'], docs, cfg['prompt']) if docs else (ABSTAIN,0.,0)
                x.update(generation_seconds=sec, input_tokens=tokens)
            require(isinstance(a,str), 'Invalid generated answer')
            x['candidate_answer'] = a
            save(path, rows)
        del model, tok, gen
        clear()
    if kind=='rag':
        # Unadapted FP16 Base verifier for both LoRA and QLoRA, exactly as C1.
        # Separate passes avoid simultaneous GPU residency of generator and verifier.
        if any('app' not in x for x in rows):
            model, tok, gen = load_model(cfg)
            for r, docs, x in zip(records, selections, rows):
                if 'app' not in x:
                    a = x['candidate_answer']
                    x['app'] = v.label_scores(model,tok,v.APPLICABILITY,payload(r['question'],docs,a)) if docs and a.strip() and a!=ABSTAIN else None
                    save(path, rows)
            del model, tok, gen
            clear()
        if any('nli' not in x for x in rows):
            tok = AutoTokenizer.from_pretrained(nli_path, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(nli_path, local_files_only=True).to('cuda').eval()
            require([model.config.id2label[i].lower() for i in range(3)]==['contradiction','entailment','neutral'], 'NLI label mismatch')
            for r, docs, x in zip(records, selections, rows):
                if 'nli' not in x:
                    x['nli'] = v.nli_scores(model,tok,r['question'],docs,x['candidate_answer'],NLI_BATCH) if x['app'] is not None else None
                    save(path, rows)
            del model, tok
            clear()
    for x in rows:
        answer = x['candidate_answer'] if kind=='closed' or accepted(x) else ABSTAIN
        require('answer' not in x or x['answer']==answer, 'Cached final answer differs')
        x['answer'] = answer
    save(path, rows)
    return {x['id']:x['answer'] for x in rows}


def grade_arm(arm, records, answers, judge, token_f1):
    rows = judge_rows(records, answers, arm)
    dest = OUT/arm
    inputs, output = dest/'judge_inputs.jsonl', dest/'judge_results.jsonl'
    content = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)
    if inputs.exists():
        require(inputs.read_text(encoding='utf-8')==content, f'Judge inputs changed: {arm}')
    else:
        require(not output.exists(), f'Untracked Judge results: {arm}')
        inputs.write_text(content, encoding='utf-8')
    if rows:
        if output.exists() and output.stat().st_size:
            require(set(by_id(jsonl(output))) <= {r['id'] for r in rows}, 'Unexpected cached Judge IDs')
        judge.grade(SimpleNamespace(predictions=inputs, output=output, policy=POLICY, model_path=MODEL,
                                    limit=0, max_new_tokens=320, max_attempts=2,
                                    force=False, debug=False, debug_log=None))
        grades = jsonl(output)
    else:
        require(not output.exists() or not output.stat().st_size, 'Unexpected grade output')
        output.touch()
        grades = []
    clear()
    metrics = summarize(records, answers, grades, arm, token_f1)
    save(dest/'metrics.json', dict(metrics, predictions_sha256=sha(dest/'predictions.json'),
                                  judge_inputs_sha256=sha(inputs), judge_results_sha256=sha(output)))
    return metrics


def report(records, old_answers, old_grades, token_f1):
    old_report = read(AUDIT/'comparison_v313.json')
    results = {}
    for arm in ('base','c1'):
        grades = [g for k,g in old_grades.items() if k.startswith(arm+':')]
        metrics = summarize(records, old_answers[arm], grades, arm, token_f1)
        for k in ('auto_pass','auto_pass_pct','not_passed','review_required','false_refusal','false_refusal_pct','impossible_response','impossible_response_pct','youden_j_pp'):
            require(metrics[k]==old_report[arm][k], f'Original metrics mismatch: {arm}/{k}')
        require(metrics['token_f1_pct']==old_report[arm]['token_f1_pct_original'], 'Original F1 mismatch')
        results[arm] = metrics
    for arm in ARMS:
        dest = OUT/arm
        if not (dest/'metrics.json').is_file():
            continue
        m = read(dest/'metrics.json')
        for name in ('predictions','judge_inputs','judge_results'):
            file = dest/(name+('.json' if name=='predictions' else '.jsonl'))
            require(sha(file)==m[name+'_sha256'], f'Completed output changed: {file}')
        rows = read(dest/'predictions.json')
        require([r['id'] for r in rows]==[r['id'] for r in records], 'Cached IDs mismatch')
        answers = {r['id']:r['answer'] for r in rows}
        require(jsonl(dest/'judge_inputs.jsonl')==judge_rows(records,answers,arm), 'Cached Judge input mismatch')
        actual = summarize(records,answers,jsonl(dest/'judge_results.jsonl'),arm,token_f1)
        require(all(m[k]==value for k,value in actual.items()), f'Metrics mismatch: {arm}')
        results[arm] = actual
    order = ('base','base_lora','base_qlora','c1','c1_lora','c1_qlora')
    result = dict(dataset=DATA.name, dataset_sha256=DATA_HASH, answerable=80, impossible=40,
                  judge_schema_version=SCHEMA, evaluation_type='AUTOMATIC_V313_UNREVIEWED',
                  metric='auto_pass / 80; not strict technical correctness',
                  evidence='Identical dataset gold contexts for all six arms; not runtime faithfulness',
                  refusal_metric='Exact refusal marker; impossible labels not corpus-wide verified',
                  base_and_c1_reused=True, thresholds_unchanged=True,
                  complete=len(results)==6, models={k:results[k] for k in order if k in results})
    save(OUT/'comparison_v313.json', result)
    print('\nModel            AutoPass%   Review  FalseRef%  ImpResp%       F1%       J', flush=True)
    for k,m in result['models'].items():
        print(f"{k:15} {m['auto_pass_pct']:9.2f} {m['review_required']:8d} {m['false_refusal_pct']:10.2f} {m['impossible_response_pct']:9.2f} {m['token_f1_pct']:9.2f} {m['youden_j_pp']:7.2f}")
    print('Result:', OUT/'comparison_v313.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('all', *ARMS), default='all')
    parser.add_argument('--preflight-only', action='store_true', help='Verify inputs; no generation or Judge inference')
    args = parser.parse_args()
    manifest, records, selections, old_answers, old_grades = preflight()
    from evaluate.judge_quality import judge_quality as judge
    from evaluate.common import token_f1
    require(judge.JUDGE_SCHEMA_VERSION==SCHEMA, 'Judge schema mismatch')
    print('Preflight OK: frozen Fresh 120, four adapters, existing Base/C1 results', flush=True)
    report(records,old_answers,old_grades,token_f1)
    if args.preflight_only:
        return
    import torch
    require(torch.cuda.is_available(), 'CUDA required')
    for arm in ARMS if args.model=='all' else (args.model,):
        if (OUT/arm/'metrics.json').exists():
            print(f'{arm}: completed; reuse', flush=True)
            continue
        print(f'{arm}: generation / v3.13', flush=True)
        answers = generate_arm(arm,manifest,records,selections)
        grade_arm(arm,records,answers,judge,token_f1)
        report(records,old_answers,old_grades,token_f1)


if __name__=='__main__':
    main()
