"""Validation-only C1 score calculation and observed-score threshold sweep.
Place in IBMTechSupport/scripts/evaluate/ and run as a module.
Uses historical val_106 Top10 retrieval, never test_clean.json.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/val_106.json'
HISTORY = ROOT / 'evaluate_results/106/rag_ab/20261129T030121029173Z'
RETRIEVAL = ROOT / 'evaluate_results/106/strict_top5_recheck/run_20261127T233350341282Z/retrieval_cache.json'
OUT = ROOT / 'evaluate_results/106/c1_validation_threshold'
ABSTAIN = 'INSUFFICIENT_INFORMATION'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def select_c1(documents):
    result, seen, used = [], set(), 0
    for d in documents[:3]:
        cid, body = d['chunk_id'], d['text']
        if cid in seen or not body.strip() or used + len(body) > 12000:
            continue
        result.append(dict(chunk_id=cid, filename=d.get('filename'), text=body,
                           start=0, end=len(body)))
        seen.add(cid)
        used += len(body)
    return result


def metrics(records, rows, accepted, token_f1):
    c = fr = ir = 0
    f1 = 0.0
    for r, x, yes in zip(records, rows, accepted):
        answer = x['candidate_answer'] if yes else ABSTAIN
        if r['is_impossible']:
            ir += int(yes)
        else:
            fr += int(not yes)
            c += int(yes and x.get('verdict') == 'CORRECT')
            f1 += token_f1(answer, r['answer'])
    return dict(correct=c, false_refusal=fr, impossible_response=ir,
                technical_correctness_pct=round(100*c/77, 2),
                false_refusal_pct=round(100*fr/77, 2),
                impossible_response_pct=round(100*ir/29, 2),
                token_f1_pct=round(100*f1/77, 2),
                youden_j_pp=round(100*(1-fr/77-ir/29), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    records, retrieved = read(DATA), read(RETRIEVAL)
    hist, cases = read(HISTORY/'manifest.json'), read(HISTORY/'cases.json')
    require(digest(DATA) == hist['dataset_sha256'], 'Validation hash mismatch')
    require(digest(RETRIEVAL) == hist['cache_sha256'], 'Retrieval cache hash mismatch')
    require(len(records) == 106 and sum(not r['is_impossible'] for r in records) == 77,
            'Expected val_106: 77 answerable / 29 impossible')
    require(len(retrieved) == len(cases) == len(records), 'Input length mismatch')
    require(len({r['id'] for r in records}) == 106, 'Duplicate IDs')
    for r, d, c in zip(records, retrieved, cases):
        require((r['id'], r['question']) == (d['id'], d['question']), 'Retrieval mismatch')
        require((r['id'], r['question'], r['answer'], r['is_impossible']) ==
                (c['id'], c['question'], c['reference'], c['impossible']), 'Case mismatch')
    baseline = dict(correct=0, false_refusal=0, impossible_response=0)
    for r, case in zip(records, cases):
        b = case['base']; yes = b['answer'] != ABSTAIN
        if r['is_impossible']:
            baseline['impossible_response'] += int(yes)
        else:
            baseline['false_refusal'] += int(not yes)
            baseline['correct'] += int(yes and b['judge']['verdict'] == 'CORRECT')
    require(baseline == dict(correct=40, false_refusal=15, impossible_response=20),
            f'Unexpected Base baseline: {baseline}')
    cfg = hist['config']
    require(cfg['dataset']['path'] == 'data/processed/val_106.json', 'Not validation config')
    selections = [select_c1(d['documents']) for d in retrieved]
    print('val_106 verified; Base:', baseline)
    if args.check_only:
        return

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from load_base_model import load_model
    from rag_pipeline import generate_rag_answer
    from evaluate import grounding_verifier_score_experiment as v
    from evaluate.grounding_verifier_experiment import payload
    from evaluate import evaluate_stage2_quality as q
    from evaluate.common import token_f1
    require(torch.cuda.is_available(), 'CUDA GPU required in project environment')
    nli_path = snapshot_download(v.MODEL, revision=v.REV, local_files_only=True)
    manifest = dict(dataset='val_106.json', dataset_sha256=digest(DATA),
                    retrieval_sha256=digest(RETRIEVAL), historical_cases_sha256=digest(HISTORY/'cases.json'),
                    config=cfg, baseline=baseline, selection='C1 Top3 original chunks, 12000 characters',
                    nli_model=v.MODEL, nli_revision=v.REV,
                    verifier_code_sha256=digest(Path(v.__file__)), script_sha256=digest(Path(__file__)),
                    technical_judge_sha256=digest(Path(q.__file__)),
                    historical_test_informed_design=True, independent_test=False)
    mp = OUT/'manifest.json'; cp = OUT/'candidates.json'
    if mp.exists():
        require(read(mp) == manifest, 'Inputs changed; preserve old output and use a fresh directory')
    else:
        require(not OUT.exists() or not any(OUT.iterdir()), 'Untracked output directory')
        save(mp, manifest)
    save(OUT/'selected.json', [dict(id=r['id'], documents=d) for r,d in zip(records,selections)])
    rows = read(cp) if cp.exists() else [dict(id=r['id']) for r in records]
    require([x['id'] for x in rows] == [r['id'] for r in records], 'Resume ID mismatch')
    # Generation and applicability: no reference answers or labels used here.
    if any('app' not in x for x in rows):
        model,tok,gen = load_model(cfg)
        for r,docs,x in zip(records,selections,rows):
            if 'app' in x:
                continue
            if 'candidate_answer' not in x:
                if docs:
                    a,sec,tokens = generate_rag_answer(model,tok,gen,r['question'],docs,cfg['prompt'])
                else:
                    a,sec,tokens = ABSTAIN,0.,0
                x.update(candidate_answer=a, generation_seconds=sec, input_tokens=tokens)
                save(cp,rows)
            a = x['candidate_answer']
            x['app'] = (v.label_scores(model,tok,v.APPLICABILITY,payload(r['question'],docs,a))
                        if a.strip() and a.strip()!=ABSTAIN and docs else None)
            save(cp,rows)
        del model,tok,gen
        gc.collect(); torch.cuda.empty_cache()
    # NLI: same model, window/fragment scoring implementation as original V4.
    if any('nli' not in x for x in rows):
        tok = AutoTokenizer.from_pretrained(nli_path,local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(nli_path,local_files_only=True).to('cuda').eval()
        require([model.config.id2label[i].lower() for i in range(3)] ==
                ['contradiction','entailment','neutral'], 'NLI label mismatch')
        for r,docs,x in zip(records,selections,rows):
            if 'nli' not in x:
                x['nli'] = v.nli_scores(model,tok,r['question'],docs,x['candidate_answer'],8) if x['app'] is not None else None
                save(cp,rows)
        del model,tok
        gc.collect(); torch.cuda.empty_cache()
    # Reference labels used ONLY for offline technical evaluation and validation threshold selection.
    if any('verdict' not in x for x in rows):
        evaluator = None
        for r,x in zip(records,rows):
            if 'verdict' in x:
                continue
            a = x['candidate_answer']
            if r['is_impossible']:
                grade = q.fixed('NOT_APPLICABLE','No reference answer')
            elif a == ABSTAIN:
                grade = q.fixed('REFUSED','Exact refusal marker')
            elif not a.strip():
                grade = q.fixed('INCORRECT','Empty answer')
            else:
                if evaluator is None:
                    evaluator = q.Evaluator(ROOT/cfg['model']['path'])
                grade = evaluator.evaluate(q.CORRECT_SYSTEM,dict(question=r['question'],candidate_answer=a,
                    reference_answer=r['answer'],reference_documents=q.gold_excerpts(r)),q.CORRECT_LABELS)
            x.update(verdict=grade['verdict'],technical_grade=grade)
            save(cp,rows)
        del evaluator
        gc.collect(); torch.cuda.empty_cache()
    ap = sorted({0.,1.01,*[x['app']['probabilities']['YES'] for x in rows if x['app'] is not None]})
    nt = sorted({0.,1.01,*[x['nli']['grounding'] for x in rows if x['nli'] is not None]})
    def policy(t,u):
        return [x['app'] is not None and (t == 0 or (x['nli'] is not None and x['nli']['grounding'] >= t))
                and x['app']['probabilities']['YES'] >= u for x in rows]
    feasible=[]
    for t,u in product(nt,ap):
        ok=policy(t,u)
        c=sum(z and not r['is_impossible'] and x['verdict']=='CORRECT' for z,r,x in zip(ok,records,rows))
        fr=sum(not z and not r['is_impossible'] for z,r in zip(ok,records))
        ir=sum(z and r['is_impossible'] for z,r in zip(ok,records))
        if c>baseline['correct'] and fr<=baseline['false_refusal'] and ir<baseline['impossible_response']:
            feasible.append(dict(nli_threshold=t,app_threshold=u,correct=c,false_refusal=fr,impossible_response=ir))
    feasible.sort(key=lambda x:(-x['correct'],x['impossible_response'],x['false_refusal'],x['nli_threshold'],x['app_threshold']))
    save(OUT/'validation_feasible_thresholds.json',feasible)
    best=feasible[0] if feasible else None
    base_f1=round(100*sum(token_f1(c['base']['answer'],r['answer']) for r,c in zip(records,cases) if not r['is_impossible'])/77,2)
    report=dict(dataset='val_106.json',base={**baseline,'token_f1_pct':base_f1},
                nli_threshold_candidates=len(nt),app_threshold_candidates=len(ap),
                combinations=len(nt)*len(ap),feasible_count=len(feasible),best=best,
                c1_raw=metrics(records,rows,[x['candidate_answer']!=ABSTAIN for x in rows],token_f1),
                selected_metrics=metrics(records,rows,policy(best['nli_threshold'],best['app_threshold']),token_f1) if best else None,
                independent_test=False)
    save(OUT/'comparison.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
