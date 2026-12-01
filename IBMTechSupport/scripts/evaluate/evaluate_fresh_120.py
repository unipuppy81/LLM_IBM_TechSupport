"""Preliminary Base vs C1 evaluation of the separately supplied 120-item draft.
Install alongside fresh_test_experiment.py. Does not create a formal freeze or
modify the original experiment, its review files, or its results.
"""
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate import fresh_test_experiment as original
from evaluate.fresh_test_experiment import (
    require, read, save, sha, norm, clear, retrieve, ABSTAIN,
    NLI_T, APP_T, NLI_BATCH,
)

FINAL = ROOT / 'data/processed/test_fresh_120.json'
AUDIT = ROOT / 'data/processed/fresh_test_audit.json'
SEMANTIC = ROOT / 'evaluate_results/fresh_test_v1/semantic_duplicate_audit.json'
OUT = ROOT / 'evaluate_results/fresh_test_120_preliminary'


def evaluate():
    require(all(p.is_file() for p in (FINAL, AUDIT, SEMANTIC)),
            'Missing dataset or audit files; run verify_fresh_test.py first')
    records, audit, semantic = read(FINAL), read(AUDIT), read(SEMANTIC)
    dataset_hash = sha(FINAL)
    require(dataset_hash == audit['dataset_sha256'] == semantic['dataset_sha256'],
            'Dataset/audit SHA-256 mismatch')
    require(semantic['source_checks'] == 'PASS', 'Source verification failed')
    require(sha(ROOT/'data/raw/corpus.zip') == audit['corpus_sha256'], 'Corpus changed')
    require(len(records)==120 and all(type(r['is_impossible']) is bool for r in records)
            and sum(not r['is_impossible'] for r in records)==80, 'Bad dataset composition')
    require(len({r['id'] for r in records})==120 and len({norm(r['question']) for r in records})==120,
            'Duplicate dataset ID/question')
    require(all((r['answer']=='' and r['contexts']==[]) if r['is_impossible']
                else bool(r['answer'].strip()) and bool(r['contexts']) for r in records),
            'Invalid answer/context schema')
    require({r['id']:r['question'] for r in records} == {r['id']:r['question'] for r in semantic['rows']},
            'Semantic audit rows mismatch')
    require((audit['thresholds_fixed_for_future_evaluation']['nli'],
             audit['thresholds_fixed_for_future_evaluation']['applicability']) == (NLI_T, APP_T),
            'Historical threshold mismatch')
    base, rag = original.config()
    for cfg in (base, rag):
        cfg['dataset'] = {'path': FINAL.relative_to(ROOT).as_posix(), 'expected_count': 120}
        cfg['output'] = {'directory': OUT.relative_to(ROOT).as_posix()}
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from load_base_model import load_model
    from rag_pipeline import generate_rag_answer
    from evaluate.evaluate_base import generate_batch
    from evaluate.grounding_verifier_experiment import payload
    from evaluate import grounding_verifier_score_experiment as v
    from evaluate import evaluate_stage2_quality as q
    from evaluate.common import token_f1
    require(torch.cuda.is_available(),'CUDA required')
    nli_path=snapshot_download(v.MODEL,revision=v.REV,local_files_only=True)
    model_paths = {(ROOT / cfg['model']['path']).resolve() for cfg in (base, rag)}
    model_files = sorted({p for path in model_paths for p in (path.rglob('*') if path.is_dir() else [path]) if p.is_file()})
    require(all(path.exists() for path in model_paths) and bool(model_files), 'Model weights not found')
    manifest = dict(
        evaluation_type='PRELIMINARY_UNREVIEWED', dataset_sha256=dataset_hash,
        corpus_sha256=audit['corpus_sha256'], audit_sha256=sha(AUDIT),
        semantic_audit_sha256=sha(SEMANTIC), human_review='PENDING',
        semantic_review_flags=semantic['flagged'], base_config=base, rag_config=rag,
        nli_model=v.MODEL, nli_revision=v.REV, nli_threshold=NLI_T,
        app_threshold=APP_T, nli_batch=NLI_BATCH,
        code_hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'scripts').rglob('*.py'))},
        model_hashes={str(p):sha(p) for p in model_files},
        retrieval_config_hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'configs/rag').glob('*.yaml'))},
    )
    manifest_path=OUT/'run_manifest.json'
    rp=OUT/'retrieval.json'; cp=OUT/'predictions.json'
    if manifest_path.exists():
        require(read(manifest_path)==manifest, 'Run inputs changed; use a new output directory or archive previous results')
    else:
        require(not rp.exists() and not cp.exists() and not (OUT/'comparison.json').exists(), 'Untracked cached results; archive previous results')
        save(manifest_path,manifest)
    if not rp.exists():
        groups,seconds=retrieve([r['question'] for r in records])
        require(len(groups)==len(records), 'Retrieval result count mismatch')
        save(rp,dict(dataset_sha256=dataset_hash,seconds=seconds,rows=[dict(id=r['id'],documents=d) for r,d in zip(records,groups)]))
    retr=read(rp)
    require(retr['dataset_sha256']==dataset_hash,'Retrieval cache mismatch')
    def select(docs):
        out=[]; seen=set(); size=0
        for d in docs[:3]:
            if d['chunk_id'] in seen or not d['text'].strip() or size+len(d['text'])>12000:continue
            out.append(dict(chunk_id=d['chunk_id'],filename=d['filename'],text=d['text'],start=0,end=len(d['text'])))
            seen.add(d['chunk_id']);size+=len(d['text'])
        return out
    selections=[select(x['documents']) for x in retr['rows']]
    rows=read(cp) if cp.exists() else [dict(id=r['id']) for r in records]
    require([r['id'] for r in records]==[r['id'] for r in retr['rows']]==[x['id'] for x in rows],'Cache ID mismatch')
    if any('base_answer' not in x for x in rows):
        model,tok,gen=load_model(base)
        for r,x in zip(records,rows):
            if 'base_answer' not in x:
                x['base_answer']=generate_batch(model,tok,gen,[r['question']],base['prompt'])[0]
                save(cp,rows)
        del model,tok,gen;clear()
    if any('app' not in x for x in rows):
        model,tok,gen=load_model(rag)
        for r,docs,x in zip(records,selections,rows):
            if 'app' in x:continue
            if 'candidate_answer' not in x:
                a,sec,tokens=generate_rag_answer(model,tok,gen,r['question'],docs,rag['prompt']) if docs else (ABSTAIN,0.,0)
                x.update(candidate_answer=a,generation_seconds=sec,input_tokens=tokens);save(cp,rows)
            a=x['candidate_answer']
            x['app']=v.label_scores(model,tok,v.APPLICABILITY,payload(r['question'],docs,a)) if docs and a.strip() and a!=ABSTAIN else None
            save(cp,rows)
        del model,tok,gen;clear()
    if any('nli' not in x for x in rows):
        tok=AutoTokenizer.from_pretrained(nli_path,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(nli_path,local_files_only=True).to('cuda').eval()
        require([model.config.id2label[i].lower() for i in range(3)]==['contradiction','entailment','neutral'],'NLI label mismatch')
        for r,docs,x in zip(records,selections,rows):
            if 'nli' not in x:
                x['nli']=v.nli_scores(model,tok,r['question'],docs,x['candidate_answer'],NLI_BATCH) if x['app'] is not None else None
                save(cp,rows)
        del model,tok;clear()
    for x in rows:
        accept=x['app'] is not None and x['nli'] is not None and x['nli']['grounding']>=NLI_T and x['app']['probabilities']['YES']>=APP_T
        x['c1_answer']=x['candidate_answer'] if accept else ABSTAIN
    save(cp,rows)
    # Gold references enter only now, never in retrieval/generation/verifier.
    ev=None
    for r,x in zip(records,rows):
        for arm in ('base','c1'):
            k=arm+'_grade';a=x[arm+'_answer']
            if k in x:continue
            if r['is_impossible']:grade=q.fixed('NOT_APPLICABLE','No reference answer')
            elif a==ABSTAIN:grade=q.fixed('REFUSED','Exact refusal marker')
            elif not a.strip():grade=q.fixed('INCORRECT','Empty answer')
            else:
                if ev is None:ev=q.Evaluator(ROOT/rag['model']['path'])
                grade=ev.evaluate(q.CORRECT_SYSTEM,dict(question=r['question'],candidate_answer=a,reference_answer=r['answer'],reference_documents=q.gold_excerpts(r)),q.CORRECT_LABELS)
            x[k]=grade;save(cp,rows)
    del ev;clear()
    def metrics(arm):
        c=fr=ir=0;f1=0.
        for r,x in zip(records,rows):
            a=x[arm+'_answer']
            if r['is_impossible']:ir+=int(a!=ABSTAIN)
            else:
                c+=int(a!=ABSTAIN and x[arm+'_grade']['verdict']=='CORRECT')
                fr+=int(a==ABSTAIN);f1+=token_f1(a,r['answer'])
        return dict(correct=c,false_refusal=fr,impossible_response=ir,technical_correctness_pct=round(c/80*100,2),false_refusal_pct=round(fr/80*100,2),impossible_response_pct=round(ir/40*100,2),token_f1_pct=round(f1/80*100,2),youden_j_pp=round((1-fr/80-ir/40)*100,2))
    b,c=metrics('base'),metrics('c1')
    report=dict(evaluation_type='PRELIMINARY_UNREVIEWED', human_review='PENDING', semantic_review_flags=semantic['flagged'], dataset=FINAL.name,dataset_sha256=dataset_hash,threshold_origin='historical test_clean development experiment; not validation-derived',
                nli_threshold=NLI_T,app_threshold=APP_T,base=b,c1=c,
                improvement_goal_met=c['correct']>b['correct'] and c['false_refusal']<=b['false_refusal'] and c['impossible_response']<b['impossible_response'],
                note='Preliminary only: independent human review is pending; negative labels represent hypothesized missing evidence, not proven corpus-wide absence. Automatic judge; historical thresholds unchanged. Do not tune on this dataset.')
    save(OUT/'comparison.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    evaluate()
