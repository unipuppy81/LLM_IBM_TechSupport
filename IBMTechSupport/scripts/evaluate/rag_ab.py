"""Development-only generation-gate ablation and extractive context selection."""
import argparse
import copy
import gc
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'evaluate_results/106/strict_top5_recheck/run_20261127T233350341282Z'
DATA = ROOT / 'data/processed/val_106.json'
ABSTAIN = 'INSUFFICIENT_INFORMATION'

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def lines(p):
    return [json.loads(s) for s in p.read_text('utf8').splitlines() if s.strip()]

def select(question, docs, ranker):
    # Entire original paragraphs, including neighboring applicability context.
    candidates = []
    for d in docs[:10]:
        spans = list(re.finditer(r'\S[\s\S]*?(?=\n\s*\n|\Z)', d['text']))
        for i, span in enumerate(spans):
            start = spans[max(0, i-1)].start()
            end = spans[min(len(spans)-1, i+1)].end()
            if end-start <= 6000:
                candidates.append(dict(chunk_id=d['chunk_id'], start=start, end=end,
                                       text=d['text'][start:end], filename=d.get('filename')))
    if not candidates:
        return []
    scores = ranker.predict([(question, c['text']) for c in candidates])
    chosen = []
    for i in sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i)):
        c = candidates[i]
        if any(c['chunk_id']==x['chunk_id'] and c['start']<x['end'] and x['start']<c['end'] for x in chosen):
            continue
        if sum(len(x['text']) for x in chosen)+len(c['text']) > 12000:
            continue
        original = next(d['text'] for d in docs if d['chunk_id']==c['chunk_id'])
        assert original[c['start']:c['end']] == c['text']
        chosen.append({**c, 'selection_score': float(scores[i])})
        if len(chosen)==5:
            break
    return chosen

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--arm', choices=['all','base','strict','focused','a','b'], default='all',
                        help='Run one arm or all; score when all five arms are complete')
    args = parser.parse_args()
    records, cache = read(DATA), read(SOURCE/'retrieval_cache.json')
    manifest = read(SOURCE/'manifest.json')
    assert digest(DATA)==manifest['dataset_sha256']
    assert digest(SOURCE/'retrieval_cache.json')==manifest['cache_sha256']
    assert len(records)==106 and sum(not r['is_impossible'] for r in records)==77
    assert [(r['id'],r['question']) for r in records]==[(r['id'],r['question']) for r in cache]
    config = manifest['config']
    import yaml
    base_prompt = yaml.safe_load((ROOT/'configs/base/v1.yaml').read_text('utf-8-sig'))['prompt']
    frozen = dict(config=config, base_prompt=base_prompt, dataset_sha256=digest(DATA),
                  cache_sha256=digest(SOURCE/'retrieval_cache.json'),
                  selection={'max_spans':5,'max_characters':12000,'max_span_characters':6000,'neighbors':1},
                  success='More correct than Base and no more impossible responses on val_106; development only',
                  source_sha256={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'scripts').rglob('*.py')})
    print('Verified val_106 and historical retrieval cache.', flush=True)
    if args.check_only:
        print(json.dumps(read(SOURCE/'comparison.json')['counts']), flush=True)
        return
    out = args.run or ROOT/'evaluate_results/106/rag_ab'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if out.exists():
        assert read(out/'manifest.json')==frozen, 'Run inputs changed'
    else:
        out.mkdir(parents=True)
        save(out/'manifest.json', frozen)
    print('RUN:',out,flush=True)
    import torch
    from load_base_model import load_model
    from rag_pipeline import generate_rag_answer
    from rag_guardrails import answer_with_guardrails, judge_evidence
    from rag_guardrails_per_document import choose_guardrail_runner
    from evaluate.evaluate_base import generate_batch
    from sentence_transformers import CrossEncoder
    from huggingface_hub import snapshot_download
    variants=['base','strict','focused','a','b']
    if not (out/'selected.json').exists():
        path=snapshot_download('cross-encoder/ms-marco-MiniLM-L6-v2',local_files_only=True)
        ranker=CrossEncoder(path,device='cuda',max_length=512)
        start=time.perf_counter()
        selections=[]
        for i,r in enumerate(cache,1):
            selections.append(select(r['question'],r['documents'],ranker))
            print('select',i,flush=True)
        save(out/'selected.json',selections)
        save(out/'selection_runtime.json',{'seconds':time.perf_counter()-start,'device':'cuda','max_length':512})
        del ranker; gc.collect(); torch.cuda.empty_cache()
    selected=read(out/'selected.json')
    model,tok,gen=load_model(config)
    for variant in variants:
        if args.arm != 'all' and variant != args.arm:
            continue
        p=out/f'{variant}.jsonl'
        done=lines(p) if p.exists() else []
        assert [r['id'] for r in done]==[r['id'] for r in records[:len(done)]]
        with p.open('a',encoding='utf8') as f:
            for i in range(len(done),len(records)):
                q=cache[i]['question']; docs=copy.deepcopy(cache[i]['documents'])
                torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
                if variant=='base':
                    answer=generate_batch(model,tok,gen,[q],base_prompt)[0]
                    result={'answer':answer,'status':'GENERATOR_ABSTAINED' if answer==ABSTAIN else 'BASE_RESPONSE'}
                else:
                    kwargs={}
                    actual=[]
                    if variant=='a':
                        def gate(m,t,question,documents):
                            v=judge_evidence(m,t,question,documents)
                            actual.append(v)
                            return {**v,'decision':'YES'} if len(documents)==len(docs) else v
                        kwargs['judge_fn']=gate
                    if variant=='b':
                        docs=selected[i]
                        kwargs['judge_fn']=lambda *a: {'decision':'YES','raw':'BYPASSED_BY_EXPERIMENT','seconds':0}
                    runner=choose_guardrail_runner({**config,'guardrails':{**config['guardrails'],
                        'top5_recheck':variant=='focused','top5_recheck_method':'focused'}})
                    result=runner(question=q,retrieved_documents=docs,model=model,tokenizer=tok,
                        generation_config=gen,prompt_config=config['prompt'],generate_answer=generate_rag_answer,
                        top_k=5,retry_top_k=10,**kwargs)
                    result['actual_evidence_judgments']=actual
                result.update(id=records[i]['id'],seconds=time.perf_counter()-start,
                              peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
                f.write(json.dumps(result,ensure_ascii=False)+'\n'); f.flush()
                print(variant,i+1, result['status'],flush=True)
    del model,tok,gen; gc.collect(); torch.cuda.empty_cache()
    if any(not (out/f'{v}.jsonl').exists() or len(lines(out/f'{v}.jsonl'))!=len(records) for v in variants):
        print('Selected arm completed. Run the remaining arms with --run',out,flush=True)
        return
    from evaluate import evaluate_stage2_quality as quality
    evaluator=quality.Evaluator(ROOT/config['model']['path'])
    predictions={v:lines(out/f'{v}.jsonl') for v in variants}
    cases=[]; counts={v:Counter() for v in variants}
    for i,r in enumerate(records):
        memo={}; case={'id':r['id'],'question':r['question'],'reference':r['answer'],'impossible':r['is_impossible']}
        for v in variants:
            pred=predictions[v][i]; answer=pred['answer']; c=counts[v]
            if r['is_impossible']:
                judged=quality.fixed('NOT_APPLICABLE','Impossible'); c['impossible_responses']+=answer!=ABSTAIN
            elif answer==ABSTAIN:
                judged=quality.fixed('REFUSED','Answerable'); c['false_refusals']+=1
            else:
                if answer not in memo:
                    memo[answer]=evaluator.evaluate(quality.CORRECT_SYSTEM,{'question':r['question'],
                        'candidate_answer':answer,'reference_answer':r['answer'],
                        'reference_documents':quality.gold_excerpts(r)},quality.CORRECT_LABELS)
                judged=memo[answer]; c['correct']+=judged['verdict']=='CORRECT'
            c['status:'+pred['status']]+=1
            case[v]={'answer':answer,'judge':judged}
        cases.append(case)
        save(out/'cases.partial.json',cases)
        print('score',i+1,flush=True)
    save(out/'cases.json',cases)
    save(out/'comparison.json',{'counts':counts,'answerable':77,'impossible':29,'independent_test':False})
    print('Completed:',out,flush=True)

if __name__=='__main__':
    main()
