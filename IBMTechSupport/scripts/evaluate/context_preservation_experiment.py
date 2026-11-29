"""C1/C2/C3 on existing Test Top10 cache; original 1.5B technical Judge.
Install in IBMTechSupport/scripts/evaluate. No training or new retrieval.
Test has already been used for development; this is not an independent test.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import re
import time
from pathlib import Path
from collections import Counter
from itertools import product

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT/'evaluate_results/120/final_rag_b_v4'
BASE = ROOT/'evaluate_results/final_lora_qlora/matched_v1/final_test_v2/base'
TEST = ROOT/'data/processed/test_clean.json'
OUT = ROOT/'evaluate_results/120/context_preservation'
ABSTAIN = 'INSUFFICIENT_INFORMATION'
ARMS = ('c1','c2','c3')
CAP = 12000
NLI_T = 0.0008610437507741153
APP_T = 0.6176902055740356
# Previously explored on Test, NOT a validation-selected operating point.
TEST_APP_T = 0.2069951444864273


def require(ok, msg):
    if not ok: raise RuntimeError(msg)


def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def jsonl(p): return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def key(*parts): return hashlib.sha256(json.dumps(parts,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for i in range(10):
        try: tmp.replace(p);return
        except PermissionError:
            if i==9:raise
            time.sleep(.5*(i+1))

# Explicit technical identifiers, not general numbers. No reference answers used.
CVE = re.compile(r'\bCVE-\d{4}-\d{4,}\b',re.I)
ERR = re.compile(r'\b(?:[A-Z]{2,}[A-Z0-9]*\d{3,}[A-Z]?|[A-Z]{2}\d{5})\b')
VER = re.compile(r'(?<![\w.])\d+\.\d+(?:\.\d+){0,3}(?![\w.])')
STOP = set('the a an is are was were be been to for in on of and or with from by how why what can could should would do does did i my we you your ibm help support question details information issue problem error using use this that it need want about when where'.split())


def terms(s): return {w for w in re.findall(r'[a-z][a-z0-9]{1,}',s.casefold()) if w not in STOP}
def identifiers(s): return set(CVE.findall(s.upper())),set(ERR.findall(s)),set(VER.findall(s))


def rank_docs(question, docs):
    qc,qe,qv=identifiers(question); qt=terms(question.split('\n')[0]) or terms(question)
    def score(i):
        d=docs[i]; dc,de,dv=identifiers(d['text']); title=d['text'].split('\n',1)[0]; dt=terms(title)
        # Exact ID overlap first; versions and title similarity are soft boosts.
        # A different version is not automatically a contradiction.
        return (len(qc&dc),len(qe&de),len(qv&dv),len(qt&dt)/max(1,len(qt)),-i)
    return [docs[i] for i in sorted(range(len(docs)),key=score,reverse=True)]


def full_chunks(docs, limit=5):
    out=[]; seen=set(); used=0
    for d in docs:
        cid=d['chunk_id']; text=d['text']
        if cid in seen or not text.strip() or used+len(text)>CAP: continue
        out.append({'chunk_id':cid,'filename':d.get('filename'),'text':text,'start':0,'end':len(text)})
        seen.add(cid); used+=len(text)
        if len(out)==limit:break
    return out


def select(arm,question,docs,selected):
    byid={d['chunk_id']:d for d in docs}
    require(len(byid)==len(docs),'Duplicate retrieved chunk')
    for s in selected:
        require(s['chunk_id'] in byid,'Selected chunk absent from Top10')
        d=byid[s['chunk_id']]; require(d['text'][s['start']:s['end']]==s['text'],'Historical selected span mismatch')
    if arm=='c1': return full_chunks(docs[:3],3)
    expanded=[byid[s['chunk_id']] for s in selected]
    if arm=='c2': return full_chunks(expanded)
    if arm=='c3':
        ranked=rank_docs(question,docs)
        # Priority to three identifier/title-ranked chunks; retain B sources as budget allows.
        return full_chunks(ranked[:3]+expanded+ranked)
    raise ValueError(arm)


def load_inputs():
    m=read(SRC/'manifest.json'); cfg=m['config']; records=read(TEST); ids=[r['id'] for r in records]
    require((len(ids),len(set(ids)),sum(not r['is_impossible'] for r in records))==(120,120,80),'Test 120/80/40 required')
    bm=read(BASE/'metrics.json'); bj=read(BASE/'judge_metrics.json')
    require(m['test_sha256']==bm['spec']['test_sha256']==sha(TEST),'Test hash mismatch')
    require(bm['predictions_sha256']==bj['predictions_sha256']==sha(BASE/'predictions.jsonl'),'Base prediction hash mismatch')
    for p,h in m['baseline_sha256'].items():require(sha(BASE/p)==h,'Historical baseline changed: '+p)
    require(bj['correct']==41 and bj['denominator']==80,'Expected original 1.5B Judge Base 41/80')
    require(cfg['inference']['max_new_tokens']==160 and not cfg['inference']['do_sample'] and cfg['inference']['num_beams']==1,'Historical generation configuration changed')
    require(cfg['model']['path']=='models/Qwen2.5-1.5B-Instruct' and cfg['model']['dtype']=='float16','Historical model changed')
    require(m['nli_threshold']==NLI_T and m['applicability_threshold']==APP_T,'Historical thresholds changed')
    paths=['retrieval','selected','generated','applicability','verified','judge']
    data={p:read(SRC/(p+'.json')) for p in paths}; base=jsonl(BASE/'predictions.jsonl'); basej=jsonl(BASE/'judge_cases.jsonl')
    for rows in [*data.values(),base,basej]:require([x['id'] for x in rows]==ids,'Input ID/order mismatch')
    for r,b,d,s,g,a,v in zip(records,base,data['retrieval'],data['selected'],data['generated'],data['applicability'],data['verified']):
        require((r['question'],r['answer'],r['is_impossible'])==(b['question'],b['reference_answer'],b['is_impossible']),'Base record mismatch')
        require(len(d['documents'])==10,'Expected Top10 cache')
        select('c2',r['question'],d['documents'],s['documents'])
        require(v['prediction']==(g['candidate_answer'] if v['accepted'] else ABSTAIN),'Original candidate/prediction mismatch')
        accept= a['score'] is not None and v['nli'] is not None and a['score']['probabilities']['YES']>=APP_T and v['nli']['grounding']>=NLI_T
        require(bool(accept)==v['accepted'],'Original V4 replay mismatch')
    require(sum(not r['is_impossible'] and b['prediction']==ABSTAIN for r,b in zip(records,base))==5,'Base refusal mismatch')
    require(sum(r['is_impossible'] and b['prediction']!=ABSTAIN for r,b in zip(records,base))==34,'Base impossible mismatch')
    require(sum(not r['is_impossible'] and j['correctness']['verdict']=='CORRECT' for r,j in zip(records,basej))==41,'Base Judge cases mismatch')
    require(sum(not r['is_impossible'] and j['correctness']['verdict']=='CORRECT' for r,j in zip(records,data['judge']))==35,'Original B V4 Judge mismatch')
    files=[TEST,SRC/'manifest.json',*[SRC/(p+'.json') for p in paths],BASE/'metrics.json',BASE/'judge_metrics.json',BASE/'predictions.jsonl',BASE/'judge_cases.jsonl']
    # Verify unchanged core source files and weights against the historical manifest, if recorded.
    critical=['scripts/evaluate/evaluate_stage2_quality.py','scripts/evaluate/common.py','scripts/evaluate/grounding_verifier_score_experiment.py','scripts/evaluate/grounding_verifier_experiment.py','scripts/rag_guardrails.py','scripts/rag_pipeline.py','scripts/load_base_model.py']
    model=ROOT/cfg['model']['path']; require(model.is_dir(),'Base model not found')
    files += [ROOT/p for p in critical] + [p for p in model.rglob('*') if p.is_file()]
    oldhash={p.replace('\\','/').split('/IBMTechSupport/')[-1]:h for p,h in m['assets'].items()}
    hashes={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files}
    for p in critical:
        require(p in oldhash and hashes[p]==oldhash[p],'Original code changed: '+p+'; restore original evaluation code before comparing')
    for p,h in hashes.items():
        if p.startswith(cfg['model']['path']+'/'): require(oldhash.get(p)==h,'Original model asset changed: '+p)
    frozen={'source_files':hashes,'script':sha(Path(__file__)),'config':cfg,'nli_threshold':NLI_T,'app_threshold':APP_T,'test_tuned_app_threshold':TEST_APP_T,'max_chars':CAP,'arms':list(ARMS),'test_previously_used':True,'judge':'original 1.5B evaluate_stage2_quality.CORRECT_SYSTEM','selection':'C1 original Top3; C2 whole B-selected chunks; C3 ID/title-prioritized Top3 + B whole chunks, at most five'}
    return records,data,base,basej,bm,m,frozen


def clean():
    import torch
    gc.collect();torch.cuda.empty_cache()


def metrics(records,answers,grades,f1):
    n=sum(not r['is_impossible'] for r in records);m=len(records)-n
    c=sum(not r['is_impossible'] and a!=ABSTAIN and g['verdict']=='CORRECT' for r,a,g in zip(records,answers,grades))
    fr=sum(not r['is_impossible'] and a==ABSTAIN for r,a in zip(records,answers))
    ir=sum(r['is_impossible'] and a!=ABSTAIN for r,a in zip(records,answers))
    return dict(correct=c,false_refusal=fr,impossible_response=ir,technical_correctness_pct=round(100*c/n,2),false_refusal_pct=round(100*fr/n,2),impossible_response_pct=round(100*ir/m,2),youden_j_pp=round(100*(1-fr/n-ir/m),2),token_f1_pct=round(f1,2),all_three_improved_or_equal=c>41 and fr<=5 and ir<34,mixed_refusal_markers=sum(ABSTAIN in a and a!=ABSTAIN for a in answers),verdict_counts=dict(Counter(g['verdict'] for g in grades)))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-only',action='store_true');parser.add_argument('--arm',choices=['all',*ARMS],default='all');parser.add_argument('--out',type=Path,default=OUT);parser.add_argument('--sweep',action='store_true',help='Optional Test-only descriptive threshold search; not independent validation');args=parser.parse_args()
    records,data,base,basej,bm,m,frozen=load_inputs();cfg=m['config'];out=args.out.resolve()
    require(out.is_relative_to((ROOT/'evaluate_results').resolve()) and not out.is_relative_to(SRC.resolve()) and not out.is_relative_to(BASE.resolve()),'Unsafe output directory')
    print('Verified original 1.5B Judge, Test 120, Base 41/80; no new retrieval.',flush=True)
    print('C1/C2/C3 selection uses ONLY question and existing Top10/B-selected chunks.',flush=True)
    if args.check_only:return
    import torch
    from evaluate import grounding_verifier_score_experiment as v
    from evaluate.grounding_verifier_experiment import payload
    from evaluate import evaluate_stage2_quality as q
    from evaluate.common import token_f1
    from load_base_model import load_model
    from rag_pipeline import generate_rag_answer
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    require(torch.cuda.is_available(),'CUDA GPU required')
    import importlib.metadata
    env={'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),**{p:importlib.metadata.version(p) for p in ('transformers','sentence-transformers','huggingface-hub')}}
    frozen['environment']=env; require(env==m['environment'],'Historical runtime differs; restore same versions for exact comparison')
    nlpath=Path(snapshot_download(v.MODEL,revision=v.REV,local_files_only=True));require(v.REV==m['nli_revision'],'NLI revision changed')
    frozen['nli_revision']=v.REV
    out.mkdir(parents=True,exist_ok=True);mp=out/'manifest.json'
    if mp.exists():require(read(mp)==frozen,'Frozen inputs changed; use new --out')
    else:require(not any(out.iterdir()),'Untracked output exists');save(mp,frozen)
    arms=list(ARMS) if args.arm=='all' else [args.arm]
    ids=[r['id'] for r in records]
    selections={'b':[x['documents'] for x in data['selected']]}
    for arm in arms:
        selections[arm]=[select(arm,r['question'],d['documents'],s['documents']) for r,d,s in zip(records,data['retrieval'],data['selected'])]
        save(out/arm/'selected.json',[{'id':i,'documents':d} for i,d in zip(ids,selections[arm])])
    # Cache by actual question/context, not by arm; preserve original B generation and scores.
    cp=out/'inference_cache.json'; cache=read(cp) if cp.exists() else {}
    def ik(r,docs):return key(r['question'],docs)
    for r,docs,g,a,n in zip(records,selections['b'],data['generated'],data['applicability'],data['verified']):
        cache.setdefault(ik(r,docs),{'candidate_answer':g['candidate_answer'],'generation_seconds':g['seconds'],'input_tokens':g['input_tokens'],'app':a['score'],'nli':n['nli'],'peak_gpu_gib':g['peak_gpu_gib']})
    tasks={ik(r,docs):(r['question'],docs) for arm in arms for r,docs in zip(records,selections[arm])}
    missing=[(k,t) for k,t in tasks.items() if k not in cache or 'app' not in cache[k]]
    if missing:
        model,tok,gen=load_model(cfg)
        for i,(k,(question,docs)) in enumerate(missing,1):
            row=cache.setdefault(k,{})
            if 'candidate_answer' not in row:
                torch.cuda.reset_peak_memory_stats();a,sec,tokens=generate_rag_answer(model,tok,gen,question,docs,cfg['prompt']) if docs else (ABSTAIN,0.,0)
                row.update(candidate_answer=a,generation_seconds=sec,input_tokens=tokens,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3);save(cp,cache)
            a=row['candidate_answer'];start=time.perf_counter()
            row['app']=v.label_scores(model,tok,v.APPLICABILITY,payload(question,docs,a)) if a.strip() and a.strip()!=ABSTAIN and docs else None
            row['app_seconds']=time.perf_counter()-start;save(cp,cache);print('Generation/applicability',i,len(missing),flush=True)
        del model,tok,gen;clean()
    missing=[(k,t) for k,t in tasks.items() if 'nli' not in cache[k]]
    if missing:
        tok=AutoTokenizer.from_pretrained(str(nlpath),local_files_only=True);model=AutoModelForSequenceClassification.from_pretrained(str(nlpath),local_files_only=True).to('cuda').eval()
        require([model.config.id2label[i].lower() for i in range(3)]==['contradiction','entailment','neutral'],'NLI labels changed')
        for i,(k,(question,docs)) in enumerate(missing,1):
            row=cache[k];start=time.perf_counter();row['nli']=v.nli_scores(model,tok,question,docs,row['candidate_answer'],8) if row['app'] is not None else None
            row['nli_seconds']=time.perf_counter()-start;save(cp,cache);print('NLI',i,len(missing),flush=True)
        del model,tok;clean()
    # Gold data first used for offline judging; same original prompt/weights/labels.
    jp=out/'technical_cache.json'; grades=read(jp) if jp.exists() else {}
    def gk(r,a):return key(r['id'],a)
    for r,b,j,p,j2 in zip(records,base,basej,data['verified'],data['judge']):
        if not r['is_impossible'] and b['prediction']!=ABSTAIN:grades.setdefault(gk(r,b['prediction']),j['correctness'])
        if not r['is_impossible'] and p['prediction']!=ABSTAIN:grades.setdefault(gk(r,p['prediction']),j2['correctness'])
    allarms=['b',*arms]; candidates={arm:[cache[ik(r,docs)] for r,docs in zip(records,selections[arm])] for arm in allarms}
    pending={gk(r,x['candidate_answer']):(r,x['candidate_answer']) for arm in allarms for r,x in zip(records,candidates[arm]) if not r['is_impossible'] and x['candidate_answer']!=ABSTAIN and gk(r,x['candidate_answer']) not in grades}
    if pending:
        evaluator=q.Evaluator(ROOT/cfg['model']['path'])
        for i,(k,(r,a)) in enumerate(pending.items(),1):
            grades[k]=q.fixed('INCORRECT','Empty answer') if not a.strip() else evaluator.evaluate(q.CORRECT_SYSTEM,{'question':r['question'],'candidate_answer':a,'reference_answer':r['answer'],'reference_documents':q.gold_excerpts(r)},q.CORRECT_LABELS)
            save(jp,grades);print('Original Judge',i,len(pending),r['id'],grades[k]['verdict'],flush=True)
        del evaluator;clean()
    save(jp,grades)
    def grade(r,a):
        if r['is_impossible']:return q.fixed('NOT_APPLICABLE','No reference answer')
        if a==ABSTAIN:return q.fixed('REFUSED','Exact refusal marker')
        return grades[gk(r,a)]
    def evaluate(answers):
        gs=[grade(r,a) for r,a in zip(records,answers)]; f1=100*sum(token_f1(a,r['answer']) for r,a in zip(records,answers) if not r['is_impossible'])/80
        return metrics(records,answers,gs,f1),gs
    baseline,_=evaluate([b['prediction'] for b in base]);require(baseline['correct']==41 and baseline['token_f1_pct']==bm['token_f1_percent'],'Original baseline reproduction failed')
    report={'dataset':'test_clean.json','test_previously_used':True,'judge':'original 1.5B; known automated grading limitations','base':baseline,'arms':{}}
    for arm in allarms:
        rows=candidates[arm];raw=[x['candidate_answer'] for x in rows]
        def policy(t,u):return [x['candidate_answer'] if x['app'] is not None and (t==0 or (x['nli'] is not None and x['nli']['grounding']>=t)) and x['app']['probabilities']['YES']>=u else ABSTAIN for x in rows]
        policies={'candidate':raw,'fixed_v4':policy(NLI_T,APP_T),'app_only_dev_threshold':policy(0,APP_T),'app_only_previous_test_threshold':policy(0,TEST_APP_T)}
        results={};cases=[]
        for name,answers in policies.items():
            result,gs=evaluate(answers);results[name]=result
            if arm=='b' and name=='fixed_v4':require(answers==[x['prediction'] for x in data['verified']] and result['correct']==35,'B reproduction failed')
            cases.append({'policy':name,'rows':[{'id':r['id'],'prediction':a,'correctness':g} for r,a,g in zip(records,answers,gs)]})
        save(out/arm/'candidates.json',[{'id':r['id'],**x} for r,x in zip(records,rows)]);save(out/arm/'cases.json',cases)
        # Explicitly optional, descriptive Test-only analysis. Never automatically deploy a threshold.
        if args.sweep:
            ap=sorted({0.,1.01,*[x['app']['probabilities']['YES'] for x in rows if x['app'] is not None]}); nt=sorted({0.,1.01,*[x['nli']['grounding'] for x in rows if x['nli'] is not None]})
            correct=[not r['is_impossible'] and grade(r,a)['verdict']=='CORRECT' for r,a in zip(records,raw)]
            feasible=[]
            for t,u in product(nt,ap):
                ans=policy(t,u);accepted=[a!=ABSTAIN for a in ans];c=sum(z and ok for z,ok in zip(accepted,correct));fr=sum(not r['is_impossible'] and not z for r,z in zip(records,accepted));ir=sum(r['is_impossible'] and z for r,z in zip(records,accepted))
                if c>41 and fr<=5 and ir<34:feasible.append({'nli_threshold':t,'app_threshold':u,'correct':c,'false_refusal':fr,'impossible_response':ir})
            feasible.sort(key=lambda x:(-x['correct'],x['impossible_response'],x['false_refusal'],x['nli_threshold'],x['app_threshold']))
            save(out/arm/'test_only_feasible_thresholds.json',feasible);results['test_only_threshold_search']={'feasible_count':len(feasible),'best_descriptive':feasible[0] if feasible else None,'independent_test':False}
        report['arms'][arm]=results
        # Separate diagnostic measures; gold filenames/answers NEVER used for selection.
        n_hit=n_exact=0
        for r,docs in zip(records,selections[arm]):
            if r['is_impossible']:continue
            gold={d['filename'] for d in r['contexts']};n_hit+=any(d.get('filename') in gold for d in docs)
            ref=' '.join(r['answer'].split()).casefold();n_exact+=bool(ref) and any(ref in ' '.join(d['text'].split()).casefold() for d in docs)
        report['arms'][arm]['evidence_diagnostics']={'gold_filename_hit':n_hit,'exact_reference_contained':n_exact,'denominator':80}
    save(out/'comparison.json',report);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True);print('Completed:',out,flush=True)


if __name__=='__main__':main()
