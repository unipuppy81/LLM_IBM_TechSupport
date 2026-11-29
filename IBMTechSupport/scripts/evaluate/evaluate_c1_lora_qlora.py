"""Evaluate ONLY C1 RAG + context LoRA/QLoRA on test_clean (120).
Install in IBMTechSupport/scripts/evaluate. No training, no new retrieval,
no threshold search. Original 1.5B verifier and technical Judge are fixed.
Test-selected settings: this is descriptive, not independent validation.
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
from evaluate import context_preservation_experiment as cp

ROOT=cp.ROOT
OUT=ROOT/'evaluate_results/120/final_c1_adapters'
PREV=cp.OUT
NLI_T=0.0003734179772436619
APP_T=0.29709747433662415
ARMS=('lora','qlora')


def aligned(rows,records):
    cp.require([x['id'] for x in rows]==[r['id'] for r in records], 'ID/order mismatch')
    return rows


def accept(row):
    return (row['app'] is not None and row['nli'] is not None and
            row['app']['probabilities']['YES']>=APP_T and row['nli']['grounding']>=NLI_T)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=('all',*ARMS),default='all')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    import torch
    from evaluate import grounding_verifier_score_experiment as v
    from evaluate.grounding_verifier_experiment import payload
    from evaluate import evaluate_stage2_quality as q
    from evaluate.common import token_f1
    from finetuning import run_final_qlora as matched
    from load_base_model import load_model
    from rag_pipeline import generate_rag_answer
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    import importlib.metadata
    records,data,base,basej,bm,original,frozen=cp.load_inputs()
    cfg=original['config']
    prior=cp.read(PREV/'manifest.json')
    for k,val in frozen.items():cp.require(prior.get(k)==val,'C1 historical settings changed: '+k)
    env={'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),**{x:importlib.metadata.version(x) for x in ('transformers','sentence-transformers','huggingface-hub')}}
    cp.require(env==prior['environment'],'Runtime differs from C1 experiment')
    selected=aligned(cp.read(PREV/'c1/selected.json'),records)
    old=aligned(cp.read(PREV/'c1/candidates.json'),records)
    for r,d,s,c in zip(records,data['retrieval'],data['selected'],selected):
        cp.require(c['documents']==cp.select('c1',r['question'],d['documents'],s['documents']),'C1 context mismatch')
    previous_grades=cp.read(PREV/'technical_cache.json')
    def grade_key(r,answer):return cp.key(r['id'],answer)
    def grade(r,answer,grades):
        if r['is_impossible']:return q.fixed('NOT_APPLICABLE','No reference answer')
        if answer==cp.ABSTAIN:return q.fixed('REFUSED','Exact refusal marker')
        return grades[grade_key(r,answer)]
    def evaluate(answers,grades):
        gs=[grade(r,x,grades) for r,x in zip(records,answers)]
        f1=100*sum(token_f1(x,r['answer']) for r,x in zip(records,answers) if not r['is_impossible'])/80
        return cp.metrics(records,answers,gs,f1),gs
    base_metrics,_=evaluate([x['prediction'] for x in base],previous_grades)
    c1_answers=[x['candidate_answer'] if accept(x) else cp.ABSTAIN for x in old]
    c1_metrics,_=evaluate(c1_answers,previous_grades)
    cp.require((base_metrics['correct'],base_metrics['false_refusal'],base_metrics['impossible_response'])==(41,5,34),'Base reproduction failed')
    cp.require((c1_metrics['correct'],c1_metrics['false_refusal'],c1_metrics['impossible_response'])==(46,5,29),'C1 threshold reproduction failed')
    adapters={'lora':matched.ADAPTERS['context'],'qlora':matched.MODEL_OUT/'context/qlora'}
    # Check both adapters before any inference; never silently use closed-book adapters.
    assets={}
    for name,path in adapters.items():
        cp.require(path.is_dir(),f'Missing context {name}: {path}')
        assets[name]=matched.adapter_check(path)
    marker=cp.read(matched.OUT/'context/training_complete.json')
    cp.require(marker['adapter_sha256']==assets['qlora'],'QLoRA completion hash mismatch')
    # Check LoRA against historical final-test lock, including weights/config.
    prev_lock=cp.read(cp.BASE.parent/'freeze.json')
    lock_assets=prev_lock['assets']
    for path in adapters['lora'].rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts:continue
        rel=str(path.relative_to(ROOT)).replace('\\','/')
        hashes=[h for n,h in lock_assets.items() if n.replace('\\','/').endswith('/IBMTechSupport/'+rel)]
        cp.require(len(hashes)==1 and hashes[0]==cp.sha(path),'Historical LoRA asset mismatch: '+rel)
    nlpath=Path(snapshot_download(v.MODEL,revision=v.REV,local_files_only=True))
    cp.require(v.REV==prior['nli_revision'],'NLI revision changed')
    spec={'test_sha256':cp.sha(cp.TEST),'c1_manifest':cp.sha(PREV/'manifest.json'),
          'c1_selected':cp.sha(PREV/'c1/selected.json'),'c1_candidates':cp.sha(PREV/'c1/candidates.json'),
          'technical_cache':cp.sha(PREV/'technical_cache.json'),'script':cp.sha(Path(__file__)),
          'adapter_loader':cp.sha(Path(matched.__file__)),'adapter_hashes':assets,
          'nli_revision':v.REV,'nli_threshold':NLI_T,'app_threshold':APP_T,'environment':env,
          'judge':'original 1.5B CORRECT_SYSTEM','test_previously_used':True,
          'generator_config':cfg,'verifier':'unadapted FP16 base for both adapters; NLI batch 8',
          'selection':'reuse exact C1 original Top3 contexts; no new retrieval'}
    print('Preflight OK: Base 41/80; C1 46/80, FR 5/80, IR 29/40.',flush=True)
    if a.check_only:return
    OUT.mkdir(parents=True,exist_ok=True); mp=OUT/'manifest.json'
    if mp.exists():cp.require(cp.read(mp)==spec,'Frozen inputs changed; preserve old output before rerunning')
    else:
        cp.require(not any(OUT.iterdir()),'Untracked output directory');cp.save(mp,spec)
    report={'dataset':'test_clean.json','test_previously_used':True,'independent_test':False,
            'nli_threshold':NLI_T,'app_threshold':APP_T,'base':base_metrics,'base_rag_c1':c1_metrics,'arms':{}}
    for name in ARMS:
        dest=OUT/name;dest.mkdir(exist_ok=True)
        if a.arm not in ('all',name):
            if (dest/'metrics.json').exists():report['arms'][name]=cp.read(dest/'metrics.json')
            continue
        gp=dest/'generated.json';generated=cp.read(gp) if gp.exists() else []
        cp.require([x['id'] for x in generated]==[r['id'] for r in records[:len(generated)]],'Generation resume mismatch')
        if len(generated)<len(records):
            # Separate GPU phases: adapter generation, FP16 verifier, NLI, technical Judge.
            model,tok,gen=matched.load_inference(cfg,adapters[name],name=='qlora')
            for i in range(len(generated),len(records)):
                r=records[i];docs=selected[i]['documents'];torch.cuda.reset_peak_memory_stats()
                ans,sec,tokens=generate_rag_answer(model,tok,gen,r['question'],docs,cfg['prompt']) if docs else (cp.ABSTAIN,0.,0)
                generated.append(dict(id=r['id'],candidate_answer=ans,generation_seconds=sec,input_tokens=tokens,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3))
                cp.save(gp,generated);print(name,'generate',i+1,len(records),flush=True)
            del model,tok,gen;cp.clean()
        ap=dest/'applicability.json'; apps=cp.read(ap) if ap.exists() else []
        cp.require([x['id'] for x in apps]==[r['id'] for r in records[:len(apps)]],'Applicability resume mismatch')
        if len(apps)<len(records):
            model,tok,gen=load_model(cfg)
            for i in range(len(apps),len(records)):
                r=records[i];docs=selected[i]['documents'];ans=generated[i]['candidate_answer'];start=time.perf_counter()
                score=v.label_scores(model,tok,v.APPLICABILITY,payload(r['question'],docs,ans)) if ans.strip() and ans.strip()!=cp.ABSTAIN and docs else None
                apps.append(dict(id=r['id'],app=score,seconds=time.perf_counter()-start));cp.save(ap,apps)
                print(name,'applicability',i+1,len(records),flush=True)
            del model,tok,gen;cp.clean()
        np=dest/'nli.json';nlis=cp.read(np) if np.exists() else []
        cp.require([x['id'] for x in nlis]==[r['id'] for r in records[:len(nlis)]],'NLI resume mismatch')
        if len(nlis)<len(records):
            tok=AutoTokenizer.from_pretrained(str(nlpath),local_files_only=True)
            model=AutoModelForSequenceClassification.from_pretrained(str(nlpath),local_files_only=True).to('cuda').eval()
            cp.require([model.config.id2label[i].lower() for i in range(3)]==['contradiction','entailment','neutral'],'NLI label order changed')
            for i in range(len(nlis),len(records)):
                r=records[i];start=time.perf_counter()
                score=v.nli_scores(model,tok,r['question'],selected[i]['documents'],generated[i]['candidate_answer'],8) if apps[i]['app'] is not None else None
                nlis.append(dict(id=r['id'],nli=score,seconds=time.perf_counter()-start));cp.save(np,nlis)
                print(name,'nli',i+1,len(records),flush=True)
            del model,tok;cp.clean()
        rows=[{**g,'app':aprow['app'],'nli':n['nli']} for g,aprow,n in zip(generated,apps,nlis)]
        answers=[x['candidate_answer'] if accept(x) else cp.ABSTAIN for x in rows]
        # Judge gold references only AFTER generation and verification.
        jp=dest/'technical_grades.json';grades=dict(previous_grades)
        if jp.exists():grades.update(cp.read(jp))
        pending={grade_key(r,x):(r,x) for r,x in zip(records,answers) if not r['is_impossible'] and x!=cp.ABSTAIN and grade_key(r,x) not in grades}
        if pending:
            evaluator=q.Evaluator(ROOT/cfg['model']['path'])
            for i,(k,(r,x)) in enumerate(pending.items(),1):
                grades[k]=q.fixed('INCORRECT','Empty answer') if not x.strip() else evaluator.evaluate(q.CORRECT_SYSTEM,{'question':r['question'],'candidate_answer':x,'reference_answer':r['answer'],'reference_documents':q.gold_excerpts(r)},q.CORRECT_LABELS)
                cp.save(jp,{k:g for k,g in grades.items() if k not in previous_grades});print(name,'Judge',i,len(pending),r['id'],grades[k]['verdict'],flush=True)
            del evaluator;cp.clean()
        result,gs=evaluate(answers,grades)
        result['generation_seconds']=sum(x['generation_seconds'] for x in generated)
        result['applicability_seconds']=sum(x['seconds'] for x in apps)
        result['nli_seconds']=sum(x['seconds'] for x in nlis)
        result['peak_generation_gpu_gib']=max(x['peak_gpu_gib'] for x in generated)
        cp.save(dest/'predictions.json',[{'id':r['id'],'prediction':ans,'accepted':accept(row),'correctness':g} for r,ans,row,g in zip(records,answers,rows,gs)])
        cp.save(dest/'metrics.json',result);report['arms'][name]=result;cp.save(OUT/'comparison.json',report)
    cp.save(OUT/'comparison.json',report)
    import json
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    print('Completed:',OUT,flush=True)


if __name__=='__main__':main()
