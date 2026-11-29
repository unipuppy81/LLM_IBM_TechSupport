"""Summarize a completed rag_ab run without model inference."""
import argparse
from collections import Counter
import csv
import json
import random
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    a=p.parse_args(); root=a.run
    cases=json.loads((root/'cases.json').read_text('utf8'))
    assert len(cases)==106
    variants=['base','strict','focused','a','b']
    report={'development_only':True,'independent_evaluation':'not performed; no verified unused set',
            'counts':{},'transitions':{},'timing':{}}
    report['selection_runtime']=json.loads((root/'selection_runtime.json').read_text('utf8'))
    report['memory_scope']='Generator and guardrails peak allocated GPU memory; selection memory not measured.'
    correct=lambda c,v:c[v]['judge']['verdict']=='CORRECT'
    refused=lambda c,v:c[v]['answer']=='INSUFFICIENT_INFORMATION'
    review=[]; key=[]; rng=random.Random(20261129)
    for v in variants:
        report['counts'][v]={'correct':sum(correct(c,v) for c in cases if not c['impossible']),
          'false_refusals':sum(refused(c,v) for c in cases if not c['impossible']),
          'impossible_responses':sum(not refused(c,v) for c in cases if c['impossible']),
          'answerable':77,'impossible':29}
        report['counts'][v]['judge_format_failures']=sum(c[v]['judge'].get('format_valid') is False for c in cases)
        report['counts'][v]['verdicts']=dict(Counter(c[v]['judge']['verdict'] for c in cases))
        rows=[json.loads(s) for s in (root/f'{v}.jsonl').read_text('utf8').splitlines()]
        report['timing'][v]={'total_inference_seconds':sum(r['seconds'] for r in rows),
            'peak_gpu_gib':max((r['peak_gpu_gib'] for r in rows if r['peak_gpu_gib'] is not None),default=None),
            'timing_note':'Reused runs sum stored stage times; fresh runs measure wall time. Model loading excluded.',
            'statuses':dict(Counter(r['status'] for r in rows))}
    for v in ['focused','a','b']:
        transitions={name:[] for name in ['base_noncorrect_to_correct','base_correct_lost',
                   'strict_refused_to_correct','strict_refused_to_incorrect',
                   'strict_refused_to_other_noncorrect','new_impossible_response_vs_base',
                   'new_impossible_response_vs_strict']}
        for c in cases:
            flags={
              'base_noncorrect_to_correct':not c['impossible'] and not correct(c,'base') and correct(c,v),
              'base_correct_lost':correct(c,'base') and not correct(c,v),
              'strict_refused_to_correct':not c['impossible'] and refused(c,'strict') and correct(c,v),
              'strict_refused_to_incorrect':not c['impossible'] and refused(c,'strict') and c[v]['judge']['verdict']=='INCORRECT',
              'strict_refused_to_other_noncorrect':not c['impossible'] and refused(c,'strict') and c[v]['judge']['verdict'] in ['PARTIAL','UNCERTAIN'],
              'new_impossible_response_vs_base':c['impossible'] and refused(c,'base') and not refused(c,v),
              'new_impossible_response_vs_strict':c['impossible'] and refused(c,'strict') and not refused(c,v)}
            for name,hit in flags.items():
                if hit:transitions[name].append(c['id'])
        report['transitions'][v]=transitions
        paired=[int(correct(c,v))-int(correct(c,'base')) for c in cases if not c['impossible']]
        samples=sorted(sum(rng.choices(paired,k=len(paired))) for _ in range(10000))
        report['transitions'][v]['paired_bootstrap_correct_count_difference_95pct']=[samples[250],samples[9749]]
        report['transitions'][v]['development_success']=(report['counts'][v]['correct']>report['counts']['base']['correct'] and
             report['counts'][v]['impossible_responses']<=report['counts']['base']['impossible_responses'])
    for c in cases:
        order=variants.copy();rng.shuffle(order)
        for j,v in enumerate(order):
            token=f"{c['id']}_{j}"
            review.append({'review_id':token,'question':c['question'],'reference':c['reference'],
                           'answer':c[v]['answer'],'human_verdict':'','reason':''})
            key.append({'review_id':token,'variant':v})
    with (root/'blind_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
    (root/'blind_review_key.json').write_text(json.dumps(key,indent=2),encoding='utf8')
    (root/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report['counts'],ensure_ascii=False,indent=2))

if __name__=='__main__':main()
