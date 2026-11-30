"""Offline paired transitions. Automatic judge verdicts are not human labels."""
import argparse
import json
from pathlib import Path
from collections import Counter

ABSTAIN = 'INSUFFICIENT_INFORMATION'

def compare(old, new):
    if old['dataset_sha256'] != new['dataset_sha256']:
        raise ValueError('Dataset hashes differ')
    if old['technical_judge'] != new['technical_judge']:
        raise ValueError('Judge labels differ')
    if old.get('evaluator_sha256') and new.get('evaluator_sha256') and old['evaluator_sha256'] != new['evaluator_sha256']:
        raise ValueError('Evaluator file hashes differ')
    a = {r['id']:r for r in old['rows']['agent']}
    b = {r['id']:r for r in new['rows']['agent']}
    if set(a) != set(b):
        raise ValueError('Question IDs differ')
    counts = Counter(); changes = []
    for key, x in a.items():
        y = b[key]
        if x['question'] != y['question'] or x['is_impossible'] != y['is_impossible'] or x['reference'] != y['reference']:
            raise ValueError(f'Question data differ: {key}')
        g0,g1=x['grade']['verdict'],y['grade']['verdict']
        counts[f'{g0}->{g1}'] += 1
        if not x['is_impossible']:
            if g0 == 'CORRECT' and g1 != 'CORRECT': counts['old_correct_lost'] += 1
            if x['answer'] == ABSTAIN and g1 == 'CORRECT': counts['old_refusal_to_correct'] += 1
        elif x['answer'] == ABSTAIN and y['answer'] != ABSTAIN:
            counts['new_impossible_response'] += 1
        attempts=y['trace']['attempts']
        counts['retrieval_retries'] += int(len(attempts)>1)
        counts['repair_attempts'] += sum(bool(t.get('repair')) for t in attempts)
        counts['repair_accepted'] += sum((t.get('repair') or {}).get('decision')=='accepted' for t in attempts)
        if x['answer'] != y['answer'] or g0 != g1 or any(t.get('repair') for t in attempts):
            changes.append({'id':key,'question':x['question'],'reference':x['reference'], 'old_grade':g0,'new_grade':g1,
                            'old_answer':x['answer'],'new_answer':y['answer'], 'new_trace':y['trace'],
                            'human_review_core_omission':None,'human_review_technical_accuracy':None})
    return {'dataset_sha256':old['dataset_sha256'],'evaluator_hash_verified':bool(old.get('evaluator_sha256') and new.get('evaluator_sha256')),
            'counts':dict(counts),'old_summary':old['arms']['agent'],'new_summary':new['arms']['agent'],'changes':changes}

def main():
    p=argparse.ArgumentParser(); p.add_argument('old',type=Path); p.add_argument('new',type=Path); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    data=compare(json.loads(a.old.read_text(encoding='utf-8')),json.loads(a.new.read_text(encoding='utf-8')))
    with a.output.open('x',encoding='utf-8') as f: json.dump(data,f,ensure_ascii=False,indent=2)
    print(json.dumps(data['counts'],indent=2))
if __name__=='__main__': main()
