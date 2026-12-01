"""CPU-only semantic duplicate audit of the supplied 120-question draft.
Install this file under IBMTechSupport/scripts/evaluate/ and the two JSON files
under IBMTechSupport/data/processed/. No model answer generation or threshold tuning.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import unicodedata
import zipfile
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed'
OUT = ROOT / 'evaluate_results/fresh_test_v1'
FILES = [ROOT / 'data/raw/train.json'] + [DATA / (s + '.json') for s in (
    'qa_clean', 'qa_dedup', 'train', 'val', 'test', 'train_clean',
    'train_clean_ver2', 'val_clean', 'val_106', 'test_clean')]


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def filename(s):
    return s.replace('\\', '/').split('/')[-1].strip().casefold()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def decode(b):
    try:
        s = b.decode('utf-8-sig')
    except UnicodeDecodeError:
        s = b.decode('cp1252', errors='replace')
    return unicodedata.normalize('NFC', s).replace('\r\n', '\n').replace('\r', '\n').strip()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=DATA/'test_fresh_120.json')
    p.add_argument('--audit', type=Path, default=DATA/'fresh_test_audit.json')
    args = p.parse_args()
    records, audit = read(args.dataset), read(args.audit)
    require(sha(args.dataset) == audit['dataset_sha256'], 'Draft SHA-256 mismatch')
    require(len(records) == 120 and sum(not r['is_impossible'] for r in records) == 80, 'Expected 80/40 composition')
    require(len({r['id'] for r in records}) == 120 and len({norm(r['question']) for r in records}) == 120, 'Duplicate fresh ID/question')
    ar = {r['id']:r for r in audit['rows']}
    require(set(ar)=={r['id'] for r in records}, 'Audit IDs mismatch')
    require(all(ar[r['id']]['question']==r['question'] for r in records),'Question audit mismatch')
    historical, refs, ids = {}, set(), set()
    for file in FILES:
        for r in read(file):
            if r['question'].strip():
                historical.setdefault(norm(r['question']), (r['id'], r['question']))
            ids.add(r['id'])
            refs.update(filename(c['filename']) for c in r['contexts'] if c.get('filename'))
    require(not ids.intersection(r['id'] for r in records), 'Historical ID overlap')
    require(not historical.keys() & {norm(r['question']) for r in records}, 'Historical exact question overlap')
    fresh = {filename(ar[r['id']]['source_filename']) for r in records}
    require(len(fresh)==120 and not fresh & refs,'Historical document-name overlap')
    corpus = ROOT/'data/raw/corpus.zip'
    require(sha(corpus)==audit['corpus_sha256'],'Corpus SHA-256 mismatch')
    hashes, bodies, oldhashes = {}, {}, set()
    with zipfile.ZipFile(corpus) as z:
        for i in z.infolist():
            if i.is_dir() or not i.filename.lower().endswith('.txt'):
                continue
            n=filename(i.filename)
            if n not in fresh and n not in refs:
                continue
            text=decode(z.read(i)); h=hashlib.sha256(norm(text).encode()).hexdigest()
            if n in refs:
                oldhashes.add(h)
            if n in fresh:
                require(n not in hashes,'Duplicate corpus filename: '+n)
                hashes[n]=h; bodies[n]=text
    require(set(hashes)==fresh and len(set(hashes.values()))==120 and not set(hashes.values()) & oldhashes,'Source content overlap/missing source')
    for r in records:
        a=ar[r['id']]; n=filename(a['source_filename']); body=bodies[n]
        require(hashes[n]==a['source_sha256_normalized'],'Source mismatch: '+r['id'])
        if r['is_impossible']:
            require(r['answer']=='' and r['contexts']==[] and a['missing_evidence'],'Negative schema mismatch')
        else:
            require(len(r['contexts'])==1 and filename(r['contexts'][0]['filename'])==n and r['contexts'][0]['text']==body and r['answer'] in body,'Reference mismatch: '+r['id'])
    # Same local embedding model as the existing project. The heuristic cutoff
    # only flags review candidates; it does not prove semantic independence.
    path=ROOT/'models/all-MiniLM-L6-v2'
    require(path.is_dir(),'Missing local all-MiniLM-L6-v2 model')
    model=SentenceTransformer(str(path), device='cpu', local_files_only=True)
    old=list(historical.values())
    he=model.encode([x[1] for x in old],batch_size=32,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
    qe=model.encode([r['question'] for r in records],batch_size=32,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
    hs=qe @ he.T; fs=qe @ qe.T; np.fill_diagonal(fs,-1)
    results=[]
    for i,r in enumerate(records):
        hist=[{'id':old[j][0],'question':old[j][1],'cosine':float(hs[i,j])} for j in np.argsort(-hs[i])[:3]]
        same=[{'id':records[j]['id'],'question':records[j]['question'],'cosine':float(fs[i,j])} for j in np.argsort(-fs[i])[:3]]
        results.append({'id':r['id'],'question':r['question'],'is_impossible':r['is_impossible'],
                        'source_filename':ar[r['id']]['source_filename'],'nearest_history':hist,'nearest_fresh':same,
                        'flag_for_semantic_review':max(hist[0]['cosine'],same[0]['cosine'])>=0.85})
    OUT.mkdir(parents=True,exist_ok=True)
    report={'dataset_sha256':sha(args.dataset),'historical_unique_questions':len(old),'historical_reference_filenames':len(refs),
            'model':str(path),'device':'cpu','review_cutoff':0.85,'flagged':sum(r['flag_for_semantic_review'] for r in results),
            'source_checks':'PASS','human_review':'PENDING','model_answer_generation':False,'rows':results}
    (OUT/'semantic_duplicate_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
