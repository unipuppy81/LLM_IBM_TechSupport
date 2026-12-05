"""단일 청크 정답 쌍에 무작위 Negative 후보를 연결한다."""

import argparse
import hashlib
import random
from collections import Counter, defaultdict

from build_dataset import DATA_DIR, CHUNKS_PATH, filename_key, normalize_text, write_jsonl, read_jsonl


def text_key(text):
    """정규화된 문자열의 SHA-256 해시를 반환한다."""
    return hashlib.sha256(normalize_text(text).casefold().encode('utf-8')).digest()


def load_corpus(path):
    """전체 청크를 읽고 ID, 문서 및 원문 해시로 조회할 수 있게 구성한다."""
    chunks = []
    by_id = {}
    by_file = defaultdict(set)
    by_doc = defaultdict(set)
    with path.open(encoding='utf-8') as file:
        import json
        for row_id, line in enumerate(file):
            chunk = json.loads(line)
            cid = chunk['chunk_id']
            if cid in by_id or not isinstance(chunk['text'], str) or not chunk['text'].strip():
                raise ValueError(f'Invalid corpus chunk: {cid}')
            chunk.update(row_id=row_id, text_key=text_key(chunk['text']))
            chunks.append(chunk)
            by_id[cid] = chunk
            by_file[filename_key(chunk['filename'])].add(chunk['text_key'])
            by_doc[chunk['document_id']].add(chunk['text_key'])
    if not chunks:
        raise ValueError('Empty corpus')
    return chunks, by_id, by_file, by_doc


def sample_triplets(pairs, evidence, corpus, *, seed=42, negatives_per_positive=3, limit=None):
    """참조 문서와 중복 원문을 제외하고 질문별로 중복 없는 Negative를 추출한다."""
    chunks, by_id, by_file, by_doc = corpus
    queries = {row['query_id']: row for row in evidence}
    if len(queries) != len(evidence):
        raise ValueError('Duplicate evidence query ID')
    expected = {(q['query_id'], cid) for q in evidence for cid in q['positive_chunk_ids']}
    actual = {(p['query_id'], p['chunk_id']) for p in pairs}
    if actual != expected or len(actual) != len(pairs):
        raise ValueError('Positive pair and evidence mismatch')
    if negatives_per_positive < 1 or (limit is not None and limit < 1):
        raise ValueError('Invalid sampling size')
    rng = random.Random(seed)
    selected = pairs if limit is None else pairs[:limit]
    used_ids = defaultdict(set)
    used_texts = defaultdict(set)
    exclusions = {}
    rejections = Counter()
    triplets = []
    for pair in selected:
        qid = pair['query_id']
        q = queries[qid]
        positive = by_id[pair['chunk_id']]
        if q['status'] != 'single' or q['is_impossible'] or (
            pair['anchor'] != q['question'] or pair['answer'] != q['answer'] or
            pair['positive'] != positive['text'] or any(
                pair[key] != positive[key] for key in ('row_id', 'document_id', 'filename', 'start_char', 'end_char')
            )
        ):
            raise ValueError(f'Invalid positive pair: {qid}/{positive["chunk_id"]}')
        if qid not in exclusions:
            files = {filename_key(f) for f in q['reference_filenames']}
            docs = set(q['reference_document_ids'])
            ids = set(q['positive_chunk_ids']) | set(q['multi_chunk_ids']) | set(q['partial_chunk_ids'])
            hashes = set()
            for cid in ids:
                c = by_id[cid]
                files.add(filename_key(c['filename']))
                docs.add(c['document_id'])
                hashes.add(c['text_key'])
            for name in files:
                hashes.update(by_file.get(name, set()))
            for doc in docs:
                hashes.update(by_doc.get(doc, set()))
            exclusions[qid] = files, docs, ids, hashes
        files, docs, ids, hashes = exclusions[qid]
        answer = normalize_text(q['answer']).casefold()
        if not answer:
            raise ValueError(f'Empty positive answer: {qid}')
        count = 0
        # 후보 추출 횟수를 제한하여 조건을 충족하는 청크가 부족할 때 무한 반복을 방지한다.
        for _ in range(max(1000, 100 * negatives_per_positive)):
            c = rng.choice(chunks)
            cid = c['chunk_id']
            h = c['text_key']
            if filename_key(c['filename']) in files or c['document_id'] in docs or cid in ids:
                rejections['reference'] += 1
                continue
            if h in hashes:
                rejections['duplicate_reference_text'] += 1
                continue
            if cid in used_ids[qid] or h in used_texts[qid]:
                rejections['duplicate_negative'] += 1
                continue
            if answer in normalize_text(c['text']).casefold():
                rejections['answer_string'] += 1
                continue
            used_ids[qid].add(cid)
            used_texts[qid].add(h)
            triplets.append({
                'query_id': qid, 'anchor': pair['anchor'], 'answer': pair['answer'],
                'positive': pair['positive'], 'negative': c['text'],
                'positive_chunk_id': positive['chunk_id'], 'positive_document_id': positive['document_id'],
                'positive_filename': positive['filename'], 'positive_row_id': positive['row_id'],
                'negative_chunk_id': cid, 'negative_document_id': c['document_id'],
                'negative_filename': c['filename'], 'negative_row_id': c['row_id'],
                'positive_match_type': pair['match_type'], 'negative_type': 'random',
                'negative_review_status': 'unreviewed', 'sampling_seed': seed,
            })
            count += 1
            if count == negatives_per_positive:
                break
        if count != negatives_per_positive:
            raise ValueError(f'Insufficient negative candidates: {qid}/{positive["chunk_id"]}')
    return triplets, rejections


def main():
    """분할별 Triplet과 무작위 검토 표본을 JSONL로 저장한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=('train', 'val', 'all'), default='all')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--negatives-per-positive', type=int, default=3)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--audit-size', type=int, default=20)
    args = parser.parse_args()
    if args.negatives_per_positive < 1 or args.audit_size < 0 or (args.limit is not None and args.limit < 1):
        parser.error('Invalid sampling size')
    corpus = load_corpus(CHUNKS_PATH)
    print('Corpus Chunks:', len(corpus[0]))
    output_dir = DATA_DIR / 'smoke' if args.limit is not None else DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = ('train', 'val') if args.split == 'all' else (args.split,)
    for split in splits:
        pairs = read_jsonl(DATA_DIR / f'{split}_positive_pairs.jsonl')
        evidence = read_jsonl(DATA_DIR / f'{split}_evidence.jsonl')
        triplets, rejections = sample_triplets(pairs, evidence, corpus, seed=args.seed,
                                             negatives_per_positive=args.negatives_per_positive,
                                             limit=args.limit)
        audit = random.Random(args.seed).sample(triplets, min(args.audit_size, len(triplets)))
        path = output_dir / f'{split}_random_triplets.jsonl'
        audit_path = output_dir / f'{split}_random_negative_audit.jsonl'
        write_jsonl(path, triplets)
        write_jsonl(audit_path, audit)
        print(f'\n[{split} Random Negative Sampling]')
        print('Seed:', args.seed)
        print('Positive Pairs:', len(triplets) // args.negatives_per_positive)
        print('Unique Questions:', len({t['query_id'] for t in triplets}))
        print('Negatives per Positive:', args.negatives_per_positive)
        print('Triplets:', len(triplets))
        print('Rejected Candidates:', sum(rejections.values()), dict(rejections))
        print('Audit Samples:', len(audit))
        print('Saved:', path)
        print('Audit:', audit_path)


if __name__ == '__main__':
    main()
