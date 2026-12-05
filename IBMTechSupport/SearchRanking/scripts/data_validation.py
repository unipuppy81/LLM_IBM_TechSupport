"""학습·검증 데이터의 질문 중복 및 근거 문서 중복을 검사한다."""

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from build_dataset import DATA_DIR, CHUNKS_PATH, RANKING_DIR, SPLITS, filename_key, normalize_text, write_jsonl, read_jsonl
from negative_sampling import load_corpus, sample_triplets

RESULT_PATH = RANKING_DIR / 'results' / 'data_leakage_audit.json'


def normalize_question(text):
    """유니코드, 대소문자, 연속 공백을 정규화한다."""
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def index_values(rows, getter):
    """비교 값별 질문 ID 목록을 생성한다."""
    index = defaultdict(set)
    for row in rows:
        for value in getter(row):
            if value:
                index[value].add(row['query_id'])
    return index


def overlaps(left, right):
    """두 분할에 공통으로 존재하는 값과 관련 질문을 반환한다."""
    return [{'value': value, 'train_query_ids': sorted(left[value]),
             'val_query_ids': sorted(right[value])}
            for value in sorted(left.keys() & right.keys())]


def within_duplicates(index):
    """동일 분할에서 여러 질문에 연결된 값을 반환한다."""
    return [{'value': key, 'query_ids': sorted(ids)}
            for key, ids in sorted(index.items()) if len(ids) > 1]


def features(text):
    """문자 3-gram 빈도 벡터와 단어 집합을 생성한다."""
    normalized = normalize_question(text)
    grams = Counter(normalized[i:i + 3] for i in range(max(0, len(normalized) - 2)))
    norm = math.sqrt(sum(v * v for v in grams.values()))
    words = set(re.findall(r'\w+', normalized))
    return normalized, grams, norm, words


def similar_questions(train, val, cosine_threshold, jaccard_threshold):
    """정규화 중복을 제외하고 문자 코사인 또는 단어 Jaccard 기준을 만족하는 질문 쌍을 찾는다."""
    left = [(row, features(row['question'])) for row in train]
    right = [(row, features(row['question'])) for row in val]
    matches = []
    for a, (an, ag, al, aw) in left:
        for b, (bn, bg, bl, bw) in right:
            if an == bn:
                continue
            small, large = (ag, bg) if len(ag) <= len(bg) else (bg, ag)
            cosine = sum(v * large.get(k, 0) for k, v in small.items()) / (al * bl) if al and bl else 0.0
            jaccard = len(aw & bw) / len(aw | bw) if aw or bw else 0.0
            if cosine >= cosine_threshold or jaccard >= jaccard_threshold:
                matches.append({'train_query_id': a['query_id'], 'val_query_id': b['query_id'],
                                'char_trigram_cosine': round(cosine, 6),
                                'word_jaccard': round(jaccard, 6),
                                'train_question': a['question'], 'val_question': b['question'],
                                'train_status': a['status'], 'val_status': b['status']})
    return sorted(matches, key=lambda r: (-max(r['char_trigram_cosine'], r['word_jaccard']),
                                          r['train_query_id'], r['val_query_id']))


def load_split(name):
    """원본 QA와 통합 근거 데이터의 ID 및 내용 일치를 검사한다."""
    raw = json.loads(SPLITS[name].read_text(encoding='utf-8'))
    evidence = read_jsonl(DATA_DIR / f'{name}_evidence.jsonl')
    raw_ids = Counter(row['id'] for row in raw)
    evidence_ids = Counter(row['query_id'] for row in evidence)
    duplicate_ids = {qid: count for qid, count in raw_ids.items() if count > 1}
    duplicate_evidence_ids = {qid: count for qid, count in evidence_ids.items() if count > 1}
    if raw_ids.keys() != evidence_ids.keys():
        raise ValueError(f'QA/evidence ID mismatch: {name}')
    if duplicate_ids or duplicate_evidence_ids:
        raise ValueError(f'Duplicate IDs in {name}: raw={duplicate_ids}, evidence={duplicate_evidence_ids}')
    by_id = {row['id']: row for row in raw}
    for row in evidence:
        original = by_id[row['query_id']]
        if any(row[key] != original[key] for key in ('question', 'answer', 'is_impossible')):
            raise ValueError(f'QA/evidence mismatch: {name}/{row["query_id"]}')
        refs = {filename_key(c['filename']) for c in original['contexts']
                if isinstance(c.get('filename'), str) and c['filename'].strip()}
        if refs != set(row['reference_filenames']):
            raise ValueError(f'Reference filename mismatch: {name}/{row["query_id"]}')
    return evidence


def evidence_ids(row):
    """승인된 단일 및 복수 청크 근거의 ID를 반환한다."""
    return {cid for group in row['evidence_groups'] for cid in group['chunk_ids']}


def audit(train, val, train_triplets, cosine_threshold=.85, jaccard_threshold=.8):
    """질문, 참조 문서, 승인 근거 및 학습 Negative의 교차 중복을 검사한다."""
    getters = {
        'query_id': lambda r: [r['query_id']],
        'exact_question': lambda r: [r['question']],
        'normalized_question': lambda r: [normalize_question(r['question'])],
        'reference_filename': lambda r: r['reference_filenames'],
        'reference_document_id': lambda r: r['reference_document_ids'],
        'approved_evidence_chunk': evidence_ids,
        'single_positive_chunk': lambda r: r['positive_chunk_ids'],
    }
    indices = {key: (index_values(train, getter), index_values(val, getter))
               for key, getter in getters.items()}
    cross = {key: overlaps(*pair) for key, pair in indices.items()}
    within = {split: {key: within_duplicates(pair[i]) for key, pair in indices.items()
                      if key in ('exact_question', 'normalized_question')}
              for i, split in enumerate(('train', 'val'))}
    near = similar_questions(train, val, cosine_threshold, jaccard_threshold)
    train_by_id = {row['query_id']: row for row in train}
    negative_index = defaultdict(set)
    for row in train_triplets:
        qid = row['query_id']
        if qid not in train_by_id or row['anchor'] != train_by_id[qid]['question']:
            raise ValueError(f'Unknown training triplet query: {qid}')
        if row['positive_chunk_id'] not in train_by_id[qid]['positive_chunk_ids']:
            raise ValueError(f'Unknown training triplet positive: {qid}')
        negative_index[row['negative_chunk_id']].add(qid)
    negative_overlap = overlaps(negative_index, indices['approved_evidence_chunk'][1])
    return {
        'settings': {'char_trigram_cosine_threshold': cosine_threshold,
                     'word_jaccard_threshold': jaccard_threshold,
                     'near_match_rule': 'cosine OR jaccard; normalized duplicates excluded'},
        'dataset_counts': {'train': len(train), 'val': len(val), 'train_random_triplets': len(train_triplets)},
        'cross_split': cross, 'within_split': within, 'near_questions': near,
        'train_negative_val_evidence_overlap': negative_overlap,
        'summary': {**{key: len(rows) for key, rows in cross.items()},
                    'near_question_pairs': len(near),
                    'train_negative_val_evidence_chunks': len(negative_overlap),
                    'within_train_exact_question': len(within['train']['exact_question']),
                    'within_val_exact_question': len(within['val']['exact_question']),
                    'within_train_normalized_question': len(within['train']['normalized_question']),
                    'within_val_normalized_question': len(within['val']['normalized_question'])},
    }


def run_audit(argv=None):
    """검사 결과를 JSON으로 저장하고 항목별 중복 건수를 출력한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--cosine-threshold', type=float, default=.85)
    parser.add_argument('--jaccard-threshold', type=float, default=.8)
    parser.add_argument('--output', type=Path, default=RESULT_PATH)
    args = parser.parse_args(argv)
    if not (0 < args.cosine_threshold <= 1 and 0 < args.jaccard_threshold <= 1):
        parser.error('Thresholds must be in (0, 1]')
    train, val = load_split('train'), load_split('val')
    triplets = read_jsonl(DATA_DIR / 'train_random_triplets.jsonl')
    report = audit(train, val, triplets, args.cosine_threshold, args.jaccard_threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('\n[Data Leakage Audit]')
    print('Train Questions:', len(train))
    print('Validation Questions:', len(val))
    for key, value in report['summary'].items():
        print(f'{key}: {value}')
    print('Saved:', args.output)


OUTPUT_DIR = DATA_DIR / 'clean'
REPORT_PATH = RANKING_DIR / 'results' / 'data_leakage_clean_audit.json'
SEED = 42
NEGATIVES_PER_POSITIVE = 3


def reference_sets(rows):
    """참조 파일명과 문서 ID의 집합을 생성한다."""
    return ({filename_key(f) for r in rows for f in r['reference_filenames']},
            {d for r in rows for d in r['reference_document_ids']})


def label_signature(row):
    """정답, 답변 가능 여부 및 참조 문서의 비교 값을 반환한다."""
    return (normalize_text(row['answer']), row['is_impossible'],
            tuple(sorted(row['reference_filenames'])),
            tuple(sorted(row['reference_document_ids'])))


def representative_key(row):
    """근거가 명확한 레코드를 우선하고 동률이면 질문 ID로 정렬한다."""
    priority = {'single': 0, 'multi': 1, 'partial': 2, 'unanswerable': 3}
    return (priority[row['status']], -len(row['positive_chunk_ids']),
            -len(row['evidence_groups']), row['query_id'])


def clean_train(train, val):
    """검증 질문 및 참조 문서와 겹치는 학습 질문과 내부 중복을 제외한다."""
    val_files, val_docs = reference_sets(val)
    val_ids = {r['query_id'] for r in val}
    val_questions = {normalize_question(r['question']) for r in val}
    removed = {}
    shared = []
    groups = defaultdict(list)
    conflicts = []
    duplicates = []
    for row in train:
        qid = row['query_id']
        if (qid in val_ids or normalize_question(row['question']) in val_questions):
            removed[qid] = 'cross_split_question'
        elif (val_files.intersection(row['reference_filenames']) or
              val_docs.intersection(row['reference_document_ids'])):
            removed[qid] = 'shared_validation_reference'
            shared.append(qid)
        else:
            groups[normalize_question(row['question'])].append(row)
    for rows in groups.values():
        if len(rows) < 2:
            continue
        if len({label_signature(r) for r in rows}) != 1:
            conflicts.append({'query_ids': [r['query_id'] for r in rows], 'records': rows})
            for row in rows:
                removed[row['query_id']] = 'duplicate_label_conflict'
            continue
        ordered = sorted(rows, key=representative_key)
        kept = ordered[0]['query_id']
        dropped = [r['query_id'] for r in ordered[1:]]
        duplicates.append({'kept_query_id': kept, 'removed_query_ids': dropped})
        for qid in dropped:
            removed[qid] = 'duplicate_question'
    return ([r for r in train if r['query_id'] not in removed], removed,
            shared, duplicates, conflicts)


def validate_triplets(rows, pairs, evidence, by_id):
    """Triplet 수, 질문, 청크 원문 및 질문별 Negative 중복을 검사한다."""
    expected = {(p['query_id'], p['chunk_id']): p for p in pairs}
    if len(expected) != len(pairs):
        raise ValueError('Duplicate positive pair')
    qs = {r['query_id']: r for r in evidence}
    if set(expected) != {(q['query_id'], c) for q in evidence for c in q['positive_chunk_ids']}:
        raise ValueError('Positive pairs and evidence mismatch')
    counts = Counter()
    used = defaultdict(set)
    for row in rows:
        qid = row['query_id']
        key = (qid, row['positive_chunk_id'])
        p = expected[key]
        q = qs[qid]
        c = by_id[row['negative_chunk_id']]
        pos = by_id[row['positive_chunk_id']]
        if (row['anchor'] != q['question'] or row['answer'] != q['answer'] or
                row['positive'] != p['positive'] or row['positive'] != pos['text'] or
                row['negative'] != c['text'] or row['negative_document_id'] != c['document_id'] or
                filename_key(row['negative_filename']) != filename_key(c['filename']) or
                row['negative_row_id'] != c['row_id']):
            raise ValueError(f'Triplet mismatch: {key}')
        if (c['document_id'] in q['reference_document_ids'] or
                filename_key(c['filename']) in q['reference_filenames'] or
                c['text_key'] == pos['text_key'] or c['text_key'] in used[qid]):
            raise ValueError(f'Invalid or duplicate negative: {key}')
        used[qid].add(c['text_key'])
        counts[key] += 1
    if counts != Counter({key: NEGATIVES_PER_POSITIVE for key in expected}):
        raise ValueError('Triplet counts mismatch')


def clean_triplets(original, pairs, train, val, corpus):
    """검증 참조 문서가 포함된 질문의 Negative를 다시 추출한다."""
    chunks, by_id, by_file, by_doc = corpus
    val_files, val_docs = reference_sets(val)
    forbidden_hashes = set()
    for name in val_files:
        forbidden_hashes.update(by_file.get(name, ()))
    for doc in val_docs:
        forbidden_hashes.update(by_doc.get(doc, ()))

    def allowed(chunk):
        """검증 참조 문서와 동일한 원문을 제외한다."""
        return (filename_key(chunk['filename']) not in val_files and
                chunk['document_id'] not in val_docs and
                chunk['text_key'] not in forbidden_hashes)

    keep_ids = {r['query_id'] for r in train}
    rows = [r for r in original if r['query_id'] in keep_ids]
    validate_triplets(rows, pairs, train, by_id)
    affected = {r['query_id'] for r in rows if not allowed(by_id[r['negative_chunk_id']])}
    new_rows = []
    rejects = Counter()
    if affected:
        selected_pairs = [p for p in pairs if p['query_id'] in affected]
        selected_evidence = [r for r in train if r['query_id'] in affected]
        pool = [c for c in chunks if allowed(c)]
        new_rows, rejects = sample_triplets(selected_pairs, selected_evidence,
            (pool, by_id, by_file, by_doc), seed=SEED,
            negatives_per_positive=NEGATIVES_PER_POSITIVE)
    retained = [r for r in rows if r['query_id'] not in affected]
    combined = retained + new_rows
    validate_triplets(combined, pairs, train, by_id)
    if any(not allowed(by_id[r['negative_chunk_id']]) for r in combined):
        raise ValueError('Validation reference in training negatives')
    return combined, new_rows, affected, rejects


def run_clean(argv=None):
    """정리된 데이터와 재검사 결과를 별도 경로에 저장한다."""
    parser = argparse.ArgumentParser(description="Clean duplicate and overlapping data")
    parser.parse_args(argv)
    train, val = load_split('train'), load_split('val')
    train_pairs = read_jsonl(DATA_DIR / 'train_positive_pairs.jsonl')
    val_pairs = read_jsonl(DATA_DIR / 'val_positive_pairs.jsonl')
    train_triplets = read_jsonl(DATA_DIR / 'train_random_triplets.jsonl')
    val_triplets = read_jsonl(DATA_DIR / 'val_random_triplets.jsonl')
    clean, removed, shared, duplicates, conflicts = clean_train(train, val)
    ids = {r['query_id'] for r in clean}
    pairs = [p for p in train_pairs if p['query_id'] in ids]
    corpus = load_corpus(CHUNKS_PATH)
    validate_triplets(train_triplets, train_pairs, train, corpus[1])
    validate_triplets(val_triplets, val_pairs, val, corpus[1])
    triplets, replaced, affected, rejects = clean_triplets(train_triplets, pairs, clean, val, corpus)
    report = audit(clean, val, triplets)
    required_zero = ('query_id', 'exact_question', 'normalized_question', 'reference_filename',
                     'reference_document_id', 'approved_evidence_chunk', 'single_positive_chunk',
                     'train_negative_val_evidence_chunks', 'within_train_normalized_question')
    if any(report['summary'][key] for key in required_zero):
        raise ValueError('Clean dataset failed leakage audit')
    report['cleaning'] = {'original_train_questions': len(train), 'removed_queries': removed,
                          'shared_reference_query_ids': sorted(shared), 'duplicate_groups': duplicates,
                          'conflicting_duplicate_groups': conflicts,
                          'resampled_query_ids': sorted(affected), 'resampled_triplets': len(replaced),
                          'sampling_rejections': dict(rejects), 'train_positive_pairs': len(pairs),
                          'validation_unchanged': True}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (('train_evidence', clean), ('val_evidence', val),
                       ('train_positive_pairs', pairs), ('val_positive_pairs', val_pairs),
                       ('train_random_triplets', triplets), ('val_random_triplets', val_triplets),
                       ('train_resampled_negative_review', replaced)):
        write_jsonl(OUTPUT_DIR / f'{name}.jsonl', rows)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = REPORT_PATH.with_suffix('.json.part')
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(REPORT_PATH)
    print('\n[Clean Dataset]')
    print('Original Train Questions:', len(train))
    print('Clean Train Questions:', len(clean))
    print('Removed Questions:', len(removed), dict(Counter(removed.values())))
    print('Duplicate Groups:', len(duplicates))
    print('Conflicting Duplicate Groups:', len(conflicts))
    print('Train Status:', dict(Counter(r['status'] for r in clean)))
    print('Train Positive Pairs:', len(pairs))
    print('Train Triplets:', len(triplets))
    print('Resampled Questions:', len(affected))
    print('Resampled Triplets:', len(replaced))
    print('Validation Questions:', len(val))
    print('\n[Clean Leakage Audit]')
    for key, value in report['summary'].items():
        print(f'{key}: {value}')
    print('Saved:', OUTPUT_DIR)
    print('Audit:', REPORT_PATH)


def main():
    """명령에 맞는 처리 함수를 호출한다."""
    commands = {'audit': run_audit, 'clean': run_clean}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=tuple(commands))
    args = sys.argv[1:]
    if not args or args[0].startswith("-") and args[0] not in ("-h", "--help"):
        args = ['audit', *args]
    selected = parser.parse_args(args[:1])
    commands[selected.command](args[1:])


if __name__ == "__main__":
    main()
