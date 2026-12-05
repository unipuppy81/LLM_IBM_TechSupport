"""QA 데이터의 참조 문서에서 정답 문자열을 포함하는 청크를 추출한다."""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RANKING_DIR = ROOT / "SearchRanking"
DATA_DIR = RANKING_DIR / "datasets"
CHUNKS_PATH = DATA_DIR / "corpus_chunks.jsonl"
SPLITS = {
    "train": ROOT / "data/processed/train_clean.json",
    "val": ROOT / "data/processed/val_106.json",
}


def normalize_text(text):
    """유니코드와 공백을 정규화하고 대소문자 및 특수문자를 보존한다."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def filename_key(filename):
    """경로에서 파일명을 추출하고 비교용 문자열로 변환한다."""
    return filename.strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def load_questions(path):
    """QA 목록과 필수 필드 및 질문 ID의 중복 여부를 검증한다."""
    with path.open(encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError(f"Invalid QA list: {path}")
    seen = set()
    for row in records:
        for key in ("id", "question", "answer"):
            if not isinstance(row[key], str):
                raise ValueError(f"Invalid {key}: {row.get('id')}")
        if not row["id"].strip() or not row["question"].strip():
            raise ValueError("Empty ID or question")
        if row["id"] in seen:
            raise ValueError(f"Duplicate question ID: {row['id']}")
        seen.add(row["id"])
        if not isinstance(row["is_impossible"], bool) or not isinstance(row["contexts"], list):
            raise ValueError(f"Invalid QA fields: {row['id']}")
    return records


def reference_keys(records):
    """답변 가능한 질문에서 참조 문서의 파일명 집합을 추출한다."""
    return {
        filename_key(context["filename"])
        for row in records if not row["is_impossible"]
        for context in row["contexts"]
        if isinstance(context.get("filename"), str) and context["filename"].strip()
    }


def load_reference_chunks(path, keys):
    """참조 문서에 속하는 청크만 메모리에 저장한다."""
    by_filename = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8") as file:
        for row_id, line in enumerate(file):
            chunk = json.loads(line)
            chunk_id = chunk["chunk_id"]
            if chunk_id in seen:
                raise ValueError(f"Duplicate chunk ID: {chunk_id}")
            seen.add(chunk_id)
            key = filename_key(chunk["filename"])
            if key in keys:
                by_filename[key].append({**chunk, "row_id": row_id})
    if not seen:
        raise ValueError("Empty corpus")
    print("Corpus Chunks:", len(seen))
    print("Reference Filenames Found:", len(by_filename))
    return by_filename


def match_positive(record, by_filename):
    """참조 문서와 단일 청크 모두에 전체 정답이 포함된 사례를 추출한다."""
    query_id = record["id"]
    answer = normalize_text(record["answer"])
    if record["is_impossible"]:
        return [], {"query_id": query_id, "status": "unanswerable"}
    if not answer:
        return [], {"query_id": query_id, "status": "empty_answer"}

    positives = {}
    issues = []
    candidates = []
    for context in record["contexts"]:
        filename = context.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            issues.append("missing_filename")
            continue
        key = filename_key(filename)
        chunks = by_filename.get(key, [])
        if not chunks:
            issues.append(f"missing_document:{filename}")
            continue
        if len({chunk["document_id"] for chunk in chunks}) != 1:
            issues.append(f"ambiguous_filename:{filename}")
            continue
        candidates.extend(chunk["chunk_id"] for chunk in chunks)
        context_text = context.get("text")
        if not isinstance(context_text, str) or answer not in normalize_text(context_text):
            issues.append(f"answer_not_in_reference:{filename}")
            continue

        # 전체 정답이 단일 청크 안에 존재하는 경우만 선택한다.
        matched = False
        for chunk in chunks:
            if answer in normalize_text(chunk["text"]):
                matched = True
                positives[chunk["chunk_id"]] = {
                    "query_id": query_id,
                    "anchor": record["question"],
                    "answer": record["answer"],
                    "positive": chunk["text"],
                    "chunk_id": chunk["chunk_id"],
                    "document_id": chunk["document_id"],
                    "filename": chunk["filename"],
                    "row_id": chunk["row_id"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "match_type": "normalized_exact_answer",
                }
        if not matched:
            issues.append(f"answer_not_in_single_chunk:{filename}")

    status = "matched" if positives else "needs_review"
    audit = {
        "query_id": query_id,
        "status": status,
        "question": record["question"],
        "answer": record["answer"],
        "positive_chunk_ids": list(positives),
        "candidate_chunk_ids": list(dict.fromkeys(candidates)),
        "issues": issues,
    }
    if not record["contexts"]:
        audit["issues"].append("empty_contexts")
    return list(positives.values()), audit


def write_jsonl(path, rows):
    """JSONL 파일을 임시 파일에 기록한 뒤 교체한다."""
    temp = path.with_suffix(path.suffix + ".part")
    try:
        with temp.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def build_dataset(split, records, chunks, output_dir):
    """질문별 Positive 청크와 매핑 검토 기록을 저장한다."""
    positives = []
    audits = []
    for record in records:
        matched, audit = match_positive(record, chunks)
        positives.extend(matched)
        audits.append(audit)
    counts = Counter(row["status"] for row in audits)
    output_dir.mkdir(parents=True, exist_ok=True)
    positive_path = output_dir / f"{split}_positives.jsonl"
    audit_path = output_dir / f"{split}_positive_audit.jsonl"
    write_jsonl(positive_path, positives)
    write_jsonl(audit_path, audits)
    print(f"\n[{split} Positive Mapping]")
    print("Total Questions:", len(records))
    print("Answerable:", len(records) - counts["unanswerable"])
    print("Unanswerable:", counts["unanswerable"])
    print("Matched Questions:", counts["matched"])
    print("Needs Review:", counts["needs_review"] + counts["empty_answer"])
    print("Positive Pairs:", len(positives))
    print("Saved:", positive_path)
    print("Audit:", audit_path)


def run_single(argv=None):
    """지정한 데이터 분할의 정답 근거 청크를 추출한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    splits = SPLITS if args.split == "all" else {args.split: SPLITS[args.split]}
    records = {name: load_questions(path)[:args.limit] for name, path in splits.items()}
    keys = reference_keys([row for group in records.values() for row in group])
    chunks = load_reference_chunks(CHUNKS_PATH, keys)
    output_dir = DATA_DIR / "smoke" if args.limit is not None else DATA_DIR
    for name, group in records.items():
        build_dataset(name, group, chunks, output_dir)


def iter_jsonl(path):
    """JSONL 파일에서 레코드를 한 줄씩 읽는다."""
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def load_pending(split, limit=None):
    """검토가 필요한 질문만 추출한다."""
    path = DATA_DIR / f"{split}_positive_audit.jsonl"
    rows = [
        row for row in iter_jsonl(path)
        if row["status"] in ("needs_review", "empty_answer")
    ]
    return rows[:limit]


def load_candidates(path, wanted):
    """검토 대상 청크만 읽고 청크 ID를 기준으로 저장한다."""
    found = {}
    if not wanted:
        return found
    for row_id, chunk in enumerate(iter_jsonl(path)):
        chunk_id = chunk["chunk_id"]
        if chunk_id not in wanted:
            continue
        if chunk_id in found:
            raise ValueError(f"Duplicate chunk ID: {chunk_id}")
        found[chunk_id] = {
            "chunk_id": chunk_id,
            "row_id": row_id,
            "document_id": chunk["document_id"],
            "filename": chunk["filename"],
            "chunk_index": chunk["chunk_index"],
            "start_char": chunk["start_char"],
            "end_char": chunk["end_char"],
            "text": chunk["text"],
        }
    missing = wanted - found.keys()
    if missing:
        raise ValueError(f"Missing candidate chunks: {sorted(missing)[:10]}")
    return found


def make_review(row, chunks):
    """질문, 정답, 실패 원인 및 청크 원문을 검토 레코드로 구성한다."""
    candidates = [chunks[key] for key in dict.fromkeys(row.get("candidate_chunk_ids", []))]
    candidates.sort(key=lambda item: (item["document_id"], item["chunk_index"]))
    return {
        "query_id": row["query_id"],
        "question": row.get("question", ""),
        "answer": row.get("answer", ""),
        "issues": row.get("issues", []),
        "review_status": "pending",
        "approved_chunk_ids": [],
        "review_note": "",
        "candidate_chunks": candidates,
    }


def write_review(path, rows):
    """기존 검토 기록을 덮어쓰지 않고 JSON 파일을 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)
        file.write("\n")


def run_review(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")

    splits = ("train", "val") if args.split == "all" else (args.split,)
    output = DATA_DIR / "review"
    if args.limit is not None:
        output = output / f"smoke_{args.limit}"
    paths = {split: output / f"{split}_positive_review.json" for split in splits}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Existing review file: {path}")

    pending = {split: load_pending(split, args.limit) for split in splits}
    wanted = {
        key for rows in pending.values() for row in rows
        for key in row.get("candidate_chunk_ids", [])
    }
    chunks = load_candidates(DATA_DIR / "corpus_chunks.jsonl", wanted)

    for split in splits:
        rows = [make_review(row, chunks) for row in pending[split]]
        write_review(paths[split], rows)
        counts = Counter(
            reason for row in rows
            for reason in {issue.split(":", 1)[0] for issue in row["issues"]}
        )
        print(f"\n[{split} Positive Review]")
        print("Questions:", len(rows))
        print("Candidate Pairs:", sum(len(row["candidate_chunks"]) for row in rows))
        for reason, count in sorted(counts.items()):
            print(f"{reason}: {count}")
        print("Saved:", paths[split])


def reconstruct(chunks):
    """청크의 문자 위치와 중복 구간을 검증하여 원본 문서를 복원한다."""
    chunks = sorted(chunks, key=lambda c: c["start_char"])
    text = ""
    for chunk in chunks:
        start, end = chunk["start_char"], chunk["end_char"]
        value = chunk["text"]
        if start < 0 or end - start != len(value) or start > len(text):
            raise ValueError(f"Invalid chunk offsets: {chunk['chunk_id']}")
        overlap = min(len(text) - start, len(value))
        if text[start:start + overlap] != value[:overlap]:
            raise ValueError(f"Overlap mismatch: {chunk['chunk_id']}")
        text += value[overlap:]
    return text, chunks


def cover_span(chunks, start, end):
    """정답 구간을 빈틈없이 덮는 최소 개수의 청크를 선택한다."""
    selected = []
    cursor = start
    while cursor < end:
        eligible = [c for c in chunks if c["start_char"] <= cursor < c["end_char"]]
        if not eligible:
            raise ValueError("Answer span is not covered")
        chunk = max(eligible, key=lambda c: (c["end_char"], -c["start_char"]))
        selected.append(chunk)
        cursor = chunk["end_char"]
    return selected


def map_evidence(row):
    """참조 문서에서 공백을 정규화한 정답과 일치하는 다중 청크 근거를 추출한다."""
    answer = normalize_text(row["answer"])
    if not answer:
        return []
    allowed = {filename_key(issue.split(":", 1)[1]) for issue in row["issues"]
               if issue.startswith("answer_not_in_single_chunk:")}
    by_document = defaultdict(list)
    for chunk in row["candidate_chunks"]:
        if filename_key(chunk["filename"]) in allowed:
            by_document[chunk["document_id"]].append(chunk)
    pattern = re.compile(r"\s+".join(re.escape(word) for word in answer.split()))
    groups = []
    seen = set()
    for document_id, candidates in by_document.items():
        text, chunks = reconstruct(candidates)
        if any(answer in normalize_text(c["text"]) for c in chunks):
            continue
        for match in pattern.finditer(text):
            selected = cover_span(chunks, match.start(), match.end())
            ids = tuple(c["chunk_id"] for c in selected)
            if len(ids) < 2 or ids in seen:
                continue
            seen.add(ids)
            groups.append({
                "query_id": row["query_id"],
                "question": row["question"],
                "answer": row["answer"],
                "document_id": document_id,
                "filename": selected[0]["filename"],
                "chunk_ids": list(ids),
                "answer_start_char": match.start(),
                "answer_end_char": match.end(),
                "evidence_chunks": [{
                    "chunk_id": c["chunk_id"],
                    "row_id": c["row_id"],
                    "evidence_text": text[max(c["start_char"], match.start()):min(c["end_char"], match.end())],
                } for c in selected],
                "match_type": "normalized_exact_multi_chunk",
            })
    return groups


def write_json(path, rows):
    """검토 결과를 기존 파일과 분리하여 JSON 형식으로 저장한다."""
    with path.open("x", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)
        file.write("\n")


def run_multi(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    args = parser.parse_args(argv)
    splits = ("train", "val") if args.split == "all" else (args.split,)
    directory = DATA_DIR / "review"
    for split in splits:
        source = directory / f"{split}_positive_review.json"
        mapped_path = directory / f"{split}_multi_chunk_evidence.json"
        pending_path = directory / f"{split}_remaining_review.json"
        for path in (mapped_path, pending_path):
            if path.exists():
                raise FileExistsError(path)
        rows = json.loads(source.read_text(encoding="utf-8"))
        groups = []
        pending = []
        matched = 0
        for row in rows:
            evidence = map_evidence(row)
            if evidence:
                groups.extend(evidence)
                matched += 1
            else:
                pending.append(row)
        write_json(mapped_path, groups)
        write_json(pending_path, pending)
        print(f"\n[{split} Multi-chunk Evidence]")
        print("Review Questions:", len(rows))
        print("Multi-chunk Matched Questions:", matched)
        print("Evidence Groups:", len(groups))
        print("Remaining Review:", len(pending))
        print("Saved:", mapped_path)
        print("Remaining:", pending_path)


def read_json(path):
    """JSON 배열을 읽는다."""
    with path.open(encoding="utf-8") as file:
        rows = json.load(file)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array: {path}")
    return rows


def read_jsonl(path):
    """JSONL 파일에서 레코드 목록을 읽는다."""
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def require(condition, message):
    """데이터 검증 조건을 만족하지 않으면 예외를 발생시킨다."""
    if not condition:
        raise ValueError(message)


def merge_split(records, by_filename, singles, multis, reviews):
    """QA 원본 및 청크를 기준으로 근거와 학습 쌍을 검증하고 통합한다."""
    queries = {row["id"]: row for row in records}
    answerable = {qid for qid, row in queries.items() if not row["is_impossible"]}
    corpus = {c["chunk_id"]: c for chunks in by_filename.values() for c in chunks}
    groups = defaultdict(list)
    partials = defaultdict(set)
    notes = {}
    sources = defaultdict(set)
    pairs = []
    pair_keys = set()

    def check_query(row, question_key):
        """근거 레코드의 질문과 정답이 QA 원본과 같은지 확인한다."""
        qid = row["query_id"]
        require(qid in answerable, f"Unknown or unanswerable query: {qid}")
        q = queries[qid]
        require(row[question_key] == q["question"] and row["answer"] == q["answer"],
                f"QA mismatch: {qid}")
        return qid

    def get_chunk(qid, cid):
        """청크가 질문의 참조 문서에 속하는지 확인한다."""
        require(cid in corpus, f"Unknown chunk: {cid}")
        c = corpus[cid]
        keys = {filename_key(x["filename"]) for x in queries[qid]["contexts"]
                if isinstance(x.get("filename"), str) and x["filename"].strip()}
        require(filename_key(c["filename"]) in keys, f"Non-reference chunk: {qid}/{cid}")
        return c

    def check_chunk(qid, row, text_key="text"):
        """저장된 청크의 ID, 위치, 원문을 코퍼스와 대조한다."""
        c = get_chunk(qid, row["chunk_id"])
        for key in ("row_id", "document_id", "filename", "start_char", "end_char"):
            require(row[key] == c[key], f"Chunk {key} mismatch: {row['chunk_id']}")
        require(row[text_key] == c["text"], f"Chunk text mismatch: {row['chunk_id']}")
        return c

    def add_group(qid, ids, match_type, **extra):
        """정답 근거 청크 묶음을 중복 없이 등록한다."""
        require(isinstance(ids, list) and ids and len(ids) == len(set(ids)),
                f"Invalid evidence group: {qid}")
        for cid in ids:
            get_chunk(qid, cid)
        key = frozenset(ids)
        require(not any(frozenset(g["chunk_ids"]) == key for g in groups[qid]),
                f"Duplicate evidence group: {qid}/{ids}")
        groups[qid].append({"chunk_ids": ids, "match_type": match_type, **extra})

    def add_pair(qid, c, match_type):
        """단일 청크로 정답을 뒷받침하는 질문-청크 쌍을 등록한다."""
        key = (qid, c["chunk_id"])
        require(key not in pair_keys, f"Duplicate positive pair: {key}")
        pair_keys.add(key)
        q = queries[qid]
        pairs.append({"query_id": qid, "anchor": q["question"], "answer": q["answer"],
                      "positive": c["text"],
                      **{k: c[k] for k in ("chunk_id", "document_id", "filename", "row_id",
                                           "start_char", "end_char")},
                      "match_type": match_type})
        add_group(qid, [c["chunk_id"]], match_type)

    for row in singles:
        qid = check_query(row, "anchor")
        c = check_chunk(qid, row, "positive")
        require(row["match_type"] == "normalized_exact_answer" and
                bool(normalize_text(row["answer"])) and
                normalize_text(row["answer"]) in normalize_text(c["text"]),
                f"Invalid exact positive: {qid}")
        sources[qid].add("single")
        add_pair(qid, c, row["match_type"])

    for row in multis:
        qid = check_query(row, "question")
        ids = row["chunk_ids"]
        require(len(ids) >= 2 and row["match_type"] == "normalized_exact_multi_chunk",
                f"Invalid multi-chunk group: {qid}")
        require(ids == [e["chunk_id"] for e in row["evidence_chunks"]],
                f"Evidence chunk ID mismatch: {qid}")
        start, end = row["answer_start_char"], row["answer_end_char"]
        require(0 <= start < end, f"Invalid answer span: {qid}")
        cursor = start
        pieces = []
        for e in row["evidence_chunks"]:
            c = get_chunk(qid, e["chunk_id"])
            left, right = max(start, c["start_char"]), min(end, c["end_char"])
            require(c["document_id"] == row["document_id"] and c["filename"] == row["filename"]
                    and c["row_id"] == e["row_id"] and left <= cursor < right,
                    f"Invalid multi-chunk coverage: {qid}/{c['chunk_id']}")
            fragment = c["text"][left-c["start_char"]:right-c["start_char"]]
            require(fragment == e["evidence_text"], f"Evidence text mismatch: {qid}")
            require("".join(pieces)[left-start:cursor-start] == fragment[:cursor-left],
                    f"Evidence overlap mismatch: {qid}")
            pieces.append(fragment[cursor-left:])
            cursor = right
        require(cursor == end and normalize_text("".join(pieces)) == normalize_text(row["answer"]),
                f"Multi-chunk answer mismatch: {qid}")
        sources[qid].add("multi")
        add_group(qid, ids, row["match_type"], answer_start_char=start, answer_end_char=end)

    reviewed = set()
    for row in reviews:
        qid = check_query(row, "question")
        require(qid not in reviewed, f"Duplicate semantic review: {qid}")
        reviewed.add(qid)
        sources[qid].add("semantic")
        require(row["review_method"] == "llm_semantic_review", f"Unknown review method: {qid}")
        candidates = {c["chunk_id"]: check_chunk(qid, c) for c in row["candidate_chunks"]}
        ids = row["approved_chunk_ids"]
        evidence = row["evidence_groups"]
        partial = row["partial_chunk_ids"]
        status = row["review_status"]
        require(status in ("approved_single", "approved_multi", "partial_evidence"),
                f"Unresolved review: {qid}")
        require((status == "approved_single" and bool(ids) and not evidence) or
                (status == "approved_multi" and not ids and bool(evidence)) or
                (status == "partial_evidence" and not ids and not evidence and bool(partial)),
                f"Invalid review labels: {qid}")
        used = set(ids) | {cid for group in evidence for cid in group["chunk_ids"]}
        require(not used.intersection(partial) and (used | set(partial)) <= candidates.keys(),
                f"Invalid reviewed chunk IDs: {qid}")
        notes[qid] = row["review_note"]
        partials[qid].update(partial)
        for cid in ids:
            add_pair(qid, candidates[cid], "semantic_single")
        for group in evidence:
            require(len(group["chunk_ids"]) >= 2, f"Invalid semantic group: {qid}")
            add_group(qid, group["chunk_ids"], "semantic_multi")

    require(set(sources) == answerable, f"Missing evidence records: {sorted(answerable-set(sources))}")
    require(all(len(source) == 1 for source in sources.values()), "Overlapping mapping sources")

    evidence_rows = []
    for q in records:
        qid = q["id"]
        gs = groups.get(qid, [])
        partial = sorted(partials.get(qid, set()))
        refs = sorted({filename_key(c["filename"]) for c in q["contexts"]
                       if isinstance(c.get("filename"), str) and c["filename"].strip()})
        doc_ids = sorted({c["document_id"] for name in refs for c in by_filename.get(name, [])})
        single_ids = sorted({g["chunk_ids"][0] for g in gs if len(g["chunk_ids"]) == 1})
        multi_ids = sorted({cid for g in gs if len(g["chunk_ids"]) > 1 for cid in g["chunk_ids"]})
        status = ("unanswerable" if q["is_impossible"] else "single" if single_ids else
                  "multi" if gs else "partial")
        evidence_rows.append({"query_id": qid, "question": q["question"], "answer": q["answer"],
                              "is_impossible": q["is_impossible"], "status": status,
                              "reference_filenames": refs, "reference_document_ids": doc_ids,
                              "positive_chunk_ids": single_ids, "multi_chunk_ids": multi_ids,
                              "partial_chunk_ids": partial, "evidence_groups": gs,
                              "review_note": notes.get(qid, "")})
    return pairs, evidence_rows


def run_merge(argv=None):
    """분할별 단일 청크 쌍과 질문별 근거 목록을 저장한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    args = parser.parse_args(argv)
    splits = SPLITS if args.split == "all" else {args.split: SPLITS[args.split]}
    records = {name: load_questions(path) for name, path in splits.items()}
    # 답변 불가능 문항을 포함하여 참조 문서의 ID도 기록한다.
    keys = {filename_key(c["filename"]) for rows in records.values() for q in rows
            for c in q["contexts"] if isinstance(c.get("filename"), str) and c["filename"].strip()}
    chunks = load_reference_chunks(CHUNKS_PATH, keys)
    review_dir = DATA_DIR / "review"
    outputs = {}
    for split, rows in records.items():
        outputs[split] = merge_split(
            rows, chunks,
            read_jsonl(DATA_DIR / f"{split}_positives.jsonl"),
            read_json(review_dir / f"{split}_multi_chunk_evidence.json"),
            read_json(review_dir / f"{split}_semantic_review.json"),
        )
    for split, (pairs, evidence) in outputs.items():
        pair_path = DATA_DIR / f"{split}_positive_pairs.jsonl"
        evidence_path = DATA_DIR / f"{split}_evidence.jsonl"
        write_jsonl(pair_path, pairs)
        write_jsonl(evidence_path, evidence)
        counts = Counter(row["status"] for row in evidence)
        print(f"\n[{split} Integrated Evidence]")
        print("Total Questions:", len(evidence))
        print("Single-chunk Questions:", counts["single"])
        print("Multi-chunk Questions:", counts["multi"])
        print("Partial Evidence Questions:", counts["partial"])
        print("Unanswerable Questions:", counts["unanswerable"])
        print("Single-chunk Positive Pairs:", len(pairs))
        print("Multi-chunk Evidence Groups:", sum(len(g["chunk_ids"]) > 1 for r in evidence for g in r["evidence_groups"]))
        print("Saved:", pair_path)
        print("Evidence:", evidence_path)


def main():
    """명령에 맞는 처리 함수를 호출한다."""
    commands = {'single': run_single, 'review': run_review, 'multi': run_multi, 'merge': run_merge}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=tuple(commands))
    args = sys.argv[1:]
    if not args or args[0].startswith("-") and args[0] not in ("-h", "--help"):
        args = ['single', *args]
    selected = parser.parse_args(args[:1])
    commands[selected.command](args[1:])


if __name__ == "__main__":
    main()
