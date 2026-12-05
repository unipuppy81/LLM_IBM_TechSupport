"""문서 단위 검색 성능과 서비스 검색 성능을 평가한다."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean

RANKING_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = RANKING_DIR.parent
DATA_DIR = RANKING_DIR / "datasets"
RESULT_DIR = RANKING_DIR / "results"
CHUNKS_PATH = DATA_DIR / "corpus_chunks.jsonl"
BM25_DIR = DATA_DIR / "bm25_index"
HNSW_PATH = DATA_DIR / "corpus_faiss_pca192_hnsw_m32.index"
VAL_PATH = PROJECT_DIR / "data/processed/val_106.json"
CONFIG_PATH = PROJECT_DIR / "configs/rag/retrieval.yaml"

sys.path.insert(0, str(PROJECT_DIR / "scripts"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_bm25():
    # BM25 인덱스 구축에 필요한 모듈을 불러온다.
    import bm25_search as bm25

    if BM25_DIR.exists():
        raise FileExistsError(f"Existing index protected: {BM25_DIR}")
    bm25.CORPUS_PATH = CHUNKS_PATH
    bm25.INDEX_DIR = BM25_DIR
    bm25.build_index()
    print("BM25 index saved:", BM25_DIR)


def metrics_at_k(ranking, relevant, k):
    # 순위는 청크 단위로 계산하며, 동일한 원본 문서는 최초 등장 시에만 관련성을 인정한다.
    seen = set()
    gains = []
    for key in ranking[:k]:
        gains.append(int(key in relevant and key not in seen))
        seen.add(key)
    hit_count = sum(gains)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    reciprocal = next((1 / (i + 1) for i, g in enumerate(gains) if g), 0.0)
    return {
        f"Hit@{k}": float(hit_count > 0),
        f"Recall@{k}": hit_count / len(relevant),
        f"MRR@{k}": reciprocal,
        f"NDCG@{k}": dcg / idcg,
    }


def evaluate(limit):
    # Mac에서 FAISS를 먼저 불러올 때 비정상 종료가 발생했으므로 PyTorch를 먼저 불러온다.
    import torch
    import numpy as np
    from sentence_transformers import CrossEncoder
    import bm25_search as bm25
    import dense_search as dense
    import hybrid_search as hybrid
    import reranker_search as reranking
    from document_utils import filename_key
    from retrieval_config import load_retrieval_config

    config = load_retrieval_config()
    if (config["dense"]["faiss"]["index_type"] != "hnsw"
            or config["dense"]["pca"]["dimension"] != 192
            or config["dense"]["faiss"]["m"] != 32):
        raise ValueError("Unexpected baseline configuration (expected PCA192/HNSW M32)")
    if hybrid.CANDIDATE_K < 10 or reranking.CANDIDATE_K != 10 or reranking.TOP_K != 5:
        raise ValueError("Unexpected baseline candidate sizes")

    # 실행 중 사용하는 경로만 변경하며, 기존 소스 코드와 설정 파일은 수정하지 않는다.
    bm25.INDEX_DIR = BM25_DIR
    dense.CHUNKS_PATH = CHUNKS_PATH
    dense.INDEX_PATH = HNSW_PATH
    model, index, chunks = dense.load_retriever()
    bm25_index = hybrid.load_bm25(chunks)
    # 평가 전에 BM25에 저장된 문서 청크와 재생성한 청크가 일치하는지 검증한다.
    retriever = bm25_index[0]
    if len(retriever.corpus) != len(chunks):
        raise ValueError("BM25 stored corpus size mismatch")
    for i, chunk in enumerate(chunks):
        stored = retriever.corpus[i]
        if (stored["chunk_id"] != chunk["chunk_id"]
                or stored["text"] != chunk["text"]
                or stored["filename"] != chunk["filename"]):
            raise ValueError(f"BM25 corpus alignment mismatch at row {i}")

    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    reranker = CrossEncoder(
        str(PROJECT_DIR / "models" / reranking.RERANKER_MODEL.split("/")[-1]),
        device=device, max_length=reranking.MAX_LENGTH, local_files_only=True,
    )
    source_keys = [filename_key(c["filename"]) for c in chunks]
    known_sources = set(source_keys)
    dataset = json.loads(VAL_PATH.read_text(encoding="utf-8"))
    eligible = []
    skipped_impossible = 0
    skipped_unlabeled = []
    missing_sources = []
    for record in dataset:
        if record["is_impossible"]:
            skipped_impossible += 1
            continue
        relevant = {filename_key(c["filename"]) for c in record["contexts"]
                    if c.get("filename")}
        if not relevant:
            skipped_unlabeled.append(record["id"])
            continue
        missing = relevant - known_sources
        if missing:
            missing_sources.append({"id": record["id"], "filenames": sorted(missing)})
        eligible.append((record, relevant))
    if not eligible:
        raise ValueError("No answerable labeled questions")
    if len({r["id"] for r, _ in eligible}) != len(eligible):
        raise ValueError("Duplicate evaluation question IDs")
    if limit is not None:
        eligible = eligible[:limit]

    methods = ("bm25", "dense", "hybrid", "reranker")
    cutoff = {m: (1, 5, 10) if m != "reranker" else (1, 5, 10) for m in methods}
    totals = {m: {} for m in methods}
    details = []
    hybrid_times, rerank_times = [], []

    def search(question):
        start = time.perf_counter()
        b, d, h, _ = hybrid.search_all(model, index, bm25_index, [question])[0]
        hybrid_ms = (time.perf_counter() - start) * 1000
        candidates = h[:reranking.CANDIDATE_K]
        start = time.perf_counter()
        if candidates:
            pairs = [(question, reranking.get_chunk_text(chunks[i])) for i in candidates]
            scores = np.asarray(reranker.predict(
                pairs, batch_size=reranking.BATCH_SIZE, show_progress_bar=False,
                convert_to_numpy=True,
            )).reshape(-1)
            if len(scores) != len(candidates) or not np.isfinite(scores).all():
                raise ValueError("Invalid CrossEncoder scores")
            order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
            r = [candidates[i] for i in order]
        else:
            r = []
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        rerank_ms = (time.perf_counter() - start) * 1000
        return dict(zip(methods, (b, d, h, r))), hybrid_ms, rerank_ms

    # 워밍업을 한 번 실행하며, 소요 시간과 평가 지표 집계에서는 제외한다.
    search(eligible[0][0]["question"])
    print(f"Evaluating {len(eligible)} answerable questions | reranker={device}", flush=True)
    for number, (record, relevant) in enumerate(eligible, 1):
        rankings, hybrid_ms, rerank_ms = search(record["question"])
        hybrid_times.append(hybrid_ms)
        rerank_times.append(rerank_ms)
        item = {"id": record["id"], "relevant_filenames": sorted(relevant),
                "rankings": {}, "metrics": {},
                "hybrid_ms": hybrid_ms, "reranker_ms": rerank_ms}
        for name, rows in rankings.items():
            keys = [source_keys[i] for i in rows]
            scores = {}
            for k in cutoff[name]:
                scores.update(metrics_at_k(keys, relevant, k))
            for key, value in scores.items():
                totals[name].setdefault(key, []).append(value)
            item["metrics"][name] = scores
            item["rankings"][name] = [
                {"chunk_id": chunks[i]["chunk_id"], "filename": chunks[i]["filename"]}
                for i in rows[:10]
            ]
        details.append(item)
        if number % 10 == 0 or number == len(eligible):
            print(f"Evaluated: {number}/{len(eligible)}", flush=True)

    summary = {m: {key: mean(values) for key, values in metrics.items()}
               for m, metrics in totals.items()}

    def latency(values):
        return {"p50_ms": float(np.percentile(values, 50)),
                "p95_ms": float(np.percentile(values, 95))}

    report = {
        "scope": "document relevance at chunk ranks; duplicate sources earn credit once",
        "reranker_at_10": "diagnostic pre-top5 cutoff, not deployed top5 output",
        "service_policy": "not evaluated by this script",
        "dataset": VAL_PATH.name, "dataset_sha256": sha256(VAL_PATH),
        "corpus_sha256": sha256(CHUNKS_PATH), "config_sha256": sha256(CONFIG_PATH),
        "hnsw_sha256": sha256(HNSW_PATH), "config": config,
        "questions_total": len(dataset), "questions_evaluated": len(eligible),
        "skipped_impossible": skipped_impossible, "skipped_unlabeled_ids": skipped_unlabeled,
        "missing_reference_sources_all_answerable": missing_sources,
        "limit": limit, "dense_device": str(model.device), "reranker_device": device,
        "metrics": summary,
        "latency": {"hybrid_including_bm25_and_dense": latency(hybrid_times),
                    "reranker_incremental": latency(rerank_times),
                    "combined": latency([a + b for a, b in zip(hybrid_times, rerank_times)])},
        "per_question": details,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULT_DIR / ("baseline_smoke.json" if limit else "baseline.json")
    if output.exists():
        raise FileExistsError(f"Existing result protected: {output}")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print("\n[Baseline: document-level relevance]")
    print(f"{'Method':<12} {'Hit@1':>8} {'Hit@5':>8} {'Recall@5':>10} {'MRR@10':>9} {'NDCG@5':>9}")
    for m in methods:
        s = summary[m]
        print(f"{m:<12} {s['Hit@1']:8.4f} {s['Hit@5']:8.4f} {s['Recall@5']:10.4f} {s['MRR@10']:9.4f} {s['NDCG@5']:9.4f}")
    print("Saved:", output)




TOP_K = 5
SELECTED_CONFIG = PROJECT_DIR / "configs/rag/retrieval_stage2_selected.yaml"


def evaluate_service(limit=None):
    # macOS의 라이브러리 충돌 가능성을 줄이기 위해 PyTorch를 먼저 로딩한다.
    import torch
    import numpy as np
    from sentence_transformers import CrossEncoder
    import bm25_search as bm25
    import dense_search as dense
    import hybrid_search as hybrid
    import reranker_search as reranking
    from constraint_retrieval import retrieve_all_stage2
    from document_utils import filename_key

    output = RESULT_DIR / ("service_baseline_smoke.json" if limit is not None else "service_baseline.json")
    if output.exists():
        raise FileExistsError(f"Existing result protected: {output}")

    # 기존 기준선과 동일한 평가 질문 및 검색 자산을 사용한다.
    baseline = json.loads((RESULT_DIR / "baseline.json").read_text(encoding="utf-8"))
    for key, path in (("dataset_sha256", VAL_PATH), ("corpus_sha256", CHUNKS_PATH),
                      ("config_sha256", CONFIG_PATH), ("hnsw_sha256", HNSW_PATH)):
        if baseline[key] != sha256(path):
            raise ValueError(f"Baseline asset mismatch: {path}")
    if baseline.get("limit") is not None:
        raise ValueError("Full baseline required")
    records = json.loads(VAL_PATH.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate validation IDs")
    eligible = baseline["per_question"]
    if limit is not None:
        eligible = eligible[:limit]
    if not eligible:
        raise ValueError("No evaluation questions")

    # 기존 코드의 경로만 실행 중에 변경하고 저장소 원본은 수정하지 않는다.
    bm25.INDEX_DIR = BM25_DIR
    dense.CHUNKS_PATH = CHUNKS_PATH
    dense.INDEX_PATH = HNSW_PATH
    model, index, chunks = dense.load_retriever()
    bm25_index = hybrid.load_bm25(chunks)
    corpus = bm25_index[0].corpus
    if len(corpus) != len(chunks):
        raise ValueError("BM25 corpus size mismatch")
    for i, chunk in enumerate(chunks):
        stored = corpus[i]
        if any(stored[k] != chunk[k] for k in ("chunk_id", "filename", "text")):
            raise ValueError(f"BM25 corpus alignment mismatch: {i}")

    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    reranker = CrossEncoder(
        str(PROJECT_DIR / "models" / reranking.RERANKER_MODEL.split("/")[-1]),
        device=device, max_length=reranking.MAX_LENGTH, local_files_only=True,
    )
    system = (model, index, bm25_index, chunks)

    def search(question):
        # 기존 서비스의 Stage3 검색 경로를 호출한다. 최종 생성 및 검증은 수행하지 않는다.
        start = time.perf_counter()
        groups, _ = retrieve_all_stage2(
            [question], TOP_K, search_system=system,
            selected_config_path=SELECTED_CONFIG, reranker=reranker,
            stage3_light=True,
        )
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        docs = groups[0]
        for doc in docs:
            if chunks[doc["row_id"]]["chunk_id"] != doc["chunk_id"]:
                raise ValueError("Stage3 chunk ID mismatch")
            if not np.isfinite(doc["score"]):
                raise ValueError("Invalid Stage3 score")
            if doc.get("reranker_score") is not None and not np.isfinite(doc["reranker_score"]):
                raise ValueError("Invalid reranker score")
        return docs, elapsed

    # 첫 번째 질문으로 워밍업한 후 평가를 시작한다.
    search(by_id[eligible[0]["id"]]["question"])
    details = []
    print(f"Evaluating Stage3: {len(eligible)} questions | reranker={device}", flush=True)
    for n, item in enumerate(eligible, 1):
        record = by_id[item["id"]]
        relevant = set(item["relevant_filenames"])
        docs, elapsed = search(record["question"])
        ranking = [filename_key(d["filename"]) for d in docs]
        scores = {}
        for k in (1, 5):
            scores.update(metrics_at_k(ranking, relevant, k))
        details.append({"id": item["id"], "relevant_filenames": sorted(relevant),
                        "rankings": [{"chunk_id": d["chunk_id"], "filename": d["filename"],
                                      "score": float(d["score"])} for d in docs],
                        "metrics": scores, "latency_ms": elapsed})
        if n % 10 == 0 or n == len(eligible):
            print(f"Evaluated: {n}/{len(eligible)}", flush=True)

    keys = ("Hit@1", "Hit@5", "Recall@5", "MRR@5", "NDCG@5")
    summary = {k: mean(d["metrics"][k] for d in details) for k in keys}
    # 서비스 출력은 상위 5개이므로 비교 지표도 같은 범위로 제한한다.
    comparisons = {method: {k: mean(d["metrics"][method][k] for d in eligible) for k in keys}
                   for method in baseline["metrics"]}
    times = [d["latency_ms"] for d in details]
    report = {"scope": "Stage3 search only; document relevance at chunk ranks",
              "top_k": TOP_K, "questions_evaluated": len(details), "limit": limit,
              "baseline_sha256": sha256(RESULT_DIR / "baseline.json"),
              "selected_config_sha256": sha256(SELECTED_CONFIG),
              "dense_device": str(model.device), "reranker_device": device,
              "metrics": summary, "comparison_same_questions": comparisons,
              "latency": {"p50_ms": float(np.percentile(times, 50)),
                          "p95_ms": float(np.percentile(times, 95))},
              "per_question": details}
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("\n[Service baseline: Stage3 search only]")
    print(f"{'Method':<12}" + "".join(f"{k:>12}" for k in keys))
    for name, values in {**comparisons, "stage3": summary}.items():
        print(f"{name:<12}" + "".join(f"{values[k]:12.4f}" for k in keys))
    print("Saved:", output)


def main():
    """검색 인덱스 구축 또는 검색 평가를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build-bm25", "evaluate", "service"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.command == "build-bm25"):
        parser.error("--limit must be positive and used with evaluate or service")
    if args.command == "build-bm25":
        build_bm25()
    elif args.command == "evaluate":
        evaluate(args.limit)
    else:
        evaluate_service(args.limit)


if __name__ == "__main__":
    main()
