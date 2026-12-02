"""Connect agent tools to the established IBM support models and indexes."""

from pathlib import Path

from .harness import SupportAgent, Verification
from .evidence import audit_claims

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/rag/v3.yaml"


def guarded_rewrite(question):
    from constraint_retrieval import extract_signals, rewrite_query

    rewritten = rewrite_query(question)
    # Preserve the recognized product, version, CVE/APAR and error-code signals.
    return rewritten if extract_signals(rewritten) == extract_signals(question) else question


def build_agent():
    import torch
    import yaml

    if not torch.cuda.is_available():
        raise RuntimeError("The existing C1 runtime requires CUDA.")

    with CONFIG.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    model_dir = ROOT / config["model"]["path"]
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing local Qwen model: {model_dir}")

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from dense_search import CHUNKS_PATH, INDEX_PATH, MODEL_DIR
    from hybrid_search import BM25_INDEX_DIR
    from load_base_model import load_model
    from rag_pipeline import generate_rag_answer, load_search_system, retrieve_all
    from reranker_search import MAX_LENGTH, RERANKER_MODEL
    from sentence_transformers import CrossEncoder
    from constraint_retrieval import get_chunk_text, retrieve_all_stage2
    from evaluate.grounding_verifier_experiment import payload
    from evaluate.grounding_verifier_score_experiment import (
        APPLICABILITY, MODEL, REV, label_scores, nli_scores,
    )

    required = (CHUNKS_PATH, INDEX_PATH, MODEL_DIR / "config.json",
                BM25_INDEX_DIR / "params.index.json")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing retrieval assets: " + ", ".join(missing))

    reranker_path = snapshot_download(RERANKER_MODEL, local_files_only=True)
    nli_path = snapshot_download(MODEL, revision=REV, local_files_only=True)
    system = load_search_system()
    reranker = CrossEncoder(reranker_path, device="cuda", max_length=MAX_LENGTH)
    model, tokenizer, generation = load_model(config)
    nli_tokenizer = AutoTokenizer.from_pretrained(nli_path, local_files_only=True)
    nli_model = AutoModelForSequenceClassification.from_pretrained(
        nli_path, local_files_only=True,
    ).to("cuda").eval()
    labels = [nli_model.config.id2label[i].lower() for i in range(3)]
    if labels != ["contradiction", "entailment", "neutral"]:
        raise ValueError(f"Unexpected NLI label order: {labels}")

    def search(query, strategy, top_k):
        if strategy == "hybrid":
            groups, _ = retrieve_all([query], "hybrid", top_k, search_system=system)
            return groups[0]
        if strategy != "stage3":
            raise ValueError(f"Unknown search strategy: {strategy}")

        groups, _ = retrieve_all_stage2(
            [query], top_k, search_system=system, reranker=reranker, stage3_light=True,
        )
        # Preserve Stage3 ranking and restore the original source text for C1.
        docs = []
        for doc in groups[0]:
            chunk = system[3][doc["row_id"]]
            if chunk["chunk_id"] != doc["chunk_id"]:
                raise ValueError("Stage3 returned an inconsistent corpus chunk ID.")
            docs.append({**doc, "text": get_chunk_text(chunk)})
        return docs

    def generate(question, documents):
        answer, _, _ = generate_rag_answer(
            model, tokenizer, generation, question, documents, config["prompt"],
        )
        return answer

    def verify(question, documents, answer):
        scores = label_scores(
            model, tokenizer, APPLICABILITY, payload(question, documents, answer),
        )["probabilities"]
        grounding = nli_scores(
            nli_model, nli_tokenizer, question, documents, answer, batch=8,
        )["grounding"]
        return Verification(grounding, scores["YES"], scores["NO"], scores["UNCERTAIN"])

    def score_claim(text, claim):
        # Window the source so the NLI input stays within 512 tokens.
        claim_ids = nli_tokenizer.encode(claim, add_special_tokens=False, verbose=False)
        budget = 512 - len(claim_ids) - nli_tokenizer.num_special_tokens_to_add(pair=True)
        if budget < 32:
            return None
        ids = nli_tokenizer.encode(text, add_special_tokens=False, verbose=False)
        if not ids:
            return None
        best = 0.0
        stride = max(1, budget - 64)
        with torch.inference_mode():
            for offset in range(0, len(ids), stride):
                window = ids[offset:offset + budget]
                window_text = nli_tokenizer.decode(window, skip_special_tokens=True)
                encoded = nli_tokenizer(
                    window_text,
                    claim,
                    add_special_tokens=True,
                    truncation="only_first",
                    max_length=512,
                    return_attention_mask=True,
                    return_tensors="pt",
                )
                logits = nli_model(**{k: v.to("cuda") for k, v in encoded.items()}).logits
                best = max(best, float(logits.softmax(-1)[0, 1].item()))
                if offset + budget >= len(ids):
                    break
        return best

    def audit(question, answer, documents):
        return audit_claims(question, answer, documents, score_claim)

    return SupportAgent(search=search, rewrite=guarded_rewrite, generate=generate,
                        verify=verify, audit=audit)
