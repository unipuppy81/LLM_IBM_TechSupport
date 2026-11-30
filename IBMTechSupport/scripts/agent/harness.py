"""Bounded tool orchestration for the C1 support pipeline."""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from time import perf_counter

from evaluate.context_preservation_experiment import ABSTAIN, full_chunks

TOP_K = 10
NLI_THRESHOLD = 0.0003734179772436619
APP_THRESHOLD = 0.29709747433662415


@dataclass(frozen=True)
class Verification:
    grounding: float
    yes: float
    no: float
    uncertain: float

    def passes_c1(self):
        scores = (self.grounding, self.yes, self.no, self.uncertain)
        return (
            all(isfinite(score) and 0 <= score <= 1 for score in scores)
            and self.grounding >= NLI_THRESHOLD
            and self.yes >= APP_THRESHOLD
        )

    def passes_agent(self):
        return self.passes_c1() and self.yes > max(self.no, self.uncertain)

    def as_dict(self):
        return {name: score if isfinite(score) else None for name, score in vars(self).items()}


@dataclass
class Attempt:
    strategy: str
    query: str
    sources: list[dict]
    candidate: str = ABSTAIN
    verification: Verification | None = None
    tools: dict[str, float] = field(default_factory=dict)

    documents: list[dict] = field(default_factory=list)
    evidence_audit: dict | None = None
    generation_finish_reason: str | None = None

    def decision(self, *, agent):
        if not self.sources:
            return "no_evidence"
        if not self.candidate or ABSTAIN in self.candidate:
            return "generator_refused"
        if self.verification is None or not self.verification.passes_c1():
            return "c1_verifier_rejected"
        if agent and not self.verification.passes_agent():
            return "applicability_not_yes"
        if agent and self.evidence_audit is not None and not self.evidence_audit["passed"]:
            return self.evidence_audit["reason"]
        return "accepted"


@dataclass(frozen=True)
class Result:
    answer: str
    reason: str
    attempts: tuple[Attempt, ...]
    seconds: float
    rewrite_seconds: float | None = None
    retry_skipped: str | None = None

    def as_dict(self):
        traces = []
        for i, attempt in enumerate(self.attempts):
            skipped = i > 0 and self.retry_skipped
            traces.append({
                "strategy": attempt.strategy,
                "query": attempt.query,
                "sources": attempt.sources,
                "candidate": None if skipped else attempt.candidate,
                "input_documents": attempt.documents,
                "evidence_audit": attempt.evidence_audit,
                "generation_finish_reason": attempt.generation_finish_reason,
                "c1_decision": None if skipped else attempt.decision(agent=False),
                "agent_decision": None if skipped else attempt.decision(agent=True),
                "verification": attempt.verification.as_dict() if attempt.verification else None,
                "tool_seconds": attempt.tools,
            })
        return {
            "answer": self.answer,
            "reason": self.reason,
            "sources": self.attempts[-1].sources if self.reason == "accepted" else [],
            "attempts": traces,
            "seconds": self.seconds,
            "rewrite_seconds": self.rewrite_seconds,
            "retry_skipped": self.retry_skipped,
        }


class SupportAgent:
    """Call only the injected search, rewrite, generation and verification tools."""

    def __init__(
        self,
        *,
        search: Callable[[str, str, int], list[dict]],
        rewrite: Callable[[str], str],
        generate: Callable[[str, list[dict]], str],
        verify: Callable[[str, list[dict], str], Verification],
        audit=None,
    ):
        self.search = search
        self.rewrite = rewrite
        self.generate = generate
        self.verify = verify
        self.audit = audit

    def _search(self, query, strategy):
        start = perf_counter()
        ranked = self.search(query, strategy, TOP_K)
        seconds = perf_counter() - start
        # C1 takes the ranked Top3 before removing duplicates/empty chunks.
        documents = full_chunks(ranked[:3], limit=3)
        sources = [
            {"chunk_id": doc["chunk_id"], "filename": doc["filename"]}
            for doc in documents
        ]
        return Attempt(strategy, query, sources, tools={"search": seconds}, documents=documents), documents

    def _generate_and_verify(self, question, attempt, documents):
        if not documents:
            return
        # Generation and verification always receive the user's original question.
        start = perf_counter()
        attempt.candidate = self.generate(question, documents).strip()
        attempt.tools["generate"] = perf_counter() - start
        if attempt.candidate and ABSTAIN not in attempt.candidate:
            start = perf_counter()
            attempt.verification = self.verify(question, documents, attempt.candidate)
            attempt.tools["verify"] = perf_counter() - start

    def _audit(self, question, attempt, documents):
        if self.audit is not None and attempt.decision(agent=True) == "accepted":
            start = perf_counter()
            attempt.evidence_audit = self.audit(question, attempt.candidate, documents)
            attempt.tools["evidence_audit"] = perf_counter() - start

    @staticmethod
    def _result(attempts, *, agent, start, rewrite_seconds=None, retry_skipped=None):
        last = attempts[0] if retry_skipped else attempts[-1]
        reason = last.decision(agent=agent)
        return Result(
            answer=last.candidate if reason == "accepted" else ABSTAIN,
            reason=reason,
            attempts=tuple(attempts),
            seconds=perf_counter() - start,
            rewrite_seconds=rewrite_seconds,
            retry_skipped=retry_skipped,
        )

    def _run(self, question, *, retry):
        question = question.strip()
        if not question:
            raise ValueError("Question must contain text.")

        start = perf_counter()
        first, documents = self._search(question, "stage3")
        self._generate_and_verify(question, first, documents)
        baseline = self._result([first], agent=False, start=start)
        if not retry:
            return baseline, baseline
        self._audit(question, first, documents)
        if first.decision(agent=True) == "accepted":
            return baseline, self._result([first], agent=True, start=start)

        rewrite_start = perf_counter()
        rewritten = self.rewrite(question).strip()
        rewrite_seconds = perf_counter() - rewrite_start
        changed = bool(rewritten) and rewritten.casefold().split() != question.casefold().split()
        query, strategy = (rewritten, "stage3") if changed else (question, "hybrid")
        second, retry_docs = self._search(query, strategy)
        # Same ordered context produces the same deterministic candidate.
        retry_skipped = None
        if retry_docs and retry_docs == documents:
            retry_skipped = "identical_context"
        else:
            self._generate_and_verify(question, second, retry_docs)
            self._audit(question, second, retry_docs)
        return baseline, self._result(
            [first, second], agent=True, start=start, rewrite_seconds=rewrite_seconds,
            retry_skipped=retry_skipped,
        )

    def answer(self, question, *, agent=True):
        """Answer one question using the requested policy."""
        return self._run(question, retry=agent)[1]

    def compare(self, question):
        """Return paired C1 and agent results with exactly the same first attempt."""
        return self._run(question, retry=True)
