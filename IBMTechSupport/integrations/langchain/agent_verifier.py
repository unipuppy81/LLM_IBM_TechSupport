"""기존 V1의 최종 답변 검증을 LangChain Agent에 연결한다.

실제로 읽은 근거 ID만 허용하고 기존 NLI 및 Applicability 검증 정책을
유지한다. 검증 실패는 요청 상태에 기록하여 Controller가 다시 판단할 수
있도록 한다. 검증되지 않은 후보 답변이나 출처는 결과로 반환하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from copy import deepcopy

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from .agent_model import ROOT, load_native_controller
from .agent_state import AgentRequestState


def verify_candidate(state: AgentRequestState, message: AIMessage) -> dict:
    """최종 후보와 근거를 검사하고 승인된 답변만 반환한다."""
    state.remaining_seconds()
    native = state.native

    def rejected(reason, verification=None):
        return {
            "answer": native.ABSTAIN,
            "reason": reason,
            "sources": [],
            "verification": verification,
            "normal_termination": reason == "model_refused",
        }

    def invalid(detail):
        state.record_invalid(detail)
        return rejected("invalid_evidence")

    if not isinstance(message, AIMessage) or message.tool_calls or message.invalid_tool_calls:
        return invalid("Expected a final AIMessage without tool calls")

    answer = message.content
    ids = message.additional_kwargs.get("evidence_ids")
    try:
        action = native.validate_action({
            "type": "final", "answer": answer, "evidence_ids": deepcopy(ids),
        })
    except (ValueError, TypeError) as error:
        return invalid(str(error))

    answer = action["answer"]
    ids = action["evidence_ids"]
    if answer == native.ABSTAIN:
        if ids:
            return invalid("Refusal must have empty evidence_ids")
        return rejected("model_refused")

    if native.ABSTAIN in answer or not ids or any(i not in state.evidence for i in ids):
        return invalid("Answer must cite actually read evidence IDs")

    # 기존 V1과 동일한 작업 프로세스와 시간 제한을 사용한다.
    verification = state.invoke_backend("verify", {
        "question": state.question,
        "answer": answer,
        "documents": [deepcopy(state.evidence[i]) for i in ids],
    })
    state.stats["verification_calls"] += 1

    # 백엔드가 반환한 검증 결과의 형식과 판정 일관성을 확인한다.
    if not isinstance(verification, dict):
        raise ValueError("Invalid verification result")
    app = verification.get("applicability")
    if not isinstance(app, dict):
        raise ValueError("Invalid applicability scores")
    grounding = verification.get("grounding")
    scores = [grounding, app.get("YES"), app.get("NO"), app.get("UNCERTAIN")]
    if not all(type(x) in (int, float) and 0 <= x <= 1 and math.isfinite(x) for x in scores):
        raise ValueError("Nonfinite or out-of-range verification scores")
    passed = (
        grounding >= native.NLI_THRESHOLD
        and app["YES"] >= native.APP_THRESHOLD
        and app["YES"] > max(app["NO"], app["UNCERTAIN"])
    )
    if type(verification.get("passed")) is not bool or verification["passed"] != passed:
        raise ValueError("Inconsistent verification decision")

    if not passed:
        state.stats["verification_rejections"] += 1
        state.invalid_streak = 0
        state.history.append({
            "action": deepcopy(action),
            "error": "answer_not_verified",
            "verification": deepcopy(verification),
        })
        return rejected("answer_not_verified", deepcopy(verification))

    return {
        "answer": answer,
        "reason": "answered",
        "sources": [{"evidence_id": i, **deepcopy(state.evidence[i])} for i in ids],
        "verification": deepcopy(verification),
        "normal_termination": True,
    }


def create_verifier(state: AgentRequestState) -> RunnableLambda:
    """요청 상태에 연결된 LangChain 검증 Runnable을 생성한다."""
    return RunnableLambda(lambda message: verify_candidate(state, message))


def self_test():
    """가짜 백엔드로 승인, 거부, 근거 검증 및 예외 전파를 검사한다."""
    from unittest.mock import Mock

    native = load_native_controller()
    backend = Mock()
    state = AgentRequestState("Does StoredIQ support TLS 1.2?", backend)
    text = "StoredIQ supports TLS 1.2."
    state.found["c1"] = {"chunk_id": "c1", "filename": "test.txt", "text": text}
    state.evidence["e1"] = {**state.found["c1"], "start": 0, "end": len(text)}
    verifier = create_verifier(state)

    def candidate(answer=text, ids=None):
        return AIMessage(content=answer, additional_kwargs={"evidence_ids": ["e1"] if ids is None else ids})

    def scores(nli=1.0, yes=0.8, no=0.1, uncertain=0.1, passed=True):
        return {"passed": passed, "grounding": nli,
                "applicability": {"YES": yes, "NO": no, "UNCERTAIN": uncertain}}

    backend.call.return_value = scores()
    result = verifier.invoke(candidate())
    assert result["reason"] == "answered" and result["answer"] == text
    assert result["sources"][0]["evidence_id"] == "e1"
    operation, data, timeout = backend.call.call_args.args
    assert operation == "verify" and data == {"question": state.question, "answer": text,
                                              "documents": [state.evidence["e1"]]}
    assert 0 < timeout <= state.limits.call_timeout
    assert state.stats["verification_calls"] == 1

    backend.call.reset_mock()
    assert verifier.invoke(candidate(native.ABSTAIN, []))["reason"] == "model_refused"
    backend.call.assert_not_called()

    for value in (scores(nli=native.NLI_THRESHOLD / 2, passed=False),
                  scores(yes=native.APP_THRESHOLD / 2, no=0.7, passed=False),
                  scores(yes=0.4, no=0.4, uncertain=0.2, passed=False),
                  scores(yes=0.4, no=0.1, uncertain=0.5, passed=False)):
        backend.call.return_value = value
        result = verifier.invoke(candidate())
        assert result["reason"] == "answer_not_verified"
        assert result["answer"] == native.ABSTAIN and not result["sources"]
        assert state.history[-1]["error"] == "answer_not_verified"
        assert not result["normal_termination"]
    assert state.stats["verification_rejections"] == 4

    backend.call.reset_mock()
    for ids in (["c1"], ["missing"], [], ["e1", "e1"]):
        fresh = AgentRequestState(state.question, backend)
        fresh.evidence.update(deepcopy(state.evidence))
        result = create_verifier(fresh).invoke(candidate(ids=ids))
        assert result["reason"] == "invalid_evidence" and not result["sources"]
        assert fresh.stats["invalid_actions"] == 1
    assert verifier.invoke(candidate(native.ABSTAIN))["reason"] == "invalid_evidence"
    backend.call.assert_not_called()

    for value in (scores(nli=float("nan")), scores(yes=1.1), scores(passed=False)):
        backend.call.return_value = value
        try:
            verifier.invoke(candidate())
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid verification result accepted")

    backend.call.side_effect = TimeoutError("worker stopped")
    try:
        verifier.invoke(candidate())
    except TimeoutError:
        pass
    else:
        raise AssertionError("Verification timeout swallowed")
    print("LangChain Agent Verifier Self Test: OK")


def main():
    """자체 테스트 또는 실제 검색, 읽기 및 GPU 검증을 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question")
    parser.add_argument("--answer", help="Candidate answer for the GPU verification test")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    native = load_native_controller()
    question = native.text_arg(args.question, "question", 6000)
    if args.answer is None:
        parser.error("--question requires --answer for the verification test")
    answer = native.text_arg(args.answer, "answer", 6000)
    if answer == native.ABSTAIN:
        parser.error("Provide a candidate answer to exercise GPU verification")
    limits = native.Limits()
    worker = native.ModelProcess(ROOT, False, limits.startup_timeout)
    try:
        state = AgentRequestState(question, worker, limits)
        search, read = state.create_tools()
        observation = json.loads(search.invoke({"query": question, "strategy": "hybrid", "top_k": 1}))
        if not observation.get("ok") or not observation.get("results"):
            raise SystemExit("Search failed or returned no documents")
        # 검증 기능만 분리해서 시험하므로 테스트 코드가 첫 문서를 선택한다.
        chunk_id = observation["results"][0]["chunk_id"]
        evidence = json.loads(read.invoke({"chunk_id": chunk_id, "offset": 0, "max_chars": 6000}))
        if not evidence.get("ok"):
            raise SystemExit("Read failed")
        message = AIMessage(content=answer, additional_kwargs={"evidence_ids": [evidence["evidence_id"]]})
        result = create_verifier(state).invoke(message)
        print(json.dumps({**result, "stats": dict(state.stats)}, ensure_ascii=False, indent=2))
        if state.stats["verification_calls"] != 1:
            raise SystemExit("GPU verification was not executed")
        print("LangChain Agent Verifier Integration Test: OK")
    finally:
        worker.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
