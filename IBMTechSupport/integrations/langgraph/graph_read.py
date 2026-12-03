"""LangGraph Agent의 문서 읽기 노드를 구현한다.

검색에 성공한 문서의 지정 범위를 읽고 실제 근거를 공유 상태에 등록한다.
기존 V1과 동일하게 중복 도구 요청, 도구 호출 예산, 근거 문자 예산,
전체 질문의 시간 제한을 검사한다. 입력 상태는 직접 변경하지 않는다.
문서 읽기는 메모리에 저장된 검색 결과를 사용하므로 별도의 모델 호출이 없다.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from copy import deepcopy

from .graph_controller import controller_node
from .graph_search import emit_progress, search_node, tool_fingerprint
from .graph_state import (
    ROOT, AgentState, create_initial_state, load_native_controller,
    remaining_evidence_chars, remaining_seconds, remaining_tool_calls, stop_update,
)


def read_document_node(state: AgentState, *, native=None,
                       clock=time.monotonic, on_progress=None) -> dict:
    """문서 범위를 읽고 근거 및 실행 기록의 변경값을 반환한다."""
    if state["route"] != "read_document":
        raise ValueError("Read requires route=read_document")
    native = native if native is not None else load_native_controller()
    action = native.validate_action(deepcopy(state["action"]))
    if action["type"] != "tool_call" or action["name"] != "read_document":
        raise ValueError("Read node requires a read_document action")
    args = action["arguments"]
    stats = dict(state["stats"])
    seen = list(state["seen"])
    evidence = deepcopy(state["evidence"])
    history = deepcopy(state["history"])
    step = stats.get("controller_calls", 0)

    def bump(name):
        stats[name] = stats.get(name, 0) + 1

    def stop(reason):
        return {**stop_update(reason), "stats": stats, "seen": seen}

    try:
        remaining_seconds(state, clock=clock)
        available = remaining_tool_calls(state)
        bump("tool_requests")
        if available == 0:
            return stop("tool_limit")
        fingerprint = tool_fingerprint("read_document", args)
        if fingerprint in seen:
            bump("repeated_calls")
            observation = {"ok": False, "error": "repeated_call",
                           "detail": "Choose a different call or finish."}
            emit_progress(on_progress, "tool_skipped", step=step,
                          tool="read_document", reason="repeated_call")
        else:
            seen.append(fingerprint)
            bump("tool_executions")
            try:
                chunk_id = args["chunk_id"]
                if chunk_id not in state["found"]:
                    raise ValueError("chunk_id must come from a successful search")
                doc = state["found"][chunk_id]
                offset = args["offset"]
                if offset >= len(doc["text"]):
                    raise ValueError("offset is outside the chunk")
                emit_progress(on_progress, "document_read_started", step=step)
                body = doc["text"][offset:offset + args["max_chars"]]
                if len(body) > remaining_evidence_chars(state):
                    raise ValueError("Evidence character budget exceeded. Finish using evidence already read.")
                eid = f"e{len(evidence) + 1}"
                if eid in evidence:
                    raise ValueError("Evidence ID already exists")
                end = offset + len(body)
                item = {"chunk_id": chunk_id, "filename": doc["filename"],
                        "text": body, "start": offset, "end": end}
                observation = {"ok": True, "evidence_id": eid, **item,
                               "next_offset": end if end < len(doc["text"]) else None}
                remaining_seconds(state, clock=clock)
                evidence[eid] = item
                bump("tool_successes")
                emit_progress(on_progress, "document_read_completed", step=step, evidence_id=eid)
            except (ValueError, KeyError) as error:
                bump("tool_errors")
                bump("invalid_arguments")
                observation = {"ok": False, "error": type(error).__name__, "detail": str(error)}
                emit_progress(on_progress, "tool_failed", step=step, tool="read_document")
        history.append({"action": action, "observation": observation})
        return {"evidence": evidence, "history": history, "seen": seen, "stats": stats,
                "invalid_streak": 0, "action": None, "route": "controller"}
    except TimeoutError:
        bump("timeouts")
        return stop("timeout")


def create_read_node(*, native=None, clock=time.monotonic, on_progress=None):
    """StateGraph에 등록할 단일 State 인자 읽기 노드를 생성한다."""
    def node(state: AgentState) -> dict:
        return read_document_node(state, native=native, clock=clock, on_progress=on_progress)
    return node


def self_test(native=None):
    """문서 읽기, 범위, 중복, 실행 예산, 시간 제한 및 상태 격리를 검증한다."""
    native = native if native is not None else load_native_controller()
    limits = native.Limits(max_tool_calls=4, max_evidence_chars=10)
    events = []
    node = create_read_node(native=native, on_progress=events.append)
    doc = {"chunk_id": "c1", "filename": "a.txt", "text": "0123456789"}

    def action(chunk_id="c1", offset=0, max_chars=4):
        return {"type": "tool_call", "name": "read_document", "arguments": {
            "chunk_id": chunk_id, "offset": offset, "max_chars": max_chars}}

    def fresh(found=True):
        state = create_initial_state("TLS?", limits)
        if found:
            state["found"]["c1"] = deepcopy(doc)
        state.update(route="read_document", action=action(), stats={"controller_calls": 1})
        return state

    state = fresh()
    before = deepcopy(state)
    update = node(state)
    assert state == before and not state["evidence"]
    assert update["route"] == "controller" and update["action"] is None
    assert update["evidence"]["e1"] == {**doc, "text": "0123", "start": 0, "end": 4}
    assert update["history"][-1]["observation"]["next_offset"] == 4
    assert update["stats"]["tool_successes"] == 1
    assert [event["event"] for event in events] == ["document_read_started", "document_read_completed"]
    state.update(update)
    state.update(route="read_document", action=action(offset=4, max_chars=6000))
    state.update(node(state))
    assert state["evidence"]["e2"]["text"] == "456789"
    assert state["history"][-1]["observation"]["next_offset"] is None
    assert not fresh()["evidence"]
    print("Read / Continuation / State Isolation: PASS")

    state.update(route="read_document", action=action())
    state.update(node(state))
    assert state["stats"]["repeated_calls"] == 1
    assert state["stats"]["tool_executions"] == 2
    assert state["history"][-1]["observation"]["error"] == "repeated_call"
    state.update(route="read_document", action=action(offset=1))
    state.update(node(state))
    assert state["stats"]["tool_errors"] == 1 and len(state["evidence"]) == 2
    assert state["stats"]["tool_requests"] == 4
    state.update(route="read_document", action=action(offset=2))
    assert node(state)["reason"] == "tool_limit"
    print("Duplicate Read / Evidence Budget / Tool Budget: PASS")

    missing = fresh(False)
    unknown = fresh()
    unknown["action"] = action(chunk_id="missing")
    outside = fresh()
    outside["action"] = action(offset=10)
    for invalid_state in (missing, unknown, outside):
        failed = node(invalid_state)
        assert not failed["evidence"] and failed["route"] == "controller"
        assert failed["stats"]["invalid_arguments"] == 1
        assert not failed["history"][-1]["observation"]["ok"]
    for invalid in (action(offset=-1), action(max_chars=6001), action(offset=True)):
        bad = fresh()
        bad["action"] = invalid
        try:
            node(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid read arguments accepted")
        assert not bad["evidence"]
    expired = fresh()
    expired["started"] -= limits.question_timeout + 1
    failed = node(expired)
    assert failed["reason"] == "timeout" and failed["route"] == "end"
    assert not failed["normal_termination"] and not failed["final_ids"]
    print("Invalid Document / Range / Timeout: PASS")
    print("LangGraph Read Document Node Self Test: OK")


def main():
    """자체 테스트 또는 실제 검색 결과를 이용한 문서 읽기 테스트를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question")
    args = parser.parse_args()
    native = load_native_controller()
    if args.self_test:
        self_test(native)
        return 0
    limits = native.Limits()
    backend = native.ModelProcess(ROOT, False, limits.startup_timeout)
    try:
        state = create_initial_state(args.question, limits)
        state.update(controller_node(state, backend, native=native))
        if state["route"] != "search":
            print("Controller did not select search; integration test incomplete.")
            return 1
        state.update(search_node(state, backend, native=native))
        if state["route"] != "controller" or not state["found"]:
            print("Search did not return documents; integration test incomplete.")
            return 1
        # 이 단계에서는 첫 번째 검색 문서를 테스트 코드가 직접 선택한다.
        chunk_id = next(iter(state["found"]))
        state.update(route="read_document", action={"type": "tool_call", "name": "read_document",
                     "arguments": {"chunk_id": chunk_id, "offset": 0, "max_chars": 6000}})
        state.update(read_document_node(state, native=native))
        observation = state["history"][-1].get("observation", {}) if state["history"] else {}
        print(json.dumps({"observation": observation, "cached_documents": len(state["found"]),
                          "evidence_count": len(state["evidence"]),
                          "evidence_chars": sum(len(doc["text"]) for doc in state["evidence"].values()),
                          "route": state["route"], "reason": state["reason"],
                          "stats": state["stats"]}, ensure_ascii=False, indent=2))
        if observation.get("ok") and state["evidence"] and state["route"] == "controller":
            print("LangGraph Read Document Node Integration Test: OK")
            return 0
        return 1
    finally:
        backend.close()


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
