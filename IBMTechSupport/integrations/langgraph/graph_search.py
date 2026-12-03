"""LangGraph Agent의 검색 노드를 구현한다.

Controller가 선택한 검색어, 검색 방식, 문서 수를 기존 V1 검색 엔진에 전달한다.
검색 결과는 공유 상태에 저장하고 미리보기만 Controller에 전달한다.
중복 호출, 도구 실행 예산, 시간 제한 및 요청별 상태 격리를 유지한다.
검색 결과는 실제로 읽은 근거와 구분한다.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from copy import deepcopy

from .graph_controller import controller_node
from .graph_state import (
    ROOT, AgentState, backend_timeout, create_initial_state,
    load_native_controller, remaining_seconds, remaining_tool_calls, stop_update,
)


def emit_progress(on_progress, event, **metadata):
    """관측용 이벤트를 전달하며 관측 실패가 추론에 영향을 주지 않게 한다."""
    if on_progress is not None:
        try:
            on_progress({"event": event, **metadata})
        except Exception:
            pass


def tool_fingerprint(name, arguments):
    """기존 V1과 동일한 정규화 방식으로 중복 호출 식별자를 만든다."""
    canonical = deepcopy(arguments)
    if name == "search":
        canonical["query"] = " ".join(canonical["query"].casefold().split())
    return json.dumps([name, canonical], sort_keys=True)


def search_node(state: AgentState, backend, *, native=None,
                clock=time.monotonic, on_progress=None) -> dict:
    """검색을 실행하고 원본 상태를 변경하지 않은 채 상태 변경값을 반환한다."""
    if state["route"] != "search":
        raise ValueError("Search requires route=search")
    native = native if native is not None else load_native_controller()
    # Controller에서 검증한 행동을 실행 직전 다시 검증한다.
    action = native.validate_action(deepcopy(state["action"]))
    if action["type"] != "tool_call" or action["name"] != "search":
        raise ValueError("Search node requires a search action")
    args = action["arguments"]
    stats = dict(state["stats"])
    seen = list(state["seen"])
    found = deepcopy(state["found"])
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
        fingerprint = tool_fingerprint("search", args)
        if fingerprint in seen:
            bump("repeated_calls")
            observation = {"ok": False, "error": "repeated_call",
                           "detail": "Choose a different call or finish."}
            emit_progress(on_progress, "tool_skipped", step=step,
                          tool="search", reason="repeated_call")
        else:
            seen.append(fingerprint)
            bump("tool_executions")
            emit_progress(on_progress, "search_started", step=step)
            try:
                docs = backend.call("search", args, backend_timeout(state, clock=clock))
                remaining_seconds(state, clock=clock)
                if not isinstance(docs, list):
                    raise ValueError("Search result must be a list")
                items = []
                pending = {}
                for doc in docs:
                    if not isinstance(doc, dict):
                        raise ValueError("Search document must be an object")
                    if any(not isinstance(doc.get(k), str) for k in ("chunk_id", "filename", "text")):
                        raise ValueError("Search document fields must be strings")
                    if not doc["chunk_id"] or not doc["filename"]:
                        raise ValueError("Search document ID and filename are required")
                    chunk = {k: doc[k] for k in ("chunk_id", "filename", "text")}
                    pending[chunk["chunk_id"]] = chunk
                    items.append({"chunk_id": chunk["chunk_id"],
                                  "filename": chunk["filename"],
                                  "preview": chunk["text"][:450],
                                  "characters": len(chunk["text"])})
                found.update(pending)
                observation = {"ok": True, "results": items}
                bump("tool_successes")
                emit_progress(on_progress, "search_completed", step=step, count=len(items))
            except (ValueError, KeyError, native.BackendError) as error:
                bump("tool_errors")
                observation = {"ok": False, "error": type(error).__name__, "detail": str(error)}
                emit_progress(on_progress, "tool_failed", step=step, tool="search")
        history.append({"action": action, "observation": observation})
        return {"found": found, "history": history, "seen": seen, "stats": stats,
                "invalid_streak": 0, "action": None, "route": "controller"}
    except TimeoutError:
        bump("timeouts")
        return stop("timeout")


def create_search_node(backend, *, native=None, clock=time.monotonic, on_progress=None):
    """StateGraph에 등록할 단일 State 인자 검색 노드를 생성한다."""
    def node(state: AgentState) -> dict:
        return search_node(state, backend, native=native, clock=clock, on_progress=on_progress)
    return node


def self_test(native=None):
    """검색 성공, 중복 차단, 오류 처리, 시간 제한과 상태 격리를 검증한다."""
    from unittest.mock import Mock

    native = native if native is not None else load_native_controller()
    backend = Mock()
    events = []
    limits = native.Limits(max_tool_calls=2)
    node = create_search_node(backend, native=native, on_progress=events.append)
    action = {"type": "tool_call", "name": "search", "arguments": {
        "query": "TLS 1.2", "strategy": "hybrid", "top_k": 1}}

    def fresh():
        state = create_initial_state("TLS?", limits)
        state.update(route="search", action=deepcopy(action), stats={"controller_calls": 1})
        return state

    doc = {"chunk_id": "c1", "filename": "a.txt", "text": "x" * 600}
    backend.call.return_value = [doc]
    state = fresh()
    before = deepcopy(state)
    update = node(state)
    assert state == before
    assert update["route"] == "controller" and update["action"] is None
    assert update["found"] == {"c1": doc} and not state["evidence"]
    preview = update["history"][-1]["observation"]["results"][0]
    assert len(preview["preview"]) == 450 and preview["characters"] == 600
    assert "text" not in preview
    assert update["stats"]["tool_executions"] == update["stats"]["tool_successes"] == 1
    assert backend.call.call_args.args[:2] == ("search", action["arguments"])
    assert 0 < backend.call.call_args.args[2] <= limits.call_timeout
    assert [event["event"] for event in events] == ["search_started", "search_completed"]
    print("Search / Preview / State Isolation: PASS")

    state.update(update)
    duplicate = deepcopy(action)
    duplicate["arguments"]["query"] = "  tls   1.2  "
    state.update(route="search", action=duplicate)
    calls = backend.call.call_count
    state.update(node(state))
    assert backend.call.call_count == calls
    assert state["stats"]["repeated_calls"] == 1 and state["stats"]["tool_requests"] == 2
    assert state["history"][-1]["observation"]["error"] == "repeated_call"
    state.update(route="search", action=deepcopy(action))
    assert node(state)["reason"] == "tool_limit"
    assert backend.call.call_count == calls
    print("Duplicate Search / Tool Budget: PASS")

    backend.call.return_value = [doc, {"chunk_id": "bad"}]
    failed = node(fresh())
    assert failed["route"] == "controller" and not failed["found"]
    assert failed["stats"]["tool_errors"] == 1
    backend.call.side_effect = native.BackendError("test")
    failed = node(fresh())
    assert failed["route"] == "controller" and not failed["history"][-1]["observation"]["ok"]
    backend.call.side_effect = TimeoutError("test")
    failed = node(fresh())
    assert failed["reason"] == "timeout" and failed["route"] == "end"
    assert not failed["normal_termination"] and not failed["final_ids"]
    expired = fresh()
    expired["started"] -= limits.question_timeout + 1
    calls = backend.call.call_count
    assert node(expired)["reason"] == "timeout" and backend.call.call_count == calls
    print("Tool Error / Timeout: PASS")
    print("LangGraph Search Node Self Test: OK")


def main():
    """자체 테스트 또는 실제 Controller와 검색 엔진의 연동을 실행한다."""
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
            print(json.dumps({"route": state["route"], "reason": state["reason"],
                              "tool_executed": False}, ensure_ascii=False, indent=2))
            print("Controller did not select search; integration test incomplete.")
            return 1
        state.update(search_node(state, backend, native=native))
        observation = state["history"][-1].get("observation", {}) if state["history"] else {}
        print(json.dumps({"observation": observation, "cached_documents": len(state["found"]),
                          "evidence_count": len(state["evidence"]), "route": state["route"],
                          "reason": state["reason"], "stats": state["stats"]}, ensure_ascii=False, indent=2))
        if observation.get("ok") and state["found"] and state["route"] == "controller":
            print("LangGraph Search Node Integration Test: OK")
            return 0
        return 1
    finally:
        backend.close()


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
