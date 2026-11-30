"use strict";

// Incremental parser: network chunks need not match lines or SSE events.
class SSEParser {
  constructor(onEvent) { this.onEvent = onEvent; this.buffer = ""; this.kind = "message"; this.data = []; }
  feed(chunk) {
    this.buffer += chunk;
    let i;
    while ((i = this.buffer.indexOf("\n")) !== -1) {
      const line = this.buffer.slice(0, i).replace(/\r$/, "");
      this.buffer = this.buffer.slice(i + 1);
      if (line === "") {
        if (this.data.length) this.onEvent(this.kind, JSON.parse(this.data.join("\n")));
        this.kind = "message"; this.data = [];
      } else if (!line.startsWith(":")) {
        const colon = line.indexOf(":");
        const field = colon < 0 ? line : line.slice(0, colon);
        const value = colon < 0 ? "" : line.slice(colon + 1).replace(/^ /, "");
        if (field === "event") this.kind = value;
        if (field === "data") this.data.push(value);
      }
    }
  }
}

class StreamState {
  constructor() { this.id = null; this.seq = 0; this.verified = false; this.terminal = false; }
  accept(kind, data) {
    if (this.terminal) throw new Error("종료 이벤트 이후 추가 이벤트가 수신됐습니다.");
    if (!data || typeof data.request_id !== "string" || !data.request_id || data.seq !== this.seq + 1 || (this.id !== null && data.request_id !== this.id)) throw new Error("잘못된 SSE 요청 ID 또는 이벤트 순서입니다.");
    this.id = data.request_id; this.seq = data.seq;
    if (kind === "verification_started") this.verified = false;
    if (kind === "verification_completed") this.verified = data.passed === true;
    if (kind === "final") {
      if (data.http_status !== 200 || data.normal_termination !== true) throw new Error("잘못된 최종 응답입니다.");
      if (data.reason === "answered") {
        if (!this.verified || typeof data.answer !== "string" || !data.answer.trim() || !Array.isArray(data.sources) || !data.sources.length) throw new Error("검증 완료 또는 출처가 확인되지 않은 답변입니다.");
      } else if (data.reason !== "model_refused") throw new Error("알 수 없는 최종 응답입니다.");
      this.terminal = true;
    } else if (kind === "error") this.terminal = true;
  }
}

const errors = {queue_full:"대기열이 가득 찼습니다. 잠시 후 다시 시도하세요.",queue_timeout:"대기 시간이 초과됐습니다.",timeout:"추론 시간이 초과됐습니다.",worker_unavailable:"모델 Worker를 사용할 수 없습니다.",worker_recovering:"모델 Worker 복구 중입니다.",invalid_action_limit:"Agent가 유효한 행동을 결정하지 못했습니다.",step_limit:"Agent 실행 단계 한도를 초과했습니다.",internal_error:"서버 내부 오류가 발생했습니다.",empty_question:"질문을 입력하세요."};
function errorMessage(data, status) { const reason = data && typeof data.reason === "string" ? data.reason : ""; return `${Object.hasOwn(errors, reason) ? errors[reason] : "요청을 처리하지 못했습니다."} (${reason || "HTTP " + status})`; }
const labels = {queued:"대기열 등록",started:"추론 시작",planning:"다음 행동 판단",search_started:"문서 검색 중",search_completed:"검색 완료",document_read_started:"근거 문서 조회 중",document_read_completed:"문서 조회 완료",verification_started:"답변 근거 검증 중",verification_completed:"검증 완료",tool_skipped:"중복 도구 호출 차단",tool_failed:"도구 실행 실패"};

function init() {
  const form = document.getElementById("ask-form"), input = document.getElementById("question"), send = document.getElementById("send"), conversation = document.getElementById("conversation"), health = document.getElementById("health");
  let busy = false;
  function el(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; }
  async function checkHealth() {
    try { const response = await fetch("/health", {cache:"no-store", signal:AbortSignal.timeout(5000)}); const d = await response.json(); health.textContent = response.ok && d.worker_alive ? `서버 정상 · 대기 ${d.queue_depth}개${d.optimize_reads ? " · Optimized" : " · Baseline"}` : `서버 ${d.status === "recovering" ? "복구 중" : "사용 불가"}`; }
    catch { health.textContent = "서버 연결 불가"; }
  }
  function makeTurn(question) {
    const turn = el("article","turn"), reply = el("section","reply"), status = el("div","status","요청 전송 중"), answer = el("div","answer"), sources = el("div","sources"), meta = el("div","meta"), details = el("details","progress"), log = el("ol");
    sources.hidden = true; details.open = true; details.append(el("summary",null,"실행 진행 상태"),log);
    reply.append(el("h2",null,"TechSupport Agent"),status,answer,sources,meta,details); turn.append(el("div","question",question),reply); conversation.append(turn); turn.scrollIntoView({block:"end",behavior:"smooth"});
    return {status,answer,sources,meta,details,log};
  }
  function fail(view, message) { view.status.textContent = "요청 실패"; view.status.className = "status error"; view.answer.textContent = message; view.sources.hidden = true; }
  function renderFinal(view,d) {
    if (d.reason === "model_refused") { view.status.textContent = "답변 보류"; view.answer.textContent = "충분한 근거를 확보하지 못했습니다 (INSUFFICIENT_INFORMATION)."; }
    else {
      view.status.textContent = "근거 검증 통과"; view.answer.textContent = d.answer;
      const list = el("ul"); for (const source of d.sources) { list.append(el("li",null,`${source.filename || "문서"} · ${source.chunk_id || ""} · ${source.evidence_id || ""}`)); }
      view.sources.replaceChildren(el("strong",null,"출처"),list); view.sources.hidden = false;
    }
    view.details.open = false;
  }
  form.addEventListener("submit", async e => {
    e.preventDefault(); const question = input.value.trim(); if (busy || !question || question.length > 6000) return;
    busy = true; send.disabled = true; input.disabled = true; input.value = "";
    const view = makeTurn(question), state = new StreamState(); let reader, terminal;
    try {
      const response = await fetch("/ask/stream", {method:"POST",headers:{"Content-Type":"application/json","Accept":"text/event-stream"},body:JSON.stringify({question})});
      if (!response.ok) { const d = await response.json().catch(()=>({})); fail(view,errorMessage(d,response.status)); if (d.request_id) view.meta.textContent = `요청 ID: ${d.request_id}`; return; }
      if (!(response.headers.get("content-type") || "").startsWith("text/event-stream") || !response.body) throw new Error("SSE 응답을 받지 못했습니다.");
      const parser = new SSEParser((kind,d)=> {
        state.accept(kind,d); view.meta.textContent = `요청 ID: ${state.id}`;
        if (kind === "final" || kind === "error") { terminal = {kind,d}; return; }
        let label = Object.hasOwn(labels,kind) ? labels[kind] : kind;
        if (kind === "queued" && Number.isFinite(d.queue_depth)) label += ` (대기열 ${d.queue_depth}개)`;
        if (kind === "verification_completed") label += d.passed === true ? " · 통과" : " · 실패";
        view.status.textContent = label; view.log.append(el("li",null,`${d.seq}. ${label}`));
      });
      reader = response.body.getReader(); const decoder = new TextDecoder();
      while (true) { const {done,value} = await reader.read(); if (done) { parser.feed(decoder.decode()); break; } parser.feed(decoder.decode(value,{stream:true})); }
      if (!terminal) throw new Error("최종 이벤트 없이 연결이 종료됐습니다.");
      const {kind,d} = terminal;
      if (kind === "error") fail(view,errorMessage(d,d.http_status)); else renderFinal(view,d);
      const timing = ["queue_seconds","execution_seconds"].map(k => Number.isFinite(d[k]) ? d[k].toFixed(3)+"초" : "–");
      view.meta.textContent = `요청 ID: ${state.id} · 대기 ${timing[0]} · 실행 ${timing[1]}`;
    } catch (err) { fail(view, err instanceof TypeError ? "서버 연결이 끊겼거나 요청에 실패했습니다." : err.message); }
    finally { if (reader) { try { await reader.cancel(); } catch {} reader.releaseLock(); } busy = false; send.disabled = false; input.disabled = false; input.focus(); checkHealth(); }
  });
  checkHealth(); setInterval(checkHealth,5000);
}
if (typeof module !== "undefined" && module.exports) module.exports = {SSEParser,StreamState,errorMessage};
if (typeof document !== "undefined") init();
