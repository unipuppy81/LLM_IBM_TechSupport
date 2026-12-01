"use strict";
const NLI_THRESHOLD=0.0003734179772436619, APP_THRESHOLD=0.29709747433662415;
const ABSTAIN="INSUFFICIENT_INFORMATION";
const versionNames={v1:"V1 · 기존 Agent Harness",v2:"V2 · RAG C1 + QLoRA"};
class SSEParser {
  constructor(onEvent) { this.onEvent=onEvent; this.buffer=""; this.kind="message"; this.data=[]; }
  feed(chunk) {
    this.buffer+=chunk; let i;
    while ((i=this.buffer.indexOf("\n"))!==-1) {
      const line=this.buffer.slice(0,i).replace(/\r$/,""); this.buffer=this.buffer.slice(i+1);
      if (!line) { if(this.data.length) this.onEvent(this.kind,JSON.parse(this.data.join("\n"))); this.kind="message"; this.data=[]; }
      else if (!line.startsWith(":")) {
        const colon=line.indexOf(":"), field=colon<0?line:line.slice(0,colon), value=colon<0?"":line.slice(colon+1).replace(/^ /,"");
        if(field==="event") this.kind=value; if(field==="data") this.data.push(value);
      }
    }
  }
  finish(){if(this.buffer.length||this.data.length)throw new Error("불완전한 SSE 이벤트입니다.");}
}
function validScore(v,threshold){return typeof v==="number"&&Number.isFinite(v)&&v>=threshold&&v<=1;}
class StreamState {
  constructor(version){if(!Object.hasOwn(versionNames,version))throw new Error("잘못된 모델 버전");this.version=version;this.id=null;this.seq=0;this.verified=false;this.terminal=false;}
  accept(kind,d){
    if(this.terminal)throw new Error("종료 이벤트 이후 추가 이벤트가 수신됐습니다.");
    if(!d||d.version!==this.version||typeof d.request_id!=="string"||!d.request_id||d.seq!==this.seq+1||(this.id!==null&&d.request_id!==this.id))throw new Error("SSE 버전, 요청 ID 또는 순서 불일치");
    this.id=d.request_id;this.seq=d.seq;
    if(kind==="verification_started")this.verified=false;
    if(kind==="verification_completed")this.verified=d.passed===true;
    if(kind==="final"){
      if(d.http_status!==200||d.normal_termination!==true)throw new Error("잘못된 최종 응답입니다.");
      if(d.reason==="answered"){
        const verified=this.version==="v1"?this.verified:validScore(d.stats?.grounding,NLI_THRESHOLD)&&validScore(d.stats?.applicability_yes,APP_THRESHOLD);
        if(!verified||typeof d.answer!=="string"||!d.answer.trim()||d.answer===ABSTAIN||!Array.isArray(d.sources)||!d.sources.length||!d.sources.every(s=>s&&typeof s.filename==="string"&&typeof s.chunk_id==="string"))throw new Error("검증 완료 또는 출처가 확인되지 않은 답변입니다.");
      }else if(d.reason!=="model_refused"||d.answer!==ABSTAIN||!Array.isArray(d.sources)||d.sources.length)throw new Error("잘못된 거부 응답입니다.");
      this.terminal=true;
    }else if(kind==="error")this.terminal=true;
  }
}
const errors={queue_full:"대기열이 가득 찼습니다.",queue_timeout:"대기 시간이 초과됐습니다.",timeout:"추론 시간이 초과됐습니다.",worker_unavailable:"모델 Worker를 사용할 수 없습니다.",worker_recovering:"모델 Worker 복구 중입니다.",invalid_action_limit:"Agent가 유효한 행동을 결정하지 못했습니다.",step_limit:"Agent 실행 단계 한도를 초과했습니다.",internal_error:"서버 내부 오류가 발생했습니다.",empty_question:"질문을 입력하세요."};
const labels={queued:"대기열 등록",started:"추론 시작 (모델 로딩 포함 가능)",planning:"다음 행동 판단",search_started:"문서 검색 중",search_completed:"검색 완료",document_read_started:"근거 문서 조회 중",document_read_completed:"문서 조회 완료",verification_started:"답변 근거 검증 중",verification_completed:"검증 완료",tool_skipped:"중복 도구 호출 차단",tool_failed:"도구 실행 실패"};
function errorMessage(d,status){const reason=typeof d?.reason==="string"?d.reason:"";return `${Object.hasOwn(errors,reason)?errors[reason]:"요청을 처리하지 못했습니다."} (${reason||"HTTP "+status})`;}
function init(){
  const form=document.getElementById("ask-form"),input=document.getElementById("question"),send=document.getElementById("send"),conversation=document.getElementById("conversation"),health=document.getElementById("health"),select=document.getElementById("version");
  let busy=false,modelsReady=false,loading=false;
  function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;}
  function controls(){send.disabled=busy||!modelsReady;select.disabled=busy||!modelsReady;input.disabled=busy;}
  async function loadModels(){
    if(loading||modelsReady)return;loading=true;
    try{const r=await fetch("/models",{cache:"no-store",signal:AbortSignal.timeout(5000)});const d=await r.json();if(!r.ok||!d.models||!Object.hasOwn(versionNames,d.default)||!Object.hasOwn(d.models,d.default))throw new Error("모델 목록 오류");
      const options=Object.keys(versionNames).filter(v=>Object.hasOwn(d.models,v)).map(v=>{const o=el("option",null,versionNames[v]);o.value=v;return o;});select.replaceChildren(...options);select.value=d.default;modelsReady=true;
    }catch{select.replaceChildren(el("option",null,"모델 목록 연결 실패 · 재시도 중"));}finally{loading=false;controls();}
  }
  async function checkHealth(){
    try{const r=await fetch("/health",{cache:"no-store",signal:AbortSignal.timeout(5000)});const d=await r.json();health.textContent=r.ok&&d.router_ready?`서버 정상 · ${d.worker_alive&&Object.hasOwn(versionNames,d.active_version)?d.active_version.toUpperCase()+" 활성":"모델 대기"} · 대기 ${d.queue_depth}개`:"서버 사용 불가";}
    catch{health.textContent="서버 연결 불가";}if(!modelsReady)loadModels();
  }
  function makeTurn(question,version){const turn=el("article","turn"),reply=el("section","reply"),status=el("div","status","요청 전송 중"),answer=el("div","answer"),sources=el("div","sources"),meta=el("div","meta"),details=el("details","progress"),log=el("ol");sources.hidden=true;details.open=true;details.append(el("summary",null,"실행 진행 상태"),log);const title=el("h2");title.append(el("span","version-label",versionNames[version]));reply.append(title,status,answer,sources,meta,details);turn.append(el("div","question",question),reply);conversation.append(turn);turn.scrollIntoView({block:"end",behavior:"smooth"});return{status,answer,sources,meta,details,log};}
  function fail(view,message){view.status.textContent="요청 실패";view.status.className="status error";view.answer.textContent=message;view.sources.hidden=true;}
  function renderFinal(view,d){
    if(d.reason==="model_refused"){view.status.textContent="답변 보류";view.answer.textContent="충분한 근거를 확보하지 못했습니다 (INSUFFICIENT_INFORMATION).";}
    else{view.status.textContent="근거 검증 통과";view.answer.textContent=d.answer;const list=el("ul");for(const source of d.sources)list.append(el("li",null,[source.filename,source.chunk_id,source.evidence_id].filter(Boolean).join(" · ")));view.sources.replaceChildren(el("strong",null,d.version==="v2"?"입력 근거 청크":"출처"),list);view.sources.hidden=false;}
    view.details.open=false;
  }
  form.addEventListener("submit",async e=>{
    e.preventDefault();const question=input.value.trim(),version=select.value;if(busy||!modelsReady||!question||question.length>6000||!Object.hasOwn(versionNames,version))return;
    busy=true;controls();input.value="";const view=makeTurn(question,version),state=new StreamState(version);let reader,terminal;
    try{
      const r=await fetch("/ask/stream",{method:"POST",headers:{"Content-Type":"application/json","Accept":"text/event-stream"},body:JSON.stringify({question,version})});
      if(!r.ok){const d=await r.json().catch(()=>({}));fail(view,errorMessage(d,r.status));return;}
      if(!(r.headers.get("content-type")||"").startsWith("text/event-stream")||!r.body)throw new Error("SSE 응답을 받지 못했습니다.");
      const parser=new SSEParser((kind,d)=>{state.accept(kind,d);view.meta.textContent=`요청 ID: ${state.id}`;if(kind==="final"||kind==="error"){terminal={kind,d};return;}let label=Object.hasOwn(labels,kind)?labels[kind]:kind;if(kind==="queued"&&Number.isFinite(d.queue_depth))label+=` (대기열 ${d.queue_depth}개)`;if(kind==="verification_completed")label+=d.passed===true?" · 통과":" · 실패";view.status.textContent=label;view.log.append(el("li",null,`${d.seq}. ${label}`));});
      reader=r.body.getReader();const decoder=new TextDecoder();while(true){const {done,value}=await reader.read();if(done){parser.feed(decoder.decode());parser.finish();break;}parser.feed(decoder.decode(value,{stream:true}));}
      if(!terminal)throw new Error("최종 이벤트 없이 연결이 종료됐습니다.");const {kind,d}=terminal;if(kind==="error")fail(view,errorMessage(d,d.http_status));else renderFinal(view,d);
      const timing=["queue_seconds","execution_seconds"].map(k=>Number.isFinite(d[k])?d[k].toFixed(3)+"초":"–");view.meta.textContent=`요청 ID: ${state.id} · 대기 ${timing[0]} · 실행 ${timing[1]}`;
    }catch(err){fail(view,err instanceof TypeError?"서버 연결이 끊겼거나 요청에 실패했습니다.":err.message);}
    finally{if(reader){try{await reader.cancel();}catch{}reader.releaseLock();}busy=false;controls();input.focus();checkHealth();}
  });
  controls();checkHealth();setInterval(checkHealth,5000);
}
if(typeof module!=="undefined"&&module.exports)module.exports={SSEParser,StreamState,NLI_THRESHOLD,APP_THRESHOLD,ABSTAIN};
if(typeof document!=="undefined")init();
