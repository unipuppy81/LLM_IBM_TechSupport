"use strict";
const NLI_THRESHOLD=0.0003734179772436619, APP_THRESHOLD=0.29709747433662415;
const ABSTAIN="INSUFFICIENT_INFORMATION";
const versionNames={v1:"Tool Calling Agent",v2:"QLoRA RAG","v1-lang":"Tool Calling Agent (Lang)","v1-mcp":"Tool Calling Agent (MCP)","v2-lang":"QLoRA RAG (Lang)"};
const historyNames={...versionNames,"v1-langchain":"Tool Calling Agent (LangChain)","v1-langgraph":"Tool Calling Agent (LangGraph)","v2-langchain":"QLoRA RAG (LangChain)"};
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
// Automatic routing and conversation memory UI
const GENERAL="general", IBM_SUPPORT="ibm_support";
const GENERAL_NAME="Qwen2.5-1.5B-Instruct (일반 대화)";
const MAX_HISTORY_MESSAGES=8, MAX_HISTORY_CHARS=12000;
function validClassification(scores){
  return !!scores&&typeof scores==="object"&&!Array.isArray(scores)&&
    validScore(scores.general_score,0)&&validScore(scores.ibm_score,0)&&
    Math.abs(scores.general_score+scores.ibm_score-1)<=1e-5;
}
function routeName(turn){
  return turn.route===GENERAL?GENERAL_NAME:historyNames[turn.version];
}
function buildRequestHistory(chat){
  // 현재 대화의 완료된 쌍만 전달한다. 기술지원 거부의 주제는 유지하되
  // 미해결 재작성과 오류·처리 중인 답변은 다음 요청에 포함하지 않는다.
  const result=[];
  let size=0;
  for(let i=(chat?.turns?.length||0)-1;i>=0&&result.length<MAX_HISTORY_MESSAGES;i--){
    const t=chat.turns[i];
    if(!t||!["answered","refused"].includes(t.phase))continue;
    const route=t.route??IBM_SUPPORT;
    if(route!==GENERAL&&route!==IBM_SUPPORT)continue;
    const question=route===IBM_SUPPORT
      ?(Object.hasOwn(t,"technicalQuestion")?t.technicalQuestion:t.question):t.question;
    const answer=t.phase==="refused"?ABSTAIN:t.answer;
    if(typeof question!=="string"||!question.trim()||typeof answer!=="string"||!answer.trim())continue;
    if(route===GENERAL&&(t.phase!=="answered"||answer===ABSTAIN))continue;
    if(t.phase==="answered"&&answer===ABSTAIN)continue;
    const pairSize=question.length+answer.length;
    if(size+pairSize>MAX_HISTORY_CHARS)break;
    size+=pairSize;
    result.unshift({role:"user",content:question},{role:"assistant",content:answer});
  }
  return result;
}
class StreamState {
  constructor(version){
    if(!Object.hasOwn(versionNames,version))throw new Error("잘못된 모델 버전");
    this.version=version;this.id=null;this.seq=0;this.verified=false;this.terminal=false;
    this.route=null;this.classification=null;this.technicalProgress=false;
  }
  accept(kind,d){
    if(this.terminal)throw new Error("종료 이벤트 이후 추가 이벤트가 수신됐습니다.");
    if(!d||d.version!==this.version||typeof d.request_id!=="string"||!d.request_id||d.seq!==this.seq+1||(this.id!==null&&d.request_id!==this.id))throw new Error("SSE 버전, 요청 ID 또는 순서 불일치");
    this.id=d.request_id;this.seq=d.seq;
    if(kind==="route_selected"){
      if(this.route!==null||![GENERAL,IBM_SUPPORT].includes(d.route)||!validClassification(d))throw new Error("잘못된 자동 분기 이벤트입니다.");
      if(d.route===GENERAL&&this.technicalProgress)throw new Error("일반 대화에 기술지원 실행 이벤트가 포함됐습니다.");
      this.route=d.route;this.classification={general_score:d.general_score,ibm_score:d.ibm_score};
    }
    if(["planning","search_started","search_completed","document_read_started","document_read_completed","verification_started","verification_completed","tool_skipped","tool_failed","question_rewritten","context_unresolved"].includes(kind)){
      if(this.route===GENERAL)throw new Error("일반 대화에 기술지원 실행 이벤트가 포함됐습니다.");
      this.technicalProgress=true;
    }
    if(kind==="verification_started")this.verified=false;
    if(kind==="verification_completed")this.verified=d.passed===true;
    if(kind==="final"){
      if(d.http_status!==200||d.normal_termination!==true||![GENERAL,IBM_SUPPORT].includes(d.route)||!validClassification(d.classification))throw new Error("잘못된 최종 응답입니다.");
      if(this.route!==null&&(this.route!==d.route||Math.abs(this.classification.general_score-d.classification.general_score)>1e-5||Math.abs(this.classification.ibm_score-d.classification.ibm_score)>1e-5))throw new Error("최종 응답의 분기 정보가 일치하지 않습니다.");
      if(d.route===GENERAL){
        // 일반 답변은 명시적인 일반 대화 분기 이벤트가 있어야 한다.
        // 기술지원 답변에 대한 기존 근거 검증을 우회할 수 없다.
        if(this.route!==GENERAL||this.technicalProgress||d.reason!=="answered"||typeof d.answer!=="string"||!d.answer.trim()||d.answer.trim()===ABSTAIN||!Array.isArray(d.sources)||d.sources.length||!d.stats||typeof d.stats!=="object"||Array.isArray(d.stats)||Object.keys(d.stats).length||d.technical_question!==null)throw new Error("잘못된 일반 대화 응답입니다.");
      }else if(d.reason==="answered"){
        const verified=(this.version==="v1"||this.version==="v1-lang"||this.version==="v1-mcp")?this.verified:validScore(d.stats?.grounding,NLI_THRESHOLD)&&validScore(d.stats?.applicability_yes,APP_THRESHOLD);
        if(!verified||typeof d.answer!=="string"||!d.answer.trim()||d.answer.trim()===ABSTAIN||typeof d.technical_question!=="string"||!d.technical_question.trim()||d.technical_question.length>6000||!Array.isArray(d.sources)||!d.sources.length||!d.sources.every(s=>s&&typeof s.filename==="string"&&s.filename&&typeof s.chunk_id==="string"&&s.chunk_id))throw new Error("검증 완료 또는 출처가 확인되지 않은 답변입니다.");
      }else if(d.reason!=="model_refused"||d.answer!==ABSTAIN||!Array.isArray(d.sources)||d.sources.length||(d.technical_question!==null&&(typeof d.technical_question!=="string"||!d.technical_question.trim()||d.technical_question.length>6000)))throw new Error("잘못된 거부 응답입니다.");
      this.route=d.route;this.terminal=true;
    }else if(kind==="error")this.terminal=true;
  }
}
const errors={queue_full:"대기열이 가득 찼습니다.",queue_timeout:"대기 시간이 초과됐습니다.",timeout:"추론 시간이 초과됐습니다.",worker_unavailable:"모델 Worker를 사용할 수 없습니다.",worker_recovering:"모델 Worker 복구 중입니다.",invalid_action_limit:"Agent가 유효한 행동을 결정하지 못했습니다.",step_limit:"Agent 실행 단계 한도를 초과했습니다.",internal_error:"서버 내부 오류가 발생했습니다.",empty_question:"질문을 입력하세요."};
const labels={classification_started:"질문 분류 및 일반 답변 처리 중",route_selected:"실행 경로 선택",question_rewritten:"후속 질문 재작성 완료",context_unresolved:"이전 질문의 맥락 확인 실패",queued:"대기열 등록",started:"추론 시작 (모델 로딩 포함 가능)",planning:"다음 행동 판단",search_started:"문서 검색 중",search_completed:"검색 완료",document_read_started:"근거 문서 조회 중",document_read_completed:"문서 조회 완료",verification_started:"답변 근거 검증 중",verification_completed:"검증 완료",tool_skipped:"중복 도구 호출 차단",tool_failed:"도구 실행 실패"};
function errorMessage(d,status){const reason=typeof d?.reason==="string"?d.reason:"";return `${Object.hasOwn(errors,reason)?errors[reason]:"요청을 처리하지 못했습니다."} (${reason||"HTTP "+status})`;}
// 대화 기록은 브라우저에 저장하며 현재 대화의 제한된 기록만 API에 전달한다.
const HISTORY_KEY="ibm-techsupport.history.v1";
// Chat navigation and progress numbering
function progressLabel(value) {
    return value.replace(/^(?:\d+\.\s+)+/, "");
}
function selectConversation(store, id = null) {
    if (id !== null && !store.chats.some(c => c.id === id)) return false;
    store.active = id;
    return true;
}
function deleteConversation(store, id) {
    if (!store.chats.some(c => c.id === id)) return false;
    store.chats = store.chats.filter(c => c.id !== id);
    if (store.active === id) store.active = null;
    return true;
}
function restoreHistory(raw){
  const data=JSON.parse(raw);
  if(!data||data.schema!==1||!Array.isArray(data.chats))throw new Error("Invalid history schema");
  const chats=data.chats.filter(c=>c&&typeof c.id==="string"&&typeof c.title==="string"&&Array.isArray(c.turns)).map(c=>({
    id:c.id,title:c.title,turns:c.turns.filter(t=>t&&typeof t.question==="string"&&Object.hasOwn(historyNames,t.version)).map(t=>({
      question:t.question,version:t.version,
      route:t.route===GENERAL?GENERAL:IBM_SUPPORT,
      technicalQuestion:t.route===GENERAL?null:Object.hasOwn(t,"technicalQuestion")
        ?(typeof t.technicalQuestion==="string"&&t.technicalQuestion.trim()?t.technicalQuestion:null):t.question,
      status:t.phase==="pending"?"연결 종료":typeof t.status==="string"?t.status:"",
      answer:t.phase==="pending"?"페이지가 닫혀 요청 결과를 확인하지 못했습니다.":typeof t.answer==="string"?t.answer:"",
      meta:typeof t.meta==="string"?t.meta:"",
      phase:["answered","refused","error"].includes(t.phase)?t.phase:"error",
      logs:Array.isArray(t.logs)?t.logs.filter(x=>typeof x==="string").map(progressLabel):[],
      sources:t.phase==="answered"&&Array.isArray(t.sources)?t.sources.filter(x=>typeof x==="string"):[]
    }))
  }));
  return {schema:1,chats,active:chats.some(c=>c.id===data.active)?data.active:null};
}
// Render only final, accepted answer text. Do not enable model-supplied HTML,
// links, automatic linking or images. Missing vendor assets degrade to text.
function createAnswerRenderer(factory){
  if(typeof factory!=="function")return null;
  const md=new factory({html:false,linkify:false,typographer:false,breaks:true});
  md.disable(["image","link","autolink"]);
  return text=>md.render(text);
}
function init(){
  const renderMarkdown=createAnswerRenderer(globalThis.markdownit);
  const $=id=>document.getElementById(id),form=$("ask-form"),input=$("question"),send=$("send"),conversation=$("conversation"),health=$("health"),select=$("version"),history=$("history"),scroll=$("scroll-area"),workspace=document.querySelector(".workspace"),newChat=$("new-chat"),warning=$("storage-warning");
  let store={schema:1,chats:[],active:null},busy=false,modelsReady=false,loading=false,storageOK=true;
  const views=new WeakMap();
  const hint=$("hint"), idleHint=hint.textContent;
  function storageError(){warning.hidden=false;warning.textContent="대화 저장소를 사용할 수 없습니다. 현재 페이지에만 기록됩니다.";}
  try{const raw=localStorage.getItem(HISTORY_KEY);if(raw)store=restoreHistory(raw);}catch{storageOK=false;storageError();}
  function save(){if(!storageOK)return;try{localStorage.setItem(HISTORY_KEY,JSON.stringify(store));warning.hidden=true;}catch{storageError();}}
  function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;}
  const active=()=>store.chats.find(c=>c.id===store.active);
  function sidebar(open){workspace.classList.toggle("sidebar-closed",!open);$("open-sidebar").setAttribute("aria-expanded",String(open));$("open-sidebar").setAttribute("aria-label",open?"사이드바 닫기":"사이드바 열기");$("scrim").hidden=!open;}
  const mobile=window.matchMedia("(max-width:760px)");sidebar(!mobile.matches);
  mobile.addEventListener("change",e=>sidebar(!e.matches));
  $("open-sidebar").addEventListener("click",()=>sidebar(workspace.classList.contains("sidebar-closed")));
  $("close-sidebar").addEventListener("click",()=>{sidebar(false);$("open-sidebar").focus();});
  $("scrim").addEventListener("click",()=>{sidebar(false);$("open-sidebar").focus();});
  document.addEventListener("keydown",e=>{if(e.key==="Escape"&&mobile.matches&&!workspace.classList.contains("sidebar-closed")){sidebar(false);$("open-sidebar").focus();}});
  function controls(){
    send.disabled=busy||!modelsReady||!input.value.trim();
    select.disabled=!modelsReady;
    input.disabled=false;
    newChat.disabled=false;
    for(const b of history.querySelectorAll("button"))b.disabled=false;
    hint.textContent=busy?"요청 처리 중입니다. 대화 이동은 가능하며 새 질문 전송은 완료 후 가능합니다.":idleHint;
  }
  function bottom(){scroll.scrollTop=scroll.scrollHeight;}
  function nearBottom(){return scroll.scrollHeight-scroll.scrollTop-scroll.clientHeight<120;}
  function renderHistory(){history.replaceChildren();if(!store.chats.length)history.append(el("p","empty-history","저장된 대화가 없습니다."));for(const c of store.chats){const row=el("div","history-row"+(c.id===store.active?" active":"")),open=el("button","history-open",c.title),del=el("button","history-delete","×");open.type=del.type="button";open.title=c.title;open.setAttribute("aria-current",c.id===store.active?"true":"false");del.setAttribute("aria-label",`${c.title} 대화 삭제`);open.addEventListener("click",()=>navigate(c.id));del.title="대화 삭제";del.addEventListener("click",()=>{
      const pending=c.turns.some(t=>t.phase==="pending");
      const message=pending?"처리 중인 대화를 삭제하시겠습니까? 요청은 계속 실행되지만 결과는 기록에 저장되지 않습니다.":"이 대화를 삭제하시겠습니까?";
      if(!window.confirm(message))return;
      const wasActive=store.active===c.id;
      if(!deleteConversation(store,c.id))return;
      if(wasActive)input.value="";
      save();render();
      if(wasActive)input.focus();
    });row.append(open,del);history.append(row);}controls();}
  function makeView(t){const turn=el("article","turn"),reply=el("section","reply"),status=el("div","status"),answer=el("div","answer"),sources=el("details","sources"),meta=el("div","meta"),details=el("details","progress"),log=el("ol"),heading=el("h2",null,routeName(t));details.append(el("summary",null,"실행 과정"),log);reply.append(heading,status,details,answer,sources,meta);turn.append(el("div","question",t.question),reply);conversation.append(turn);details.open=t.phase==="pending";const view={status,answer,sources,meta,details,log,heading};views.set(t,view);paint(view,t);return view;}
  function paint(v,t){v.heading.textContent=routeName(t);v.status.textContent=t.status;v.status.className="status"+(t.phase==="error"?" error":t.phase==="answered"&&t.route!==GENERAL?" verified":"");if(v.answer.dataset.phase!==t.phase||v.answer.dataset.rendered!==t.answer){
      v.answer.dataset.phase=t.phase;v.answer.dataset.rendered=t.answer;
      v.answer.classList.toggle("markdown",t.phase==="answered"&&!!renderMarkdown);
      if(t.phase==="answered"&&renderMarkdown){try{v.answer.innerHTML=renderMarkdown(t.answer);}catch{v.answer.textContent=t.answer;v.answer.classList.remove("markdown");}}
      else v.answer.textContent=t.answer;
    }v.meta.textContent=t.meta;v.log.replaceChildren(...t.logs.map(x=>el("li",null,progressLabel(x))));v.details.hidden=!t.logs.length&&t.phase!=="pending";v.sources.hidden=!t.sources.length;v.sources.replaceChildren();if(t.sources.length){v.sources.append(el("summary",null,`출처 ${t.sources.length}개${(t.version==="v2"||t.version==="v2-lang"||t.version==="v2-langchain")?" · 입력 근거 청크":""}`));const list=el("ul");for(const s of t.sources)list.append(el("li",null,s));v.sources.append(list);}}
  function render(){conversation.replaceChildren();const c=active();$("welcome").hidden=!!c?.turns.length;for(const t of c?.turns||[])makeView(t);renderHistory();bottom();}
  function navigate(id=null){
    if(!selectConversation(store,id))return;
    input.value="";
    save();render();
    if(mobile.matches)sidebar(false);
    input.focus();
  }
  newChat.addEventListener("click",()=>navigate());
  input.addEventListener("input",controls);input.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){e.preventDefault();if(!send.disabled)form.requestSubmit();}});
  async function loadModels(){if(loading||modelsReady)return;loading=true;try{const r=await fetch("/models",{cache:"no-store",signal:AbortSignal.timeout(5000)}),d=await r.json();if(!r.ok||!d.models||!Object.hasOwn(versionNames,d.default)||!Object.hasOwn(d.models,d.default))throw new Error("모델 목록 오류");const options=Object.keys(versionNames).filter(v=>Object.hasOwn(d.models,v)).map(v=>{const o=el("option",null,versionNames[v]);o.value=v;return o;});select.replaceChildren(...options);select.value=d.default;modelsReady=true;}catch{select.replaceChildren(el("option",null,"모델 연결 실패 · 재시도 중"));}finally{loading=false;controls();}}
  async function checkHealth(){try{const r=await fetch("/health",{cache:"no-store",signal:AbortSignal.timeout(5000)}),d=await r.json();health.textContent=r.ok&&d.router_ready?`서버 정상 · ${d.worker_alive&&Object.hasOwn(versionNames,d.active_version)?versionNames[d.active_version]+" 활성":"GPU 대기"} · 일반 대화 ${d.general_worker_alive?"활성":"대기"} · 대기 ${d.queue_depth}개`:"서버 사용 불가";}catch{health.textContent="서버 연결 불가";}if(!modelsReady)loadModels();}
  form.addEventListener("submit",async e=>{
    e.preventDefault();const question=input.value.trim(),version=select.value;if(busy||!modelsReady||!question||question.length>6000||!Object.hasOwn(versionNames,version))return;
    busy=true;controls();input.value="";let c=active();if(!c){c={id:crypto.randomUUID(),title:question.replace(/\s+/g," ").slice(0,64),turns:[]};store.chats.unshift(c);store.active=c.id;}else{store.chats=store.chats.filter(x=>x.id!==c.id);store.chats.unshift(c);}
    const requestHistory=buildRequestHistory(c);
    const t={question,version,route:null,technicalQuestion:null,status:"요청 전송 중",phase:"pending",answer:"",meta:"",logs:[],sources:[]};c.turns.push(t);save();$("welcome").hidden=true;makeView(t);renderHistory();bottom();const state=new StreamState(version);let reader,terminal;
    function update(){
      // 대화를 이동했거나 삭제했다면 현재 화면에 이전 응답을 표시하지 않는다.
      if(store.active!==c.id || !store.chats.includes(c))return;
      const view=views.get(t);
      if(!view)return;
      const follow=nearBottom();paint(view,t);if(follow)bottom();
    }
    function fail(message){t.status="요청 실패";t.phase="error";t.answer=message;t.sources=[];}
    try{
      const r=await fetch("/ask/stream",{method:"POST",headers:{"Content-Type":"application/json","Accept":"text/event-stream"},body:JSON.stringify({question,version,history:requestHistory})});
      if(!r.ok){const d=await r.json().catch(()=>({}));fail(errorMessage(d,r.status));return;}
      if(!(r.headers.get("content-type")||"").startsWith("text/event-stream")||!r.body)throw new Error("SSE 응답을 받지 못했습니다.");
      const parser=new SSEParser((kind,d)=>{state.accept(kind,d);t.meta=`요청 ID: ${state.id}`;if(kind==="final"||kind==="error"){terminal={kind,d};return;}let label=Object.hasOwn(labels,kind)?labels[kind]:kind;if(kind==="queued"&&Number.isFinite(d.queue_depth))label+=` (대기열 ${d.queue_depth}개)`;if(kind==="route_selected"){t.route=state.route;label=t.route===GENERAL?"일반 대화 · 원본 Qwen":"IBM 기술지원 · "+versionNames[version];}if(kind==="verification_completed")label+=d.passed===true?" · 통과":" · 실패";t.status=label;t.logs.push(label);update();});
      reader=r.body.getReader();const decoder=new TextDecoder();while(true){const {done,value}=await reader.read();if(done){parser.feed(decoder.decode());parser.finish();break;}parser.feed(decoder.decode(value,{stream:true}));}
      if(!terminal)throw new Error("최종 이벤트 없이 연결이 종료됐습니다.");const {kind,d}=terminal;
      if(kind==="error")fail(errorMessage(d,d.http_status));else{
        t.route=d.route;t.technicalQuestion=d.technical_question;
        if(d.reason==="model_refused"){
          t.phase="refused";t.status="답변 보류";
          t.answer=d.stats?.context_unresolved?"어떤 제품이나 문제에 관한 질문인지 조금 더 구체적으로 입력해 주세요.":"충분한 근거를 확보하지 못했습니다 (INSUFFICIENT_INFORMATION).";
        }else{
          t.phase="answered";t.status=t.route===GENERAL?"일반 답변 완료":"근거 검증 통과";
          t.answer=d.answer;t.sources=d.sources.map(s=>[s.filename,s.chunk_id,s.evidence_id].filter(Boolean).join(" · "));
        }
      }
      const timing=["queue_seconds","execution_seconds"].map(k=>Number.isFinite(d[k])?d[k].toFixed(3)+"초":"–");t.meta=`요청 ID: ${state.id} · 대기 ${timing[0]} · 실행 ${timing[1]}`;
      if(t.phase!=="error"&&t.technicalQuestion&&t.technicalQuestion!==question)t.meta+=` · 검색 질문: ${t.technicalQuestion}`;
    }catch(err){fail(err instanceof TypeError?"서버 연결이 끊겼거나 요청에 실패했습니다.":err.message);}
    finally{if(reader){try{await reader.cancel();}catch{}reader.releaseLock();}const currentView=views.get(t);
      if(currentView)currentView.details.open=false;
      update();save();busy=false;controls();checkHealth();}
  });
  render();checkHealth();setInterval(checkHealth,5000);
}
if(typeof module!=="undefined"&&module.exports)module.exports={SSEParser,StreamState,NLI_THRESHOLD,APP_THRESHOLD,ABSTAIN,restoreHistory,createAnswerRenderer,progressLabel,selectConversation,deleteConversation,buildRequestHistory,routeName};
if(typeof document!=="undefined")init();
