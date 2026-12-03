"""7단계: 일반 대화 자동 분기 및 Conversation Memory를 채팅 UI에 연동한다.

프로젝트 루트에 저장 후 실행한다. 기존 네 가지 서비스와 저장소 키를 유지하며
JS, HTML, JS 회귀 테스트만 수정한다. 적용 전 Node.js로 문법 및 회귀 테스트를
실행하고, 실패하면 기존 파일을 변경하지 않는다.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
AGENT = ROOT / 'IBMTechSupport' / 'scripts' / 'agent'
MARKER = '// Automatic routing and conversation memory UI'

HELPERS = r'''// Automatic routing and conversation memory UI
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
'''

STATE = r'''class StreamState {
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
        const verified=(this.version==="v1"||this.version==="v1-lang")?this.verified:validScore(d.stats?.grounding,NLI_THRESHOLD)&&validScore(d.stats?.applicability_yes,APP_THRESHOLD);
        if(!verified||typeof d.answer!=="string"||!d.answer.trim()||d.answer.trim()===ABSTAIN||typeof d.technical_question!=="string"||!d.technical_question.trim()||d.technical_question.length>6000||!Array.isArray(d.sources)||!d.sources.length||!d.sources.every(s=>s&&typeof s.filename==="string"&&s.filename&&typeof s.chunk_id==="string"&&s.chunk_id))throw new Error("검증 완료 또는 출처가 확인되지 않은 답변입니다.");
      }else if(d.reason!=="model_refused"||d.answer!==ABSTAIN||!Array.isArray(d.sources)||d.sources.length||(d.technical_question!==null&&(typeof d.technical_question!=="string"||!d.technical_question.trim()||d.technical_question.length>6000)))throw new Error("잘못된 거부 응답입니다.");
      this.route=d.route;this.terminal=true;
    }else if(kind==="error")this.terminal=true;
  }
}
'''

TESTS = r'''
// Automatic routing and conversation memory regression tests
{
    const {buildRequestHistory,routeName,restoreHistory} = require('./chat_ui/chat_workspace.js');
    const scores={general_score:.99,ibm_score:.01};
    const general=(v,seq,extra={})=>final(v,seq,{route:'general',classification:scores,technical_question:null,answer:'Hello',sources:[],stats:{},...extra});
    function routed(v){const s=new StreamState(v);s.accept('route_selected',e(v,1,{route:'general',...scores}));return s;}
    test('general answers are accepted for all four selected services',()=>{
        for(const v of ['v1','v1-lang','v2','v2-lang']){const s=routed(v);s.accept('final',general(v,2));assert.equal(s.route,'general');assert.equal(s.terminal,true);}
    });
    test('general final requires explicit selected route',()=>{
        assert.throws(()=>new StreamState('v1').accept('final',general('v1',1)));
    });
    test('general response rejects technical metadata or invalid content',()=>{
        for(const extra of [{sources:[{filename:'a',chunk_id:'c'}]},{stats:{grounding:1}},{stats:null},{stats:[]},{answer:ABSTAIN},{answer:' '},{reason:'model_refused'},{technical_question:'IBM'},{classification:{general_score:1,ibm_score:1}}])assert.throws(()=>routed('v2').accept('final',general('v2',2,extra)));
    });
    test('route changes and duplicate selection are rejected',()=>{
        assert.throws(()=>routed('v2').accept('final',final('v2',2)));
        assert.throws(()=>routed('v2').accept('route_selected',e('v2',2,{route:'general',...scores})));
        const s=new StreamState('v2');s.accept('route_selected',e('v2',1,{route:'ibm_support',general_score:.01,ibm_score:.99}));assert.throws(()=>s.accept('final',general('v2',2)));
    });
    test('general route rejects technical progress',()=>{
        assert.throws(()=>routed('v1').accept('verification_completed',e('v1',2,{passed:true})));
        const s=new StreamState('v1');s.accept('verification_completed',e('v1',1,{passed:true}));assert.throws(()=>s.accept('route_selected',e('v1',2,{route:'general',...scores})));
    });
    test('technical route still requires source and verification',()=>{
        const s=new StreamState('v1');s.accept('route_selected',e('v1',1,{route:'ibm_support',general_score:.01,ibm_score:.99}));assert.throws(()=>s.accept('final',final('v1',2)));
        const t=new StreamState('v2');t.accept('route_selected',e('v2',1,{route:'ibm_support',general_score:.01,ibm_score:.99}));assert.throws(()=>t.accept('final',final('v2',2,{sources:[]})));
    });
    test('unresolved technical context remains a refusal',()=>{
        const s=new StreamState('v2');s.accept('route_selected',e('v2',1,{route:'ibm_support',general_score:.01,ibm_score:.99}));s.accept('context_unresolved',e('v2',2));s.accept('final',final('v2',3,{technical_question:null,answer:ABSTAIN,reason:'model_refused',sources:[],stats:{context_unresolved:true}}));assert.equal(s.terminal,true);
    });
    test('unknown route or invalid classification is rejected',()=>{
        assert.throws(()=>new StreamState('v2').accept('route_selected',e('v2',1,{route:'unknown',...scores})));
        assert.throws(()=>new StreamState('v2').accept('final',final('v2',1,{route:undefined})));
        assert.throws(()=>new StreamState('v2').accept('route_selected',e('v2',1,{route:'general',general_score:.9,ibm_score:.9})));
    });
    test('history uses resolved technical question and actual refusal',()=>{
        const chat={turns:[{question:'그럼 1.9는?',technicalQuestion:'Does StoredIQ support TLS 1.9?',route:'ibm_support',phase:'refused',answer:'답변 보류'},{question:'안녕',route:'general',phase:'answered',answer:'안녕하세요'}]};
        assert.deepEqual(buildRequestHistory(chat),[{role:'user',content:'Does StoredIQ support TLS 1.9?'},{role:'assistant',content:ABSTAIN},{role:'user',content:'안녕'},{role:'assistant',content:'안녕하세요'}]);
    });
    test('history excludes pending, failed and unresolved turns',()=>{
        assert.deepEqual(buildRequestHistory({turns:[{question:'a',phase:'pending',answer:'x'},{question:'b',phase:'error',answer:'x'},{question:'c',phase:'refused',route:'ibm_support',technicalQuestion:null,answer:'x'}]}),[]);
    });
    test('history is limited to latest four complete pairs and character budget',()=>{
        const turns=Array.from({length:6},(_,i)=>({question:'q'+i,answer:'a'+i,phase:'answered',route:'general'}));
        const history=buildRequestHistory({turns});assert.equal(history.length,8);assert.equal(history[0].content,'q2');
        const long={question:'q'.repeat(6000),answer:'a'.repeat(6000),phase:'answered',route:'general'};
        assert.equal(buildRequestHistory({turns:[...turns,long]}).length,2);
        assert.deepEqual(buildRequestHistory({turns:[{...long,answer:'a'.repeat(6001)}]}),[]);
    });
    test('new and other conversation histories are isolated',()=>{
        const a={turns:[{question:'A',answer:'first',phase:'answered',route:'general'}]},b={turns:[{question:'B',answer:'second',phase:'answered',route:'general'}]};
        assert.equal(buildRequestHistory(a)[0].content,'A');assert.equal(buildRequestHistory(b)[0].content,'B');assert.deepEqual(buildRequestHistory(null),[]);
    });
    test('saved route and resolved question survive restoration with legacy records',()=>{
        const raw=JSON.stringify({schema:1,active:'a',chats:[{id:'a',title:'A',turns:[{version:'v2',question:'old',answer:'old answer',phase:'answered'},{version:'v1-lang',question:'hi',answer:'hello',phase:'answered',route:'general',technicalQuestion:null},{version:'v2-lang',question:'1.9?',answer:'refused',phase:'refused',route:'ibm_support',technicalQuestion:'Does StoredIQ support TLS 1.9?'},{version:'v2',question:'what?',phase:'refused',route:'ibm_support',technicalQuestion:null}]}]});
        const c=restoreHistory(raw).chats[0];assert.equal(c.turns[0].technicalQuestion,'old');assert.equal(c.turns[1].route,'general');assert.match(routeName(c.turns[1]),/Qwen2\.5/);assert.equal(c.turns[2].technicalQuestion,'Does StoredIQ support TLS 1.9?');assert.equal(c.turns[3].technicalQuestion,null);assert.equal(buildRequestHistory(c).length,6);
    });
}
'''


def replace_once(source, old, new):
    """기존 코드가 정확히 한 번 일치할 때만 변경한다."""
    if source.count(old) != 1:
        raise ValueError(f'Unexpected source anchor: {old[:180]!r}')
    return source.replace(old, new, 1)


def update_ui(source):
    """기존 대화 이동 및 검증 정책을 유지하면서 자동 분기를 표시한다."""
    if MARKER in source:
        return source
    if '// Chat navigation and progress numbering' not in source:
        raise ValueError('Apply the chat navigation patch first')
    start = source.index('class StreamState {')
    end = source.index('const errors=', start)
    source = source[:start] + HELPERS + STATE + source[end:]
    source = replace_once(source, 'const labels={queued:', 'const labels={classification_started:"질문 분류 및 일반 답변 처리 중",route_selected:"실행 경로 선택",question_rewritten:"후속 질문 재작성 완료",context_unresolved:"이전 질문의 맥락 확인 실패",queued:')
    source = replace_once(source, '// History is client-side only. The server still receives exactly {question, version}.', '// 대화 기록은 브라우저에 저장하며 현재 대화의 제한된 기록만 API에 전달한다.')
    source = replace_once(source, 'question:t.question,version:t.version,\n', '''question:t.question,version:t.version,
      route:t.route===GENERAL?GENERAL:IBM_SUPPORT,
      technicalQuestion:t.route===GENERAL?null:Object.hasOwn(t,"technicalQuestion")
        ?(typeof t.technicalQuestion==="string"&&t.technicalQuestion.trim()?t.technicalQuestion:null):t.question,
''')
    source = replace_once(source, 'heading=el("h2",null,historyNames[t.version])', 'heading=el("h2",null,routeName(t))')
    source = replace_once(source, 'const view={status,answer,sources,meta,details,log};', 'const view={status,answer,sources,meta,details,log,heading};')
    source = replace_once(source, 'function paint(v,t){v.status.textContent=t.status;', 'function paint(v,t){v.heading.textContent=routeName(t);v.status.textContent=t.status;')
    source = replace_once(source, 't.phase==="answered"?" verified":""', 't.phase==="answered"&&t.route!==GENERAL?" verified":""')
    source = replace_once(source, 'versionNames[d.active_version]+" 활성":"모델 대기"} · 대기 ${d.queue_depth}개', 'versionNames[d.active_version]+" 활성":"GPU 대기"} · 일반 대화 ${d.general_worker_alive?"활성":"대기"} · 대기 ${d.queue_depth}개')
    source = replace_once(source, 'const t={question,version,status:"요청 전송 중"', 'const requestHistory=buildRequestHistory(c);\n    const t={question,version,route:null,technicalQuestion:null,status:"요청 전송 중"')
    source = replace_once(source, 'body:JSON.stringify({question,version})', 'body:JSON.stringify({question,version,history:requestHistory})')
    source = replace_once(source, 'if(kind==="verification_completed")label+=d.passed===true?" · 통과":" · 실패";', '''if(kind==="route_selected"){t.route=state.route;label=t.route===GENERAL?"일반 대화 · 원본 Qwen":"IBM 기술지원 · "+versionNames[version];}if(kind==="verification_completed")label+=d.passed===true?" · 통과":" · 실패";''')
    source = replace_once(source, 'if(kind==="error")fail(errorMessage(d,d.http_status));else if(d.reason==="model_refused"){t.phase="refused";t.status="답변 보류";t.answer="충분한 근거를 확보하지 못했습니다 (INSUFFICIENT_INFORMATION).";}else{t.phase="answered";t.status="근거 검증 통과";t.answer=d.answer;t.sources=d.sources.map(s=>[s.filename,s.chunk_id,s.evidence_id].filter(Boolean).join(" · "));}', '''if(kind==="error")fail(errorMessage(d,d.http_status));else{
        t.route=d.route;t.technicalQuestion=d.technical_question;
        if(d.reason==="model_refused"){
          t.phase="refused";t.status="답변 보류";
          t.answer=d.stats?.context_unresolved?"어떤 제품이나 문제에 관한 질문인지 조금 더 구체적으로 입력해 주세요.":"충분한 근거를 확보하지 못했습니다 (INSUFFICIENT_INFORMATION).";
        }else{
          t.phase="answered";t.status=t.route===GENERAL?"일반 답변 완료":"근거 검증 통과";
          t.answer=d.answer;t.sources=d.sources.map(s=>[s.filename,s.chunk_id,s.evidence_id].filter(Boolean).join(" · "));
        }
      }''')
    source = replace_once(source, '· 실행 ${timing[1]}`;', '· 실행 ${timing[1]}`;\n      if(t.phase!=="error"&&t.technicalQuestion&&t.technicalQuestion!==question)t.meta+=` · 검색 질문: ${t.technicalQuestion}`;')
    source = replace_once(source, 'progressLabel,selectConversation,deleteConversation};', 'progressLabel,selectConversation,deleteConversation,buildRequestHistory,routeName};')
    return source


def update_tests(source):
    """기존 기술지원 테스트에 실제 API 메타데이터를 추가하고 신규 테스트를 붙인다."""
    if '// Automatic routing and conversation memory regression tests' in source:
        return source
    source = replace_once(source, "reason:'answered',answer:'TLS 1.2',sources:", "reason:'answered',route:'ibm_support',classification:{general_score:.01,ibm_score:.99},technical_question:'Does StoredIQ support TLS 1.2?',answer:'TLS 1.2',sources:")
    return source.rstrip() + '\n' + TESTS


def update_html(source):
    """사용자에게 자동 분기 및 대화 기록 사용 정책을 표시한다."""
    if '일반 대화와 IBM 기술지원' in source:
        return source
    source = replace_once(source, '<h1>기술지원 질문</h1><p>제품명, 버전, 오류 코드와 실행 환경을 함께 입력하세요.</p>', '<h1>무엇을 도와드릴까요?</h1><p>일반 대화와 IBM 기술지원 질문을 자동으로 구분합니다. 기술지원 질문에는 제품명, 버전, 오류 코드를 입력하세요.</p>')
    source = replace_once(source, 'for="question">기술지원 질문</label>', 'for="question">질문</label>')
    source = replace_once(source, 'placeholder="기술지원 질문을 입력하세요"', 'placeholder="질문을 입력하세요"')
    source = replace_once(source, 'for="version">모델 버전</label>', 'for="version">기술지원 모델</label>')
    source = replace_once(source, '각 질문은 독립적으로 처리됩니다. 대화 내역은 모델에 전달되지 않습니다.', '일반 대화는 원본 Qwen, IBM 기술지원은 선택한 모델로 처리합니다. 현재 대화의 최근 기록을 사용합니다.')
    return source


def main():
    """임시 경로에서 전체 JS 회귀 테스트를 통과한 후 적용한다."""
    paths = {AGENT/'chat_ui'/'chat_workspace.js': update_ui,
             AGENT/'chat_ui'/'chat_workspace.html': update_html,
             AGENT/'test_chat_workspace.cjs': update_tests}
    originals = {path: path.read_bytes() for path in paths}
    updated = {path: func(data.decode('utf-8').replace('\r\n','\n'))
               for path, data in originals.items() for func in (paths[path],)}
    node = shutil.which('node')
    if not node:
        raise RuntimeError('Node.js is required to validate the patch')
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        (temp/'chat_ui').mkdir()
        for path, source in updated.items():
            target = temp/path.relative_to(AGENT)
            target.write_text(source, encoding='utf-8')
            if target.suffix in ('.js','.cjs'):
                subprocess.run([node,'--check',str(target)], check=True)
        subprocess.run([node,'--test',str(temp/'test_chat_workspace.cjs')], check=True)
    written = []
    try:
        for path, source in updated.items():
            old = originals[path]
            if b'\r\n' in old:
                source = source.replace('\n','\r\n')
            data = source.encode('utf-8')
            if data == old:
                print(f'Already updated: {path.relative_to(ROOT)}')
                continue
            written.append(path)
            path.write_bytes(data)
            print(f'Updated: {path.relative_to(ROOT)}')
    except OSError:
        for path in reversed(written):
            path.write_bytes(originals[path])
        raise
    print('Automatic Chat UI Patch: OK')


if __name__ == '__main__':
    main()
