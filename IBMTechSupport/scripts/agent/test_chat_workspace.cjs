const {test}=require('node:test');const assert=require('node:assert/strict');
const {SSEParser,StreamState,NLI_THRESHOLD,APP_THRESHOLD,ABSTAIN}=require('./chat_ui/chat_workspace.js');
const e=(v,seq,extra={})=>({version:v,seq,request_id:'r1',...extra});
const final=(v,seq,extra={})=>e(v,seq,{http_status:200,normal_termination:true,reason:'answered',route:'ibm_support',classification:{general_score:.01,ibm_score:.99},technical_question:'Does StoredIQ support TLS 1.2?',answer:'TLS 1.2',sources:[{filename:'a.txt',chunk_id:'a'}],stats:{grounding:NLI_THRESHOLD,applicability_yes:APP_THRESHOLD},...extra});
test('fragmented SSE and heartbeat',()=>{const seen=[];const p=new SSEParser((k,d)=>seen.push([k,d]));const wire=': heartbeat\r\n\r\nevent: queued\r\ndata: {"version":"v2",\r\ndata: "request_id":"r1","seq":1}\r\n\r\n';for(const c of wire)p.feed(c);p.finish();assert.deepEqual(seen,[['queued',e('v2',1)]]);});
test('v1 verified final',()=>{const s=new StreamState('v1');s.accept('verification_completed',e('v1',1,{passed:true}));s.accept('final',final('v1',2));assert(s.terminal);});
test('v1 unverified or reset rejected',()=>{const s=new StreamState('v1');assert.throws(()=>s.accept('final',final('v1',1)));const t=new StreamState('v1');t.accept('verification_completed',e('v1',1,{passed:true}));t.accept('verification_started',e('v1',2));assert.throws(()=>t.accept('final',final('v1',3)));});
test('v2 final scores without V1 progress',()=>{const s=new StreamState('v2');s.accept('queued',e('v2',1));s.accept('started',e('v2',2));s.accept('final',final('v2',3));assert(s.terminal);});
test('v2 invalid scores rejected',()=>{for(const stats of [{},{grounding:0,applicability_yes:1},{grounding:1,applicability_yes:0},{grounding:1,applicability_yes:2},{grounding:1,applicability_yes:'1'}])assert.throws(()=>new StreamState('v2').accept('final',final('v2',1,{stats})));});
test('version, ID and sequence isolation',()=>{const s=new StreamState('v2');s.accept('queued',e('v2',1));assert.throws(()=>s.accept('started',e('v1',2)));assert.throws(()=>s.accept('started',e('v2',2,{request_id:'r2'})));assert.throws(()=>s.accept('started',e('v2',3)));});
test('refusal both versions',()=>{for(const v of ['v1','v2']){const s=new StreamState(v);s.accept('final',final(v,1,{answer:ABSTAIN,reason:'model_refused',sources:[]}));assert(s.terminal);}});
test('bad final rejected',()=>{for(const x of [{sources:[]},{answer:ABSTAIN},{normal_termination:false},{reason:'model_refused'}])assert.throws(()=>new StreamState('v2').accept('final',final('v2',1,x)));});
test('terminal error and trailing events',()=>{const s=new StreamState('v2');s.accept('error',e('v2',1,{http_status:504}));assert.throws(()=>s.accept('started',e('v2',2)));});
test('partial event rejected at EOF',()=>{const p=new SSEParser(()=>{});p.feed('data: {"seq":1}\n');assert.throws(()=>p.finish());});

// LangChain RAG regression tests
test('LangChain final scores without V1 progress', () => {
    const s = new StreamState('v2-lang');
    s.accept('queued', e('v2-lang', 1));
    s.accept('started', e('v2-lang', 2));
    s.accept('final', final('v2-lang', 3));
    assert.equal(s.terminal, true);
});

test('LangChain invalid verifier scores rejected', () => {
    for (const stats of [
        {},
        {grounding: 0, applicability_yes: 1},
        {grounding: 1, applicability_yes: 0},
        {grounding: 1, applicability_yes: 2}
    ]) {
        assert.throws(() => new StreamState('v2-lang').accept(
            'final', final('v2-lang', 1, {stats})
        ));
    }
});

test('LangChain refusal accepted', () => {
    const s = new StreamState('v2-lang');
    s.accept('final', final('v2-lang', 1, {
        answer: ABSTAIN, reason: 'model_refused', sources: []
    }));
    assert.equal(s.terminal, true);
});

test('Native and LangChain SSE versions are isolated', () => {
    for (const [expected, received] of [
        ['v2', 'v2-lang'], ['v2-lang', 'v2']
    ]) {
        const s = new StreamState(expected);
        assert.throws(() => s.accept('final', final(received, 1)));
    }
});

test('LangChain conversation history is restored', () => {
    const {restoreHistory: restoreLangChainHistory} = require('./chat_ui/chat_workspace.js');
    const raw = JSON.stringify({
        schema: 1,
        active: 'chat-1',
        chats: [{
            id: 'chat-1',
            title: 'Example',
            turns: [{
                question: 'Question?', version: 'v2-lang',
                phase: 'answered', answer: 'Answer.', sources: ['doc.txt']
            }]
        }]
    });
    const data = restoreLangChainHistory(raw);
    assert.equal(data.active, 'chat-1');
    assert.equal(data.chats[0].turns[0].version, 'v2-lang');
    assert.equal(data.chats[0].turns[0].answer, 'Answer.');
});

// LangGraph Agent regression tests
test('LangGraph Agent verified final without RAG scores', () => {
    const s = new StreamState('v1-lang');
    s.accept('queued', e('v1-lang', 1));
    s.accept('started', e('v1-lang', 2));
    s.accept('planning', e('v1-lang', 3));
    s.accept('search_started', e('v1-lang', 4));
    s.accept('search_completed', e('v1-lang', 5));
    s.accept('document_read_started', e('v1-lang', 6));
    s.accept('document_read_completed', e('v1-lang', 7));
    s.accept('verification_started', e('v1-lang', 8));
    s.accept('verification_completed', e('v1-lang', 9, {passed: true}));
    s.accept('final', final('v1-lang', 10, {stats: {}, sources: [
        {filename: 'a.txt', chunk_id: 'a', evidence_id: 'e1'}
    ]}));
    assert.equal(s.terminal, true);
});

test('LangGraph Agent requires verification event even with RAG scores', () => {
    const s = new StreamState('v1-lang');
    assert.throws(() => s.accept('final', final('v1-lang', 1)));
});

test('LangGraph Agent rejected or reset verification blocks final', () => {
    for (const kind of ['verification_started', 'verification_completed']) {
        const s = new StreamState('v1-lang');
        s.accept('verification_completed', e('v1-lang', 1, {passed: true}));
        s.accept(kind, e('v1-lang', 2, {passed: false}));
        assert.throws(() => s.accept('final', final('v1-lang', 3)));
    }
});

test('LangGraph Agent verification retry can succeed', () => {
    const s = new StreamState('v1-lang');
    s.accept('verification_completed', e('v1-lang', 1, {passed: false}));
    s.accept('verification_started', e('v1-lang', 2));
    s.accept('verification_completed', e('v1-lang', 3, {passed: true}));
    s.accept('final', final('v1-lang', 4, {stats: {}}));
    assert.equal(s.terminal, true);
});

test('LangGraph Agent refusal without verification', () => {
    const s = new StreamState('v1-lang');
    s.accept('final', final('v1-lang', 1, {
        answer: ABSTAIN, reason: 'model_refused', sources: [], stats: {}
    }));
    assert.equal(s.terminal, true);
});

test('LangGraph Agent SSE version isolation', () => {
    for (const other of ['v1', 'v2', 'v2-lang']) {
        for (const [expected, received] of [[other, 'v1-lang'], ['v1-lang', other]]) {
            const s = new StreamState(expected);
            assert.throws(() => s.accept('queued', e(received, 1)));
        }
    }
});

test('All five service versions survive history restoration', () => {
    const {restoreHistory} = require('./chat_ui/chat_workspace.js');
    const versions = ['v1', 'v1-lang', 'v1-mcp', 'v2', 'v2-lang'];
    const raw = JSON.stringify({schema: 1, active: 'chat-1', chats: [{
        id: 'chat-1', title: 'Example', turns: versions.map(version => ({
            question: 'Question?', version, phase: 'answered', answer: 'Answer.', sources: ['doc.txt']
        }))
    }]});
    const restored = restoreHistory(raw);
    assert.equal(restored.active, 'chat-1');
    assert.deepEqual(restored.chats[0].turns.map(t => t.version), versions);
    assert.ok(restored.chats[0].turns.every(t => t.answer === 'Answer.'));
});

// Unified Lang service regression tests
test('Retired service IDs are not selectable but history is preserved', () => {
    const {restoreHistory} = require('./chat_ui/chat_workspace.js');
    const versions = ['v1-langchain', 'v1-langgraph', 'v2-langchain'];
    for (const version of versions) assert.throws(() => new StreamState(version));
    const raw = JSON.stringify({schema: 1, active: 'old', chats: [{
        id: 'old', title: 'Old', turns: versions.map(version => ({
            question: 'Question?', version, phase: 'answered', answer: 'Answer.', sources: ['a.txt']
        }))
    }]});
    assert.deepEqual(restoreHistory(raw).chats[0].turns.map(t => t.version), versions);
});

// Chat navigation and progress numbering regression tests
{
    const {progressLabel, selectConversation, deleteConversation, restoreHistory} =
        require('./chat_ui/chat_workspace.js');
    test('new conversation preserves existing conversations', () => {
        const store = {active: 'a', chats: [{id: 'a', turns: ['old']}]};
        assert.equal(selectConversation(store), true);
        assert.equal(store.active, null);
        assert.deepEqual(store.chats, [{id: 'a', turns: ['old']}]);
        assert.equal(selectConversation(store, 'a'), true);
        assert.equal(store.active, 'a');
    });
    test('opening unknown conversation does not change active conversation', () => {
        const store = {active: 'a', chats: [{id: 'a'}]};
        assert.equal(selectConversation(store, 'missing'), false);
        assert.equal(store.active, 'a');
    });
    test('deleting another conversation preserves active conversation', () => {
        const store = {active: 'a', chats: [{id: 'a'}, {id: 'b'}]};
        assert.equal(deleteConversation(store, 'b'), true);
        assert.equal(store.active, 'a');
        assert.deepEqual(store.chats, [{id: 'a'}]);
    });
    test('deleting active conversation opens blank chat and removes history', () => {
        const store = {active: 'a', chats: [{id: 'a'}, {id: 'b'}]};
        assert.equal(deleteConversation(store, 'a'), true);
        assert.equal(store.active, null);
        assert.equal(selectConversation(store, 'a'), false);
        assert.equal(deleteConversation(store, 'a'), false);
        assert.deepEqual(store.chats, [{id: 'b'}]);
    });
    test('progress labels contain no duplicated numeric prefix', () => {
        assert.equal(progressLabel('7. 근거 문서 조회 중'), '근거 문서 조회 중');
        assert.equal(progressLabel('7. 7. 근거 문서 조회 중'), '근거 문서 조회 중');
        assert.equal(progressLabel('검증 완료 · 통과'), '검증 완료 · 통과');
    });
    test('stored history normalizes old numbered progress labels', () => {
        const raw = JSON.stringify({schema: 1, active: 'a', chats: [{
            id: 'a', title: 'Old', turns: [{question: 'Q', version: 'v1',
                phase: 'answered', answer: 'A', logs: ['1. 대기열 등록', '2. 2. 추론 시작'] }]
        }]});
        assert.deepEqual(restoreHistory(raw).chats[0].turns[0].logs, ['대기열 등록', '추론 시작']);
    });
}

// Automatic routing and conversation memory regression tests
{
    const {buildRequestHistory,routeName,restoreHistory} = require('./chat_ui/chat_workspace.js');
    const scores={general_score:.99,ibm_score:.01};
    const general=(v,seq,extra={})=>final(v,seq,{route:'general',classification:scores,technical_question:null,answer:'Hello',sources:[],stats:{},...extra});
    function routed(v){const s=new StreamState(v);s.accept('route_selected',e(v,1,{route:'general',...scores}));return s;}
    test('general answers are accepted for all five selected services',()=>{
        for(const v of ['v1','v1-lang','v1-mcp','v2','v2-lang']){const s=routed(v);s.accept('final',general(v,2));assert.equal(s.route,'general');assert.equal(s.terminal,true);}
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

// MCP Agent regression tests
test('MCP final requires verified event, not RAG scores', () => {
    const s = new StreamState('v1-mcp');
    assert.throws(() => s.accept('final', final('v1-mcp', 1)));
    const t = new StreamState('v1-mcp');
    t.accept('verification_completed', e('v1-mcp', 1, {passed: true}));
    t.accept('final', final('v1-mcp', 2, {stats: {}}));
    assert.equal(t.terminal, true);
});
test('MCP rejects reset verification and isolates version', () => {
    const s = new StreamState('v1-mcp');
    s.accept('verification_completed', e('v1-mcp', 1, {passed: true}));
    s.accept('verification_started', e('v1-mcp', 2));
    assert.throws(() => s.accept('final', final('v1-mcp', 3)));
    assert.throws(() => new StreamState('v1-mcp').accept('queued', e('v1-lang', 1)));
});
test('MCP refusal remains a valid terminal response', () => {
    const s = new StreamState('v1-mcp');
    s.accept('final', final('v1-mcp', 1, {answer: ABSTAIN, reason: 'model_refused', sources: []}));
    assert.equal(s.terminal, true);
});
