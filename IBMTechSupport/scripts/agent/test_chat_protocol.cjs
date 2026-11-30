// Optional developer-side tests: node --test test_chat_protocol.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {SSEParser,StreamState,errorMessage} = require('./chat_ui/chat.js');
const event = (seq,extra={}) => ({request_id:'r1',seq,...extra});
const final = seq => event(seq,{http_status:200,normal_termination:true,reason:'answered',answer:'TLS 1.2',sources:[{filename:'test.txt'}]});
test('fragmented SSE, CRLF, multiline data and heartbeat',()=>{
 const seen=[]; const p=new SSEParser((k,d)=>seen.push([k,d]));
 const wire=': heartbeat\r\n\r\nevent: queued\r\nid: 1\r\ndata: {"request_id":"r1",\r\ndata: "seq":1}\r\n\r\n';
 for(const char of wire)p.feed(char);
 assert.deepEqual(seen,[['queued',event(1)]]);
});
test('approved answer',()=>{const s=new StreamState();s.accept('queued',event(1));s.accept('verification_completed',event(2,{passed:true}));s.accept('final',final(3));assert.equal(s.terminal,true);});
test('unverified or rejected answer blocked',()=>{for(const passed of [false,undefined]){const s=new StreamState();s.accept('verification_completed',event(1,{passed}));assert.throws(()=>s.accept('final',final(2)));}});
test('verification reset',()=>{const s=new StreamState();s.accept('verification_completed',event(1,{passed:true}));s.accept('verification_started',event(2));assert.throws(()=>s.accept('final',final(3)));});
test('refusal without verification',()=>{const s=new StreamState();s.accept('final',event(1,{http_status:200,normal_termination:true,reason:'model_refused'}));assert.equal(s.terminal,true);});
test('sequence and request isolation',()=>{const s=new StreamState();s.accept('queued',event(1));assert.throws(()=>s.accept('started',event(2,{request_id:'r2'})));assert.throws(()=>s.accept('started',event(3)));});
test('terminal error and extra event',()=>{const s=new StreamState();s.accept('error',event(1,{reason:'timeout',http_status:504}));assert.throws(()=>s.accept('queued',event(2)));assert.match(errorMessage({reason:'queue_full'},503),/queue_full/);});
