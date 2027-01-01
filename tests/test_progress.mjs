import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { setImmediate as tick } from 'node:timers/promises';
import { useStudio } from '../web/js/useStudio.js';
import { compile } from '../web/vendor/vue.esm-browser.prod.js';

const html = readFileSync(new URL('../web/index.html', import.meta.url), 'utf8');
const pending = job => ({role:'assistant', job, pending:true, status:'submitted'});
const iso = sec => new Date(sec * 1000).toISOString();
const calls = [], streams = [];
let saved, app, s;
class Source extends EventTarget {
  static CLOSED = 2;
  constructor(){ super(); streams.push(this); }
  close(){ this.readyState = 2; }
  snapshot(tasks){ this.dispatchEvent(new MessageEvent('snapshot',{data:JSON.stringify({tasks})})); }
}
describe('Main generation progress', () => {
beforeEach(t => {
  saved = new Map();
  const mocks = {
    fetch(url){ const req = Promise.withResolvers(); calls.push({url,ok:data=>req.resolve(Response.json(data)),fail:req.reject}); return req.promise; },
    EventSource:Source, document:{querySelector:()=>null,querySelectorAll:()=>[]}, localStorage:{getItem:()=>null,setItem:()=>{}}
  };
  for (const [k,v] of Object.entries(mocks)) {
    saved.set(k,Object.getOwnPropertyDescriptor(globalThis,k));
    Object.defineProperty(globalThis,k,{configurable:true,writable:true,value:v});
  }
  t.mock.method(globalThis,'setTimeout',()=>1);
  t.mock.method(Date,'now',()=>100000);
  app = useStudio(); s = app.state;
  s.session = {id:'A',messages:[]};
  Object.assign(s.params,{model_name:'gemini-nano-banana-3',image_size:'2K',prompt:'draw',nano_banana_task:'GENERATE'});
});
afterEach(()=>{
  for (const [k,v] of saved) { if(v) Object.defineProperty(globalThis,k,v); else delete globalThis[k]; }
  streams.length = 0;
  assert.deepEqual(calls.splice(0).map(c=>c.url),[]);
});
function take(url){ const req = calls.shift(); assert.equal(req?.url,url); return req; }

test('instant progress uses indeterminate bars, elapsed time and a frozen outcome',async()=>{
  const bars = html.match(/<progress\b[^>]*>/g);
  assert.equal(bars.length,2);
  for (const bar of bars) assert.doesNotMatch(bar,/value=/);
  assert.doesNotMatch(html,/15 秒后查询/);
  const run = app.send();
  assert.equal(app.requestProgress().label,'正在发送');
  s.nowSec = 165;
  assert.match(app.requestProgress().duration,/1 分 5 秒/);
  assert.equal(app.requestProgress().active,true);
  take('/api/generate').ok({session:s.session}); await run;
  assert.equal(app.requestProgress().label,'生成完成');
  assert.equal(app.requestProgress().active,false);
  const frozen = app.requestProgress().duration; s.nowSec += 60;
  assert.equal(app.requestProgress().duration,frozen);
  await Promise.resolve();
  const next = app.newConversation(); take('/api/sessions').ok({id:'B',messages:[]}); await next;
  assert.equal(app.requestProgress(),null);
});
test('request failure clears sending and retains the draft',async()=>{
  const run = app.send(); take('/api/generate').fail(new Error('offline')); await run;
  assert.equal(s.status,''); assert.match(s.error,/offline/); assert.equal(s.params.prompt,'draw');
  assert.equal(app.requestProgress().failed,true); assert.equal(app.requestProgress().active,false);
});
test('concurrent tasks use exact IDs, time, polling and local pause independently',()=>{
  s.snapshotReady = true; s.connection = '已连接';
  s.tasks = [{id:'two',status:'cancelled',paused_local:true,created_at:iso(80),updated_at:iso(90)},
    {id:'one',status:'running',remote_status:'queued',next_check_at:109,created_at:iso(75),poll_attempts:3}];
  const first = app.jobProgress(pending('one')), second = app.jobProgress(pending('two'));
  assert.equal(first.active,true); assert.match(first.details,/25 秒.*等待排队.*3 次.*9 秒/);
  assert.equal(second.paused,true); assert.equal(second.active,false); assert.match(second.details,/10 秒/);
  assert.equal(app.jobProgress(pending('absent')).active,false);
  const msg = {...pending('one'),pending:false,status:'failed',updated_at:iso(88),created_at:iso(75)};
  assert.equal(app.jobProgress(msg).failed,true); assert.equal(app.jobProgress(msg).active,false);
  s.tasks = []; assert.match(app.jobProgress(msg).details,/13 秒/);
  const start = html.indexOf('<article v-for="(msg,index)');
  const fragment = html.slice(start, html.indexOf('</article>',start)+10);
  s.session.messages = [pending('one'),pending('two')];
  assert.equal(compile(fragment,{decodeEntities:text=>text})(app,[]).children.length,2);
});
test('reconnect waits for fresh snapshot, refreshes session and ignores old stream',async()=>{
  app.connectEvents(); const src = streams[0]; src.dispatchEvent(new Event('open'));
  const msg = pending('one'); src.snapshot([{id:'one',status:'running'}]);
  assert.equal(app.jobProgress(msg).active,true);
  src.dispatchEvent(new Event('error')); assert.match(app.jobProgress(msg).details,/重连中/);
  app.connectEvents(); const fresh = streams[1]; fresh.dispatchEvent(new Event('open'));
  assert.equal(app.jobProgress(msg).active,false);
  fresh.snapshot([{id:'one',status:'completed'}]); src.snapshot([{id:'one',status:'failed'}]);
  take('/api/sessions/A').ok({id:'A',messages:[{...msg,pending:false,status:'completed'}]}); await tick();
  assert.equal(app.jobProgress(msg).label,'已完成'); assert.equal(s.session.messages[0].pending,false);
});
test('background terminal snapshot during POST is reconciled without another event',async()=>{
  s.request_mode='background'; app.connectEvents(); const src=streams[0]; src.dispatchEvent(new Event('open'));
  const run=app.send(), msg=pending('x'); s.nowSec+=2;
  assert.match(app.requestProgress().label,/等待服务端确认/);
  src.snapshot([{id:'x',status:'failed',error:'quota'}]);
  take('/api/generate').ok({kind:'job',job:{id:'x',status:'submitted'},session:{id:'A',messages:[msg]}}); await run;
  assert.equal(app.requestProgress(),null); assert.equal(app.jobProgress(msg).error,'quota');
  take('/api/sessions/A').ok({id:'A',messages:[{...msg,status:'failed',pending:false,text:'quota'}]}); await tick();
  assert.equal(s.session.messages[0].pending,false); assert.equal(app.jobProgress(s.session.messages[0]).active,false);
});
});
