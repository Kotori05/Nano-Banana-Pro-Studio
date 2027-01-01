import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { describe, test, beforeEach, afterEach } from 'node:test';
import { compile } from '../web/vendor/vue.esm-browser.prod.js';
import { useStudio } from '../web/js/useStudio.js';

const google = 'gemini-nano-banana-3', openai = 'gpt-image-1';
const official = {custom:false, revision:'official', protocol:'compatible', has_key:false};
const custom = {custom:true, revision:'rev1', protocol:'grsai', local_model:google, model:'banana', has_key:true, base_url:'https://grsaiapi.com'};
const check = {ok:true, verified:true, check_token:'single', expires_in:300, message:'OK'};
let app, state, svc, draft, calls, reply;
describe('Offline service settings', () => {
let globals;
beforeEach(() => {
  globals = {fetch:globalThis.fetch, setTimeout:globalThis.setTimeout, window:globalThis.window};
  calls = [];
  globalThis.setTimeout = () => 1;
  globalThis.window = {confirm:()=>true};
  globalThis.fetch = async (url, opts) => {
    calls.push({url, method:opts.method, headers:opts.headers, body:JSON.parse(opts.body)});
    return Response.json(await reply);
  };
  app = useStudio(); ({state,svc} = app);
  state.boot = {services:{Google:official, OpenAI:official}, models:[google, openai].map(value=>({value,label:value})), aspects:['16:9']};
  Object.assign(state.params, {model_name:google, image_size:'8K', prompt:'private', system_instruction:'private', extra:{secret:'private'},openai_mask_path:'private'});
  state.googleKey = 'official-g'; state.openaiKey = 'official-o';
  draft = svc.drafts.Google;
  Object.assign(draft, {protocol:'grsai',base_url:custom.base_url,model:'banana',api_key:'third',acknowledge:true});
  reply = check;
});
afterEach(()=>Object.assign(globalThis,globals));

test('settings render separate provider cards using the shipped Vue compiler', () => {
  const html = readFileSync(new URL('../web/index.html',import.meta.url),'utf8');
  const start = html.indexOf('<section v-if="state.boot && state.view===\'services\'');
  assert.ok(start>0);
  const render = compile(html.slice(start, html.indexOf('</section>',start)+10),{decodeEntities:v=>v});
  state.view = 'services';
  const section = render(app,[]);
  assert.equal(section.type,'section');
  assert.equal(section.children.at(-1).children[0].children.length,2);
  assert.deepEqual(svc.models('OpenAI').map(m=>m.value),[openai]);
  assert.match(html,/type="password" autocomplete="new-password"[^>]+d.api_key/);
  assert.match(html,/type="password" autocomplete="new-password"[^>]+d.official_key/);
  assert.match(html,/本机项目根目录写入明文 TXT/);
  const shell = compile(html.slice(html.indexOf('<div id="app"'),html.indexOf('<script type="module"')),
    {decodeEntities:v=>v, onError:error=>{throw error;}});
  state.boot.services.Google = custom;
  for (const view of ['services','chat','queue','tasks']) {
    state.view = view;
    assert.equal(shell({...app,nav:[]},[]).type,'div');
  }
});

for (const [name, model, file] of [['Google',google,'GOOGLE_CLOUD_API_KEY.txt'], ['OpenAI',openai,'OPENAI_API_KEY.txt']]) {
  test(`${name} official check and save use only a freshly entered official key`, async () => {
    state.boot.keys={vertex:true};
    state.boot.services[name]={...custom,local_model:model};
    const d=svc.drafts[name];
    d.api_key='third'; d.acknowledge=true; d.protocol='official';
    assert.equal(d.api_key,''); assert.equal(d.official_key,''); assert.equal(d.acknowledge,false);
    assert.equal(d.file,file);
    await svc.run(d,'check'); assert.equal(calls.length,0);
    d.official_key='new-official'; d.acknowledge=true;
    const payload={api_key:'new-official',local_model:model,acknowledge:true};
    await svc.run(d,'check');
    assert.equal(calls[0].url,`/api/services/${name}/official-check`); assert.deepEqual(calls[0].body,payload);
    reply={[name]:{...official,official_file:true}};
    await svc.run(d,'save');
    assert.equal(calls[1].url,`/api/services/${name}/official-save`); assert.deepEqual(calls[1].body,{...payload,check_token:'single'});
    assert.equal(d.official_key,''); assert.equal(d.api_key,''); assert.equal(d.protocol,'official');
    assert.equal(svc.profile(name).official_file,true); assert.equal(svc.custom(name),false);
    assert.deepEqual(state.boot.keys,{vertex:true,[name.toLowerCase()]:true});
    assert.doesNotMatch(JSON.stringify(d),/new-official/);
  });
}

test('official mode is default and rejects unverified saves and cross-mode tokens', async () => {
  const d=svc.drafts.OpenAI;
  assert.equal(d.protocol,'official');
  d.official_key='sensitive'; d.acknowledge=true; reply={...check,verified:false};
  await svc.run(d,'check'); d.confirm=true; await svc.run(d,'save'); assert.equal(calls.length,1);
  reply=check; await svc.run(d,'check'); assert.ok(svc.checked(d));
  d.protocol='compatible'; assert.equal(d.official_key,''); assert.equal(d.api_key,''); assert.ok(!svc.checked(d));
  Object.assign(d,{base_url:'https://gateway.example.org/custom',model:'vendor/image-1',api_key:'third',acknowledge:true});
  reply={...check,params_match:false}; await svc.run(d,'check'); assert.ok(!svc.checked(d));
  reply=check; await svc.run(d,'check',true);
  assert.equal(calls[3].url,'/api/services/OpenAI/check');
  assert.deepEqual(calls[3].body,{protocol:'compatible',base_url:d.base_url,local_model:openai,model:d.model,api_key:'third',acknowledge:true});
  d.protocol='official'; assert.ok(!svc.checked(d)); assert.equal(d.api_key,''); assert.equal(d.official_key,'');
});

test('default addresses, blank custom addresses, display names and reset', async () => {
  assert.equal(svc.officialUrl('Google'),'https://generativelanguage.googleapis.com/v1beta');
  assert.equal(svc.officialUrl('OpenAI'),'https://api.openai.com/v1');
  draft.protocol='compatible'; assert.equal(draft.base_url,'');
  draft.protocol='grsai'; assert.equal(draft.base_url,'');
  await svc.run(draft,'reset'); assert.equal(draft.protocol,'official');
  assert.equal(svc.apiName('Google'),'Google 官方');
  state.boot.services.Google={...custom,api_name:'工作室一号'};
  assert.equal(svc.apiName('Google'),'工作室一号');
  draft.acknowledge=true; await svc.run(draft,'check');
  assert.equal(calls[0].body.api_name,'工作室一号');
  draft.api_name='工作室二号'; assert.ok(!svc.checked(draft));
  assert.equal(svc.apiName('Google'),'工作室一号');
});

test('check is explicit, validated locally, and carries only whitelisted parameters', async () => {
  for (const bad of ['http://example.org','https://user@example.org','https://example.org?token=x','garbage']) {
    Object.assign(draft,{base_url:bad,api_key:'third',acknowledge:true});
    await svc.run(draft,'check'); assert.equal(draft.failed,true);
  }
  assert.equal(calls.length,0);
  Object.assign(draft,{base_url:'http://127.0.0.1:8080',api_key:'third',acknowledge:true});
  await svc.run(draft,'check');
  assert.equal(calls[0].url,'/api/services/Google/check');
  assert.equal(calls[0].headers['Content-Type'],'application/json');
  assert.equal(calls[0].method,'POST');
  assert.deepEqual(calls[0].body.params,{model_name:google,image_size:'8K',aspect_ratio:state.params.aspect_ratio,openai_quality:'auto'});
  assert.doesNotMatch(JSON.stringify(calls),/private|official-/);
  state.params.model_name=openai;
  await svc.run(draft,'check'); assert.ok(!('params' in calls[1].body));
});

test('edits invalidate pending and completed checks, expiry prevents saving', async () => {
  let done; reply = new Promise(resolve=>{done=resolve;});
  const pending = svc.run(draft,'check'); draft.model='other'; done(check); await pending;
  assert.ok(!svc.checked(draft));
  await svc.run(draft,'check'); assert.ok(svc.checked(draft));
  draft.api_key='different'; assert.ok(!svc.checked(draft));
  await svc.run(draft,'check'); state.nowSec+=301; await svc.run(draft,'save');
  assert.equal(calls.length,3);
  draft.base_url='https://grsai.dakka.com.cn'; assert.equal(draft.api_key,''); assert.equal(draft.acknowledge,false);
});

test('unverified requires separate confirmation, save and reset clear secrets without accepting unrelated revisions',async()=>{
  reply = {...check, verified:false,requires_confirmation:true};
  await svc.run(draft,'check'); await svc.run(draft,'save'); assert.equal(calls.length,1);
  draft.confirm = true; reply = {Google:custom, OpenAI:{...custom,revision:'other-tab'}};
  await svc.run(draft,'save');
  assert.equal(calls[1].body.confirm_unverified,true); assert.equal(calls[1].body.check_token,'single');
  assert.equal(draft.api_key,''); assert.equal(state.googleKey,''); assert.equal(state.openaiKey,'official-o');
  assert.equal(svc.profile('OpenAI').revision,'official');
  draft.acknowledge=true; reply=check; await svc.run(draft,'check'); assert.equal(calls[2].body.api_key,'');
  reply={Google:official,OpenAI:official}; await svc.run(draft,'reset');
  assert.deepEqual(calls[3].body,{}); assert.equal(svc.custom('Google'),false); assert.equal(draft.base_url,'');
});

test('custom routes reject background, history and Batch and omit both official keys',async()=>{
  state.includeHistory=true; state.request_mode='batch'; state.boot.services.Google=custom;
  assert.equal(state.includeHistory,false); assert.equal(state.request_mode,'auto');
  state.taskForm.prompt='task'; await app.submitBackground();
  for (const mode of ['background','batch']) { state.request_mode=mode; await app.send(); }
  state.request_mode='auto'; state.includeHistory=true; await app.send();
  assert.equal(calls.length,0); state.includeHistory=false; state.googleKey='old';
  await app.refreshCost(); assert.match(state.cost,/第三方/);
  assert.equal(state.params.image_size,'8K'); app.applyServiceModel('Google'); assert.equal(state.params.image_size,'1K');
  reply={session:{id:'s'}}; await app.send();
  assert.equal(calls[0].body.service_revision,'rev1'); assert.equal(calls[0].body.include_history,false);
  assert.doesNotMatch(JSON.stringify(calls),/old|official-|third/);
  state.params.model_name=openai; state.params.prompt='test'; await app.send();
  assert.equal(calls[1].body.service_revision,'official'); assert.equal(calls[1].body.openai_key,'official-o'); assert.equal(calls[1].body.google_key,'');
});

test('queue actions use saved group provider, block stale revisions and preserve abort',async()=>{
  state.boot.services.Google=custom;
  reply={groups:[{id:'g',provider:'Google',service_revision:'rev1'}]};
  state.queueForm.prompt='repeat'; await app.addGroup(); state.queueForm.model=openai;
  state.selectedGroup='g'; await app.submitGroupBatch(); await app.queueAction('resume');
  assert.deepEqual(calls.map(c=>c.body.service_revision),['rev1','rev1']);
  assert.doesNotMatch(JSON.stringify(calls),/official-|third/);
  state.boot.services.Google=official; await app.queueAction('resume'); await app.submitGroupBatch();
  assert.equal(calls.length,2); await app.queueAction('abort'); assert.equal(calls[2].body.action,'abort');
  state.request_mode='batch'; await app.send(); assert.equal(calls[3].body.service_revision,'official');
});
});
