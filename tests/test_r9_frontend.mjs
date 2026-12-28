// node --test --test-isolation=none tests/test_r9_frontend.mjs (Node 22.8+)
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { describe, test, beforeEach, afterEach } from 'node:test';
import { setImmediate as tick } from 'node:timers/promises';
import { compile, nextTick } from '../web/vendor/vue.esm-browser.prod.js';
import { useStudio } from '../web/js/useStudio.js';

const html = readFileSync(new URL('../web/index.html', import.meta.url), 'utf8');
const model = 'gemini-nano-banana-3';
const defaults = { model_name: model, image_size: '2K', aspect_ratio: '16:9', nano_banana_task: 'GENERATE', prompt: 'draw' };
const session = (id, text = '') => ({ id, messages: [{ pending: true, text }] });
const calls = [], sources = [];
class Source extends EventTarget {
  static CLOSED = 2;
  readyState = 0;
  constructor(url) { super(); assert.equal(url, '/api/events'); sources.push(this); }
  close() { this.readyState = Source.CLOSED; }
  snapshot() { this.dispatchEvent(new MessageEvent('snapshot', { data: '{}' })); }
}
describe('Round 9 offline UI', () => {
let saved;
beforeEach(t => {
  saved = Object.fromEntries(['fetch', 'document', 'EventSource', 'localStorage'].map(k => [k, Object.getOwnPropertyDescriptor(globalThis, k)]));
  const db = new Map();
  const mocks = {
    document: { querySelector: () => null, querySelectorAll: () => [] }, EventSource: Source,
    localStorage: { getItem: k => db.get(k), setItem: (k, v) => db.set(k, v) },
    fetch(url, { method, body }) {
      const { promise, resolve, reject } = Promise.withResolvers();
      calls.push({ url, method, body: body && JSON.parse(body), ok: data => resolve(Response.json(data)), reject,
        fail: status => resolve(Response.json({ detail: 'failed' }, { status })) });
      return promise;
    },
  };
  for (const [key, value] of Object.entries(mocks)) Object.defineProperty(globalThis, key, { configurable: true, writable: true, value });
  // Explicitly exercise refreshCost, without a real clock or debounced network requests.
  t.mock.method(globalThis, 'setInterval', () => 1);
  t.mock.method(globalThis, 'setTimeout', () => 1);
});
afterEach(() => {
  for (const [key, descriptor] of Object.entries(saved)) {
    if (descriptor) Object.defineProperty(globalThis, key, descriptor);
    else delete globalThis[key];
  }
  sources.length = 0;
  assert.deepEqual(calls.splice(0).map(c => c.url), []);
});
function request(url, method = 'POST') {
  const call = calls.shift();
  assert.equal(call?.url, url);
  assert.equal(call.method, method);
  return call;
}
const background = () => request('/api/tasks/background');

test('Background locks immediately, preserves edited draft and attachments, unlocks for a deliberate repeat', async () => {
  const app = useStudio(), s = app.state;
  const at = html.indexOf('@click="submitBackground"');
  const render = compile(html.slice(html.lastIndexOf('<button', at), html.indexOf('</button>', at) + 9));
  s.taskForm.prompt = 'first';
  s.taskAttachments = [{ path: 'a.png' }];
  const first = app.submitBackground();
  await app.submitBackground();
  assert.equal(render(app, []).props.disabled, true);
  const a = background();
  assert.match(a.body.operation_id, /^[a-f0-9-]{32,36}$/);
  assert.equal(calls.length, 0);
  s.taskForm.prompt = 'next';
  s.taskAttachments.push({ path: 'b.png' });
  s.view = 'queue';
  a.ok({ message: 'accepted' }); await first;
  assert.equal(render(app, []).props.disabled, false);
  assert.equal(s.taskForm.prompt, 'next');
  assert.equal(s.taskAttachments.length, 2);
  assert.equal(s.view, 'queue');
  s.taskForm.prompt = 'first'; s.taskAttachments.pop();
  const repeat = app.submitBackground();
  const b = background();
  assert.notEqual(a.body.operation_id, b.body.operation_id);
  b.ok({ message: 'accepted' }); await repeat;
  assert.equal(s.taskForm.prompt, ''); assert.deepEqual(s.taskAttachments, []);
});

test('Lost response reuses operation_id until the intent changes', async () => {
  const app = useStudio(), s = app.state;
  s.taskForm.prompt = 'first';
  const first = app.submitBackground(), a = background();
  a.reject(new TypeError('offline')); await first;
  assert.equal(s.backgroundBusy, false); assert.match(s.error, /offline/);
  const retry = app.submitBackground(), b = background();
  assert.deepEqual(a.body, b.body);
  b.fail(503); await retry;
  s.taskForm.image_size = '2K';
  const edited = app.submitBackground(), c = background();
  assert.notEqual(c.body.operation_id, a.body.operation_id);
  c.ok({ message: 'ok' }); await edited;
});

for (const outcome of ['ok', 'fail']) test(`Stale SSE refresh ${outcome} cannot replace B or change the next send`, async () => {
  const app = useStudio(), s = app.state;
  s.session = session('A'); Object.assign(s.params, defaults);
  app.connectEvents(); sources[0].snapshot();
  const stale = request('/api/sessions/A', 'GET');
  const switching = app.newConversation();
  sources[0].snapshot(); await app.send();
  request('/api/sessions').ok(session('B')); await switching;
  if (outcome === 'ok') stale.ok(session('A')); else stale.fail(500);
  await tick();
  assert.equal(s.session.id, 'B'); assert.equal(s.sessionError, '');
  assert.equal(localStorage.getItem('banana-session'), 'B');
  s.params.prompt = 'next';
  const send = app.send(), call = request('/api/generate');
  assert.equal(call.body.session_id, 'B');
  call.ok({ session: session('B') }); await send;
});

test('Reverse refresh order keeps latest messages, network failure retains view and retry works', async () => {
  const app = useStudio(), s = app.state;
  s.session = session('A');
  const first = app.loadSession(), second = app.loadSession();
  const a = request('/api/sessions/A', 'GET'), b = request('/api/sessions/A', 'GET');
  b.ok(session('A', 'latest')); await second; a.ok(session('A', 'stale')); await first;
  const failed = app.loadSession(); request('/api/sessions/A', 'GET').reject(new Error('offline')); await failed;
  assert.match(s.sessionError, /重试/); assert.deepEqual(s.session, session('A', 'latest'));
  const retry = app.loadSession(); request('/api/sessions/A', 'GET').ok(session('A', 'updated')); await retry;
  assert.equal(s.sessionError, ''); assert.deepEqual(s.session, session('A', 'updated'));
});

test('SSE follows open, transient failure, recovery and closed events, ignoring replaced sources', () => {
  const app = useStudio(), s = app.state;
  app.connectEvents(); const source = sources[0];
  assert.equal(s.connection, '连接中');
  source.dispatchEvent(new Event('open')); assert.equal(s.connection, '已连接');
  source.dispatchEvent(new Event('error')); assert.equal(s.connection, '重连中');
  source.dispatchEvent(new Event('open')); assert.equal(s.connection, '已连接');
  source.close(); source.dispatchEvent(new Event('error')); assert.equal(s.connection, '已断开');
  app.connectEvents(); source.dispatchEvent(new Event('open')); assert.equal(s.connection, '连接中');
  assert.match(html, /SSE {{ state.connection }}/);
});

test('Storage failures preserve presets, edited fields and last successful preference', () => {
  const app = useStudio(), s = app.state;
  s.presetName = 'saved'; s.params.prompt = 'old'; app.savePreset();
  assert.match(s.status, /已保存/);
  localStorage.setItem = () => { throw new DOMException('full', 'QuotaExceededError'); };
  s.params.prompt = 'next'; app.savePreset();
  assert.match(s.error, /写入失败/); assert.equal(s.status, ''); assert.equal(s.params.prompt, 'next');
  app.deletePreset(); assert.equal(s.presetName, 'saved'); assert.equal(s.presets.saved.prompt, 'old');
  s.autoLoadLast = true; app.toggleAutoLoadLast(); assert.equal(s.autoLoadLast, false); assert.equal(s.status, '');
});

test('Disabled browser storage reports failure without losing form input', () => {
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, get() { throw new DOMException('blocked', 'SecurityError'); } });
  const app = useStudio(), s = app.state;
  s.presetName = 'private'; s.params.prompt = 'unsaved'; app.savePreset();
  assert.match(s.error, /写入失败/); assert.equal(s.status, ''); assert.deepEqual(s.presets, {});
  assert.equal(s.presetName, 'private'); assert.equal(s.params.prompt, 'unsaved');
});

test('Refresh restores persisted preset and session, offline startup never replaces saved session', async () => {
  const app = useStudio(); app.state.presetName = 'one'; app.state.params.prompt = 'saved'; app.savePreset();
  localStorage.setItem('banana-session', 'A');
  const boot = { defaults: {}, version: 'test', queue_recovery: [{ id: 'broken', reason: 'invalid' }] };
  const offline = app.init(); request('/api/bootstrap', 'GET').ok(boot); await tick();
  request('/api/sessions/A', 'GET').fail(503); await offline;
  assert.equal(localStorage.getItem('banana-session'), 'A'); assert.match(app.state.error, /重试/);
  const fresh = useStudio(), ready = fresh.init(); request('/api/bootstrap', 'GET').ok(boot); await tick();
  request('/api/sessions/A', 'GET').ok(session('A')); await tick();
  request('/api/plugins/png-optimizer/status', 'GET').ok({}); await ready;
  assert.equal(fresh.state.presets.one.prompt, 'saved'); assert.equal(fresh.state.session.id, 'A');
  assert.match(html, /state.boot.version/); assert.match(html, /state.boot.queue_recovery/); assert.match(html, /href="\/api\/queue\/recovery.json"/);
});

test('A late background estimate cannot replace the latest immediate estimate', async () => {
  const app = useStudio(), s = app.state;
  s.boot = { keys: { google: true } }; Object.assign(s.params, defaults); await nextTick();
  const first = app.refreshCost(), prior = request('/api/estimate');
  s.params.enable_search = true; await nextTick();
  const next = app.refreshCost(); request('/api/estimate').ok({ display: 'new', basis: 'search' }); await next;
  prior.ok({ display: 'old', basis: 'old' }); await first;
  assert.match(s.cost, /即时 · new/);
});

test('NB3 estimated mode follows task, search, history, video, custom size and Vertex-only routing', async () => {
  const app = useStudio(), s = app.state;
  s.boot = { keys: { google: true, vertex: true } };
  for (const [fields, mode] of [[{}, 'background'], [{ nano_banana_task: 'LAYERS' }, 'background'],
    [{ enable_search: true }, 'standard'], [{ nano_banana_search_images: true }, 'standard'],
    [{ nano_banana_task: 'MASK_EDIT' }, 'standard'], [{ nano_banana_task: 'SVG_LAYERING' }, 'standard'],
    [{ nano_banana_task: 'UPSCALE' }, 'standard'], [{ image_size: '1024x1024' }, 'standard'],
    [{ history: true }, 'standard'], [{ video: true }, 'standard'], [{ vertexOnly: true }, 'standard']]) {
    Object.assign(s.params, defaults, { enable_search: false, nano_banana_search_images: false }, fields);
    s.includeHistory = !!fields.history; s.attachments = fields.video ? [{ path: 'in/video.mp4' }] : [];
    s.boot.keys.google = !fields.vertexOnly; await nextTick();
    const estimate = app.refreshCost(), call = request('/api/estimate');
    assert.equal(call.body.mode, mode); call.ok({ display: 'cost', basis: 'basis' }); await estimate;
    assert.match(s.cost, /cost/);
  }
  s.request_mode = 'background'; s.params.enable_search = true;
  await app.refreshCost(); await app.send(); assert.match(s.error, /Background/); assert.match(s.cost, /搜索/);
  s.taskForm.prompt = 'draw'; s.taskForm.nano_banana_task = 'UPSCALE'; await app.submitBackground();
  assert.match(s.error, /UPSCALE/);
});
});
