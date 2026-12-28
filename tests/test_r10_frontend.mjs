// node --test --test-isolation=none tests/test_r10_frontend.mjs (Node 22.8+)
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { describe, test, beforeEach, afterEach } from 'node:test';
import { compile } from '../web/vendor/vue.esm-browser.prod.js';
import { useStudio } from '../web/js/useStudio.js';

// Exercise the shipped Vue bindings, reactive state, FormData and JSON serializers.
const html = readFileSync(new URL('../web/index.html', import.meta.url), 'utf8');
function binding(tag, marker) {
  const at = html.indexOf(marker);
  assert.notEqual(at, -1, marker);
  const end = `</${tag}>`;
  const source = html.slice(html.lastIndexOf(`<${tag}`, at), html.indexOf(end, at) + end.length);
  // The expressions contain literal &&. Vue's browser entity decoder requires a DOM.
  assert.doesNotMatch(source, /&(?:#|\w+;)/);
  return compile(source, { decodeEntities: value => value });
}
const textarea = binding('textarea', '@keydown.ctrl.enter.prevent');
function shortcut(app, props = {}) {
  let prevented = false;
  const result = textarea(app, []).props.onKeydown({ key: 'Enter', ctrlKey: true,
    preventDefault() { prevented = true; }, ...props });
  assert.equal(prevented, true);
  return result;
}
const generate = '/api/generate', groups = '/api/queue/groups', background = '/api/tasks/background';
const model = 'gemini-nano-banana-3';
const file = id => new File([id], `${id}.png`, { type: 'image/png' });
const asset = id => ({ name: `${id}.png`, path: `in/${id}.png`, url: `/preview/${id}` });
const path = id => asset(id).path;
const input = (...ids) => ({ target: { files: ids.map(file), value: 'selected' } });
const session = id => ({ id, messages: [] });
const calls = [];
function request(url, method = 'POST') {
  const call = calls.shift();
  assert.equal(call?.url, url);
  assert.equal(call.method, method);
  return call;
}
function uploadRequest(...ids) {
  const call = request('/api/uploads');
  assert.deepEqual(call.body.getAll('files').map(f => f.name), ids.map(id => `${id}.png`));
  return { ...call, finish: () => call.ok({ files: ids.map(asset) }) };
}
async function attach(app, target, id) {
  const pending = app.upload(input(id), target);
  uploadRequest(id).finish();
  await pending;
}
function checkPayload(body, prompt, ids) {
  assert.equal(body.prompt, prompt);
  assert.equal(body.params.prompt, prompt);
  assert.deepEqual(body.images, ids.map(path));
}
function accept(call, id = 'A') {
  if (call.url === generate) call.ok({ session: session(id) });
  else if (call.url === groups) call.ok({ groups: [{ id: 'group' }] });
  else call.ok({ message: 'accepted' });
}
function studio(mode = 'main') {
  const app = useStudio(), s = app.state;
  s.session = session('A');
  Object.assign(s.params, { model_name: model, image_size: '2K', openai_mask_target: '', openai_mask_path: '' });
  if (mode === 'batch') s.request_mode = 'batch';
  const target = mode === 'batch' ? 'main' : mode;
  const form = target === 'main' ? s.params : s[`${target}Form`];
  form.prompt = 'first';
  const action = { main: 'send', task: 'submitBackground', queue: 'addGroup' }[target];
  const button = binding('button', `@click="${action}"`);
  const url = { main: generate, batch: groups, queue: groups, task: background }[mode];
  return { app, s, form, target, url, list: () => app.attachmentList(target),
    disabled: () => button(app, []).props.disabled, submit: () => button(app, []).props.onClick() };
}

describe('Round 10 offline drafts', () => {
  beforeEach(t => {
    const db = new Map();
    for (const [key, value] of Object.entries({ document: { querySelectorAll: () => [], querySelector: () => null },
      localStorage: { getItem: k => db.get(k), setItem: (k, v) => db.set(k, v) } })) {
      const saved = Object.getOwnPropertyDescriptor(globalThis, key);
      Object.defineProperty(globalThis, key, { configurable: true, value });
      t.after(() => saved ? Object.defineProperty(globalThis, key, saved) : delete globalThis[key]);
    }
    t.mock.method(globalThis, 'setTimeout', () => 1); // No debounced estimates.
    t.mock.method(globalThis, 'fetch', (url, { method, body }) => {
      const { promise, resolve, reject } = Promise.withResolvers();
      calls.push({ url, method, body: body instanceof FormData ? body : body && JSON.parse(body),
        ok: data => resolve(Response.json(data)), reject,
        fail: () => resolve(Response.json({ detail: 'offline' }, { status: 503 })) });
      return promise;
    });
  });
  afterEach(() => assert.deepEqual(calls.splice(0).map(c => c.url), []));

  for (const mode of ['main', 'batch', 'queue', 'task']) {
    test(`${mode}: picker then drop reserve order and block submission until both complete`, async () => {
      const { app, target, url, list, disabled, submit } = studio(mode);
      const picker = input('base');
      const first = app.upload(picker, target), a = uploadRequest('base');
      const second = app.drop({ dataTransfer: { files: [file('overlay')] } }, target), b = uploadRequest('overlay');
      assert.deepEqual(list().map(f => f.name), ['base.png', 'overlay.png']);
      assert.equal(disabled(), true);
      await submit();
      if (target === 'main') await shortcut(app);
      assert.equal(calls.length, 0);
      b.finish(); await second;
      assert.equal(disabled(), true);
      await submit();
      assert.equal(calls.length, 0);
      a.finish(); await first;
      assert.equal(picker.target.value, '');
      assert.equal(disabled(), false);
      if (target === 'main') {
        await shortcut(app, { repeat: true }); await shortcut(app, { isComposing: true });
        assert.equal(calls.length, 0);
      }
      const sending = target === 'main' ? shortcut(app) : submit();
      const call = request(url);
      checkPayload(call.body, 'first', ['base', 'overlay']);
      accept(call); await sending;
    });

    test(`${mode}: failed upload blocks, retry keeps its slot, removal discards late results`, async () => {
      const { app, target, url, list, disabled, submit } = studio(mode);
      const first = app.upload(input('retry'), target), a = uploadRequest('retry');
      await attach(app, target, 'keep');
      a.fail(); await first;
      assert.equal(list()[0].status, 'failed'); assert.ok(list()[0].error);
      assert.equal(disabled(), true); await submit();
      if (target === 'main') await shortcut(app);
      assert.equal(calls.length, 0);
      const retry = app.retryAttachment(target, list()[0].path);
      assert.equal(disabled(), true); uploadRequest('retry').finish(); await retry;
      const stale = app.upload(input('remove'), target), old = uploadRequest('remove');
      app.removeAttachment(target, list().at(-1).path);
      const failed = app.upload(input('discard'), target);
      uploadRequest('discard').reject(new TypeError('offline')); await failed;
      assert.equal(list().at(-1).status, 'failed');
      app.removeAttachment(target, list().at(-1).path);
      assert.equal(disabled(), false);
      old.finish(); await stale;
      const sending = submit(), call = request(url);
      checkPayload(call.body, 'first', ['retry', 'keep']);
      accept(call); await sending;
    });

    for (const outcome of ['success', 'failure']) test(`${mode}: double click, delayed ${outcome}, deliberate resubmit`, async () => {
      const { app, target, url, form, list, disabled, submit } = studio(mode);
      await attach(app, target, 'old');
      const first = submit(), duplicate = submit(), call = request(url);
      assert.equal(disabled(), true);
      assert.equal(calls.length, 0);
      checkPayload(call.body, 'first', ['old']);
      form.prompt = 'next';
      if (list().length) app.removeAttachment(target, list()[0].path);
      await attach(app, target, 'new');
      if (outcome === 'success') accept(call); else call.fail();
      await Promise.all([first, duplicate]);
      assert.equal(disabled(), false);
      assert.equal(form.prompt, 'next');
      const next = submit(), sent = request(url);
      checkPayload(sent.body, 'next', ['new']);
      accept(sent); await next;
    });
  }

  test('Removing one of several files before a shared upload resolves keeps the right indexes', async () => {
    const { app, list, submit } = studio();
    const pending = app.upload(input('one', 'two', 'three'), 'main');
    const call = uploadRequest('one', 'two', 'three');
    app.removeAttachment('main', list()[1].path);
    call.finish(); await pending;
    const sending = submit(), sent = request(generate);
    checkPayload(sent.body, 'first', ['one', 'three']);
    accept(sent); await sending;
  });

  test('Incomplete upload response cannot silently omit a reference or shift its position', async () => {
    const { app, list, submit, disabled } = studio();
    const pending = app.upload(input('a', 'b'), 'main');
    uploadRequest('a', 'b').ok({ files: [asset('b')] }); await pending;
    assert.deepEqual(list().map(f => f.status), ['failed', 'failed']);
    assert.equal(disabled(), true); await submit(); assert.equal(calls.length, 0);
  });

  for (const outcome of ['success', 'failure']) test(`A's late upload ${outcome} cannot affect B or other forms`, async () => {
    const { app, s, form, list, submit } = studio();
    const old = app.drop({ dataTransfer: { files: [file('old')] } }, 'main'), a = uploadRequest('old');
    const queued = app.upload(input('queue'), 'queue'), q = uploadRequest('queue');
    const switching = app.newConversation();
    request('/api/sessions').ok(session('B')); await switching;
    assert.equal(list().length, 0);
    form.prompt = 'B text';
    if (outcome === 'success') a.finish(); else a.fail();
    await old;
    assert.equal(s.error, ''); assert.equal(list().length, 0);
    const sending = submit(), sent = request(generate);
    assert.equal(sent.body.session_id, 'B'); checkPayload(sent.body, 'B text', []);
    accept(sent, 'B'); await sending;
    q.finish(); await queued;
    s.queueForm.prompt = 'queued';
    const saving = app.addGroup(), saved = request(groups);
    checkPayload(saved.body, 'queued', ['queue']); accept(saved); await saving;
  });

  test('Failed session switch keeps the original pending upload bound to A', async () => {
    const { app, s, submit } = studio();
    const old = app.upload(input('original'), 'main'), a = uploadRequest('original');
    const switching = app.newConversation(); request('/api/sessions').fail(); await switching;
    assert.equal(s.session.id, 'A');
    a.finish(); await old;
    const sending = submit(), sent = request(generate);
    assert.equal(sent.body.session_id, 'A'); checkPayload(sent.body, 'first', ['original']);
    accept(sent); await sending;
  });

  for (const mode of ['main', 'queue', 'task']) test(`${mode}: replacing a draft invalidates its pending upload`, async () => {
    const { app, s, target, url, submit } = studio(mode);
    const old = app.upload(input('stale'), target), a = uploadRequest('stale');
    const params = { model_name: model, image_size: '2K', prompt: 'replacement' };
    if (mode === 'task') {
      const loading = app.loadLastParamsToTask();
      request('/api/last_params', 'GET').ok({ exists: true, params }); await loading;
    } else {
      s.pngParams = params;
      s.pngReferences = [{ ...asset('restored'), selectedPath: path('restored'), exists: true }];
      if (mode === 'main') app.applyPng(); else await app.applyPngToQueue();
    }
    a.finish(); await old;
    const sending = submit(), sent = request(url);
    checkPayload(sent.body, 'replacement', mode === 'task' ? [] : ['restored']);
    accept(sent); await sending;
  });

  for (const mode of ['main', 'queue']) test(`${mode}: successful submission consumes only submitted attachments`, async () => {
    const { app, target, url, form, submit, list } = studio(mode);
    await attach(app, target, 'old');
    const first = submit(), sent = request(url);
    form.prompt = 'next';
    const next = app.upload(input('pending'), target), b = uploadRequest('pending');
    accept(sent); await first;
    assert.deepEqual(list().map(f => f.name), ['pending.png']);
    b.finish(); await next;
    const second = submit(), call = request(url);
    checkPayload(call.body, 'next', ['pending']); accept(call); await second;
    assert.equal(form.prompt, ''); assert.equal(list().length, 0);
  });

  test('Multi-prompt queue keeps edited lines across delayed save and retries unchanged failures', async () => {
    const { form, submit } = studio('queue');
    Object.assign(form, { queue_mode: 'prompts', prompt: '', prompts: 'one\ntwo' });
    const first = submit(), a = request(groups);
    assert.equal(a.body.prompts, 'one\ntwo');
    form.prompts = 'three\nfour'; accept(a); await first;
    const second = submit(), b = request(groups);
    assert.equal(b.body.prompts, 'three\nfour'); b.fail(); await second;
    const retry = submit(), c = request(groups);
    assert.deepEqual(c.body, b.body); accept(c); await retry;
    assert.equal(form.prompts, '');
  });

  for (const mode of ['main', 'queue', 'batch']) test(`${mode}: same prompt deliberately entered again can be sent after success`, async () => {
    const { form, submit, url, s } = studio(mode);
    const first = submit(), a = request(url);
    form.prompt = ''; form.prompt = 'first';
    accept(a); await first;
    if (mode === 'batch') assert.equal(s.view, 'chat');
    const repeat = submit(), b = request(url);
    assert.deepEqual(b.body, a.body); accept(b); await repeat;
  });

  function editing() {
    const scene = studio();
    Object.assign(scene.form, { model_name: 'gpt-image-1', image_size: '1024x1024' });
    return scene;
  }
  function checkMask(call, mask, target) {
    assert.equal(call.body.params.openai_mask_path, mask ? path(mask) : '');
    assert.equal(call.body.params.openai_mask_target, target ? path(target) : '');
  }
  test('A mask started for the submitted base while awaiting success keeps that base alone', async () => {
    const { app, submit, form, disabled } = editing();
    await attach(app, 'main', 'base'); await attach(app, 'main', 'other');
    const first = submit(), a = request(generate);
    form.prompt = 'next';
    const pending = app.uploadMask(input('mask')), upload = uploadRequest('mask');
    accept(a); await first;
    assert.equal(disabled(), true); upload.finish(); await pending;
    const next = submit(), b = request(generate);
    checkPayload(b.body, 'next', ['base']); checkMask(b, 'mask', 'base');
    accept(b); await next;
  });

  test('Mask finishing before the base stays bound to its reserved slot', async () => {
    const { app, submit, disabled } = editing();
    const base = app.upload(input('base'), 'main'), a = uploadRequest('base');
    await attach(app, 'main', 'other');
    const mask = app.uploadMask(input('mask')); uploadRequest('mask').finish(); await mask;
    assert.equal(disabled(), true); await shortcut(app);
    a.finish(); await base;
    const sending = submit(), sent = request(generate);
    checkPayload(sent.body, 'first', ['base', 'other']); checkMask(sent, 'mask', 'base');
    accept(sent); await sending;
  });

  test('Failed mask blocks both send paths and retry retains the selected second target', async () => {
    const { app, s, form, submit, disabled } = editing();
    await attach(app, 'main', 'a'); await attach(app, 'main', 'b');
    const original = app.uploadMask(input('old')); uploadRequest('old').finish(); await original;
    form.openai_mask_target = path('b'); app.maskTargetChanged();
    const pending = app.uploadMask(input('mask')), upload = uploadRequest('mask');
    assert.equal(disabled(), true); await submit(); await shortcut(app);
    upload.fail(); await pending;
    assert.equal(s.maskUpload.status, 'failed'); assert.equal(disabled(), true);
    await submit(); await shortcut(app); assert.equal(calls.length, 0);
    const retry = app.retryMask(); uploadRequest('mask').finish(); await retry;
    const sending = submit(), sent = request(generate);
    checkMask(sent, 'mask', 'b'); accept(sent); await sending;
    assert.equal(form.openai_mask_path, ''); assert.equal(form.openai_mask_target, '');
  });

  for (const action of ['remove', 'clear', 'switch', 'replace', 'png']) test(`Late mask after ${action} never binds to an unintended target`, async () => {
    const { app, form, submit, s } = editing();
    await attach(app, 'main', 'base'); await attach(app, 'main', 'other');
    const old = app.uploadMask(input('old')), stale = uploadRequest('old');
    let expected = ['base', 'other'];
    if (action === 'remove') {
      app.removeAttachment('main', path('base')); expected = ['other'];
    } else if (action === 'clear') app.clearMask();
    else if (action === 'switch') {
      const switching = app.newConversation(); request('/api/sessions').ok(session('B')); await switching;
      form.prompt = 'first'; await attach(app, 'main', 'new'); expected = ['new'];
    } else if (action === 'png') {
      s.pngParams = { ...form }; s.pngReferences = [{ ...asset('base'), exists: true }];
      app.applyPng(); expected = ['base'];
    } else {
      const fresh = app.uploadMask(input('fresh')); uploadRequest('fresh').finish(); await fresh;
    }
    stale.finish(); await old;
    const sending = submit(), sent = request(generate);
    checkPayload(sent.body, 'first', expected);
    if (action === 'replace') checkMask(sent, 'fresh', 'base'); else checkMask(sent);
    accept(sent, s.session.id); await sending;
  });

  for (const outcome of ['success', 'failure']) test(`Delayed ${outcome} preserves the next mask and reference`, async () => {
    const { app, form, submit, list } = editing();
    await attach(app, 'main', 'old');
    const original = app.uploadMask(input('first-mask')); uploadRequest('first-mask').finish(); await original;
    const first = submit(), a = request(generate); checkMask(a, 'first-mask', 'old');
    form.prompt = 'next'; if (list().length) app.removeAttachment('main', path('old'));
    await attach(app, 'main', 'new');
    const fresh = app.uploadMask(input('next-mask')); uploadRequest('next-mask').finish(); await fresh;
    if (outcome === 'success') accept(a); else a.fail();
    await first;
    const next = submit(), b = request(generate);
    checkPayload(b.body, 'next', ['new']); checkMask(b, 'next-mask', 'new');
    accept(b); await next;
  });

  test('Custom size accepts normalized Vertex NB3 GENERATE dimensions and rejects invalid replacements', async () => {
    const { app, s, form, submit } = studio();
    s.boot = { keys: { vertex: true } }; form.nano_banana_task = 'GENERATE';
    s.customSizeDraft = ' 1024 × 768 '; app.applyCustomSize();
    assert.equal(form.image_size, '1024x768');
    for (const invalid of ['0x1024', '128x128', '4096x4096', '4096x128', '1024xabc']) {
      s.customSizeDraft = invalid; app.applyCustomSize();
      assert.equal(form.image_size, '1024x768'); assert.ok(s.error);
    }
    const sending = submit(), call = request(generate);
    assert.equal(call.body.params.image_size, '1024x768'); accept(call); await sending;
  });

  test('Custom size cannot override a preset outside Vertex NB3 GENERATE automatic mode', () => {
    for (const [vertex, name, task, mode] of [[false, model, 'GENERATE', 'auto'], [true, 'gpt-image-1', 'GENERATE', 'auto'],
      [true, model, 'UPSCALE', 'auto'], [true, model, 'GENERATE', 'batch'], [true, model, 'GENERATE', 'background']]) {
      const { app, s, form } = studio();
      s.boot = { keys: { vertex } }; s.request_mode = mode;
      Object.assign(form, { model_name: name, nano_banana_task: task });
      s.customSizeDraft = '1024x768'; app.applyCustomSize();
      assert.equal(form.image_size, '2K');
    }
  });
});
