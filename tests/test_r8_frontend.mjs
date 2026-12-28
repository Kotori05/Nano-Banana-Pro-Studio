// node --test --test-isolation=none tests/test_r8_frontend.mjs (Node 22.8+)
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { compile } from '../web/vendor/vue.esm-browser.prod.js';
import { test, afterEach } from 'node:test';
import { setImmediate as tick } from 'node:timers/promises';
import { useStudio } from '../web/js/useStudio.js';

// Leave Vue's reactivity, FormData and the actual API wrappers intact.
globalThis.document = { querySelectorAll: () => [], querySelector: () => null };
const calls = [];
globalThis.fetch = (url, { body }) => {
  const { promise, resolve } = Promise.withResolvers();
  calls.push({ url, body: body instanceof FormData ? body.get('files').name : JSON.parse(body),
    ok: data => resolve(Response.json(data)),
    fail: detail => resolve(Response.json({ detail }, { status: 422 })) });
  return promise;
};
function request(url) {
  const call = calls.shift();
  assert.equal(call?.url, url);
  return call;
}
afterEach(() => assert.deepEqual(calls.map(c => c.url), []));

const model = 'gemini-nano-banana-3';
const file = id => new File([id], `${id}.png`, { type: 'image/png' });
const upload = (app, id) => app.uploadPng({ target: { files: [file(id)] } });
const uploaded = id => ({ files: [{ name: `${id}.png`, path: `in/${id}.png`, url: `/preview/${id}` }] });
const parsed = id => ({ raw: `raw ${id}`, params: { prompt: id, model_name: model, image_size: '1K' },
  references: [{ exists: true, path: `${id}.png` }, { exists: true, requires_confirm: true,
    candidates: [{ path: `${id}-1.png` }, { path: `${id}-2.png` }] }], missing_references: [`lost-${id}`] });
async function finishUpload(id) {
  const call = request('/api/uploads');
  assert.equal(call.body, `${id}.png`);
  call.ok(uploaded(id));
  await tick();
  const read = request('/api/png/read');
  assert.equal(read.body.path, `in/${id}.png`);
  return read;
}
function checkCurrent(s, id) {
  assert.equal(s.pngBusy, false);
  assert.equal(s.pngInputPath, `in/${id}.png`);
  assert.equal(s.pngFileName, `${id}.png`);
  assert.equal(s.pngPreviewUrl, `/preview/${id}`);
  assert.equal(s.pngRaw, `raw ${id}`);
  assert.deepEqual(s.pngParams, parsed(id).params);
  assert.deepEqual(s.pngMissingRefs, [`lost-${id}`]);
  assert.equal(s.pngReferences[0].path, `${id}.png`);
  assert.equal(s.error, '');
}

test('Vue renders both PNG apply buttons disabled until the current read succeeds', () => {
  const html = readFileSync(new URL('../web/index.html', import.meta.url), 'utf8');
  const start = html.lastIndexOf('<div', html.indexOf('@click="readPng"'));
  const render = compile(html.slice(start, html.indexOf('</div>', start) + 6));
  const app = useStudio();
  const disabled = () => render(app, []).children.map(button => button.props.disabled);
  assert.deepEqual(disabled(), [true, true, true]);
  app.state.pngInputPath = 'A.png';
  assert.deepEqual(disabled(), [false, true, true]);
  app.state.pngParams = parsed('A').params;
  assert.deepEqual(disabled(), [false, false, false]);
  app.state.pngBusy = true;
  assert.deepEqual(disabled(), [true, true, true]);
});

for (const stage of ['upload', 'read']) for (const outcome of ['ok', 'fail']) {
  test(`stale ${stage} ${outcome} cannot change B's preview, confirmation or either request`, async () => {
    const app = useStudio(), s = app.state;
    const first = app.dropPng({ dataTransfer: { files: [file('A'), file('ignored')] } });
    const old = stage === 'upload' ? request('/api/uploads') : await finishUpload('A');
    const latest = upload(app, 'B');
    (await finishUpload('B')).ok(parsed('B'));
    await latest;
    checkCurrent(s, 'B');
    assert.equal(app.pngPendingConfirmCount(), 1);
    app.selectPngRefCandidate(s.pngReferences[1], 'B-2.png');
    const status = s.status;
    if (outcome === 'fail') old.fail('stale');
    else old.ok(stage === 'upload' ? uploaded('A') : parsed('A'));
    await first;
    checkCurrent(s, 'B');
    assert.equal(s.status, status);
    assert.equal(app.pngPendingConfirmCount(), 0);
    app.applyPng();
    const sending = app.send();
    const main = request('/api/generate');
    main.ok({ session: { id: 'new' } });
    await sending;
    await app.applyPngToQueue();
    const saving = app.addGroup();
    const group = request('/api/queue/groups');
    group.ok({ groups: [] });
    await saving;
    for (const { body } of [main, group]) {
      assert.equal(body.prompt, 'B');
      assert.equal(body.params.prompt, 'B');
      assert.deepEqual(body.images, ['B.png', 'B-2.png']);
    }
  });
}

test('new selection, stale completion while busy and failed reread invalidate both apply actions', async () => {
  const app = useStudio(), s = app.state;
  s.view = 'png';
  const first = upload(app, 'A');
  (await finishUpload('A')).ok(parsed('A'));
  await first;
  app.selectPngRefCandidate(s.pngReferences[1], 'A-1.png');
  async function blocked(busy) {
    assert.equal(s.pngBusy, busy);
    assert.equal(s.pngParams, null);
    assert.equal(s.pngRaw, '');
    assert.deepEqual(s.pngReferences, []);
    assert.deepEqual(s.pngMissingRefs, []);
    app.applyPng();
    await app.applyPngToQueue();
    assert.equal(s.view, 'png');
    assert.deepEqual(s.attachments, []);
    assert.deepEqual(s.queueAttachments, []);
  }
  const prior = app.readPng();
  const stale = request('/api/png/read');
  const latest = upload(app, 'B');
  assert.equal(s.pngPreviewUrl, '');
  await blocked(true);
  const b = await finishUpload('B');
  stale.fail('stale');
  await prior;
  await blocked(true);
  assert.equal(s.error, '');
  b.ok(parsed('B'));
  await latest;
  checkCurrent(s, 'B');
  assert.equal(app.pngPendingConfirmCount(), 1);
  const retry = app.readPng();
  await blocked(true);
  request('/api/png/read').fail('broken');
  await retry;
  assert.match(s.error, /broken/);
  assert.equal(s.pngInputPath, 'in/B.png');
  await blocked(false);
  const failed = upload(app, 'C');
  request('/api/uploads').fail('upload refused');
  await failed;
  assert.match(s.error, /upload refused/);
  assert.equal(s.pngInputPath, '');
  await blocked(false);
});

for (const enabled of [false, true]) test(`PNG history notice matches include_history=${enabled}`, async () => {
  const app = useStudio(), s = app.state;
  s.includeHistory = enabled;
  const reading = upload(app, 'A');
  (await finishUpload('A')).ok(parsed('A'));
  await reading;
  app.applyPng();
  assert.match(s.status, enabled ? /携带历史消息已开启/ : /携带历史消息已关闭/);
  const sending = app.send();
  const call = request('/api/generate');
  assert.equal(call.body.include_history, enabled);
  assert.deepEqual(call.body.images, ['A.png']);
  call.ok({ session: { id: 'new' } });
  await sending;
});

test('NB3 search blocks Batch for the selected saved group only, preserving normal queue actions', async () => {
  const app = useStudio(), s = app.state;
  s.selectedGroup = 'g';
  for (const [web, images] of [[true, false], [false, true], [true, true], [false, false]]) {
    s.queueData.groups = [{ id: 'g', model, enable_search: web, nano_banana_search_images: images }];
    s.queueForm.enable_search = !web;
    assert.equal(app.selectedBatchHasSearch(), web || images);
    const submit = app.submitGroupBatch();
    if (!(web || images)) request('/api/queue/g/batch').ok({ groups: [], message: 'ok' });
    await submit;
    if (web || images) assert.match(s.error, /NB3 Batch.*普通队列/);
  }
  s.queueData.groups = [{ id: 'g', model, item_details: [{ model, search_images: true }] }];
  assert.equal(app.selectedBatchHasSearch(), true);
  for (const action of ['resume', 'abort']) {
    const running = app.queueAction(action);
    request('/api/queue/g/action').ok({ groups: s.queueData.groups });
    await running;
  }
  assert.match(s.status, /已发出.*计费/);
});
