// Invoked by smoke_upload.py in a disposable directory. No npm dependencies.
const assert = require('node:assert/strict');
const { readFileSync, writeFileSync } = require('node:fs');
const origin = process.argv[2];
assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
const http = globalThis.fetch;
const upload = '/api/uploads', generate = '/api/generate', save = '/api/queue/groups';
const submissions = [];
let gate;

// Delay delivery only after FastAPI has handled a request. Failed cases send
// invalid input to the real endpoint and hold its HTTP error the same way.
globalThis.fetch = async (path, options = {}) => {
  const url = new URL(path, origin);
  assert.equal(url.origin, origin);
  const held = gate?.path === path ? gate : null;
  if (held) gate = null;
  if ([generate, save, '/api/tasks/background'].includes(path)) {
    submissions.push(JSON.parse(options.body));
  }
  if (held?.fail) options.body = path === upload ? new FormData() : JSON.stringify({ images: ['uploads/missing.png'] });
  const response = await http(url, { ...options, redirect: 'error' });
  if (held) {
    held.ready.resolve(response);
    await held.release.promise;
  }
  return response;
};

async function delay(path, action, fail = false) {
  assert.ok(!gate);
  const hold = gate = { path, fail, ready: Promise.withResolvers(), release: Promise.withResolvers() };
  const pending = action();
  const response = await Promise.race([hold.ready.promise, pending]);
  assert.ok(response instanceof Response, `${path} was not called`);
  assert.equal(response.ok, !fail, `${path}: ${await response.clone().text()}`);
  return () => { hold.release.resolve(); return pending; };
}

const input = name => ({ target: { files: [new File([
  readFileSync(['target', 'mask'].includes(name) ? `${name}.png` : 'other.png'),
], `${name}.png`, { type: 'image/png' })] } });

async function main() {
  const { useStudio } = await import('../web/js/useStudio.js');
  globalThis.document = { querySelectorAll: () => [], querySelector: () => null };
  Object.defineProperty(globalThis, 'localStorage', { value: { setItem() {} }, configurable: true });
  const app = useStudio(), s = app.state;
  const pick = (kind, name) => app.upload(input(name), kind);
  const drop = (kind, name) => app.drop({ dataTransfer: input(name).target }, kind);
  const files = kind => app.attachmentList(kind);
  const paths = kind => files(kind).map(f => f.path);
  const remove = kind => app.removeAttachment(kind, paths(kind)[0]);
  const blocked = async submit => {
    const count = submissions.length;
    await submit();
    assert.equal(submissions.length, count, 'unexpected duplicate or incomplete request');
  };
  s.googleKey = s.openaiKey = 'offline-fake';
  s.boot = await (await fetch('/api/bootstrap')).json();
  Object.assign(s.params, s.boot.defaults, { model_name: 'gemini-nano-banana-3', image_size: '2K' });
  await app.newConversation();
  const a = s.session.id;
  const old = await delay(upload, () => drop('main', 'old'));
  await app.newConversation();
  assert.ok(a && s.session.id && a !== s.session.id, s.error);
  writeFileSync('session-id', s.session.id);
  await old();
  assert.deepEqual(paths('main'), []);
  s.params.prompt = 'B text';
  await app.send();
  assert.deepEqual(s.session.messages[0]?.images, [], s.error);
  console.log('PASS: late A drop excluded from B');

  for (const [kind, form, submit, endpoint] of [
    ['main', s.params, app.send, generate], ['queue', s.queueForm, app.addGroup, save],
    ['task', s.taskForm, app.submitBackground, '/api/tasks/background'],
  ]) {
    form.prompt = kind === 'task' ? 'background' : kind;
    const first = await delay(upload, () => pick(kind, kind + '1'));
    await blocked(submit);
    await drop(kind, kind + '2');
    await first();
    assert.deepEqual(files(kind).map(f => f.name), [`${kind}1.png`, `${kind}2.png`]);
    const refs = paths(kind);
    const done = await delay(endpoint, submit);
    await blocked(submit);
    assert.deepEqual(submissions.at(-1).images, refs);
    if (kind !== 'task') {
      form.prompt = `${kind} next`;
      await pick(kind, kind + '3');
    }
    await done();
    assert.deepEqual(files(kind).map(f => f.name), kind === 'task' ? [] : [`${kind}3.png`]);
    if (kind !== 'task') assert.equal(form.prompt, `${kind} next`);
  }
  console.log('PASS: reversed click/drop batches, pending guards, duplicate guards, new drafts');

  const failedQueue = await delay(save, app.addGroup, true);
  s.queueForm.prompt = 'changed';
  await pick('queue', 'queue4');
  await failedQueue();
  assert.equal(s.queueForm.prompt, 'changed');
  assert.deepEqual(s.queueAttachments.map(f => f.name), ['queue3.png', 'queue4.png']);
  app.removeAttachment('queue', paths('queue')[1]);
  s.queueForm.prompt = 'queue next';
  await app.addGroup();
  assert.equal(s.queueAttachments.length, 0, s.error);

  remove('main');
  s.request_mode = 'batch';
  s.params.prompt = 'batch';
  const failedUpload = await delay(upload, () => pick('main', 'batch'), true);
  await failedUpload();
  await blocked(app.send);
  await app.retryAttachment('main', paths('main')[0]);
  const batch = await delay(save, app.send);
  await blocked(app.send);
  await batch();
  console.log('PASS: queue rejection and deliberate resave, upload retry, single Batch draft');

  s.request_mode = 'auto';
  s.view = 'chat';
  if (s.attachments.length) remove('main');
  Object.assign(s.params, { model_name: 'gpt-image-2', image_size: '1K', prompt: 'rejected' });
  const rejected = await delay(generate, app.send, true);
  s.params.prompt = 'edit';
  await drop('main', 'other');
  await pick('main', 'target');
  s.params.openai_mask_target = paths('main')[1];
  app.maskTargetChanged();
  const mask = await delay(upload, () => app.uploadMask(input('mask')));
  await drop('main', 'removed');
  app.removeAttachment('main', paths('main')[2]);
  await mask();
  await rejected();
  assert.equal(s.params.prompt, 'edit');
  assert.equal(s.params.openai_mask_target, paths('main')[1]);
  assert.match(s.params.openai_mask_path, /_mask\.png$/);
  const edit = await delay(generate, app.send);
  s.params.prompt = 'later';
  await pick('main', 'later');
  s.params.openai_mask_target = paths('main').at(-1);
  app.maskTargetChanged();
  const lateMask = await delay(upload, () => app.uploadMask(input('mask')));
  await edit();
  await lateMask();
  assert.equal(s.params.prompt, 'later');
  assert.deepEqual(s.attachments.map(f => f.name), ['later.png']);
  assert.equal(s.params.openai_mask_target, paths('main')[0]);
  assert.match(s.params.openai_mask_path, /_mask\.png$/);
  console.log('PASS: new masks survive failure and success, selected target uploaded first');

  const output = s.session.messages.at(-1).images[0];
  const png = new File([readFileSync(output)], 'result.png', { type: 'image/png' });
  await app.uploadPng({ target: { files: [png] } });
  assert.equal(s.pngParams?.prompt, 'edit', s.error);
  const stale = await delay(upload, () => pick('main', 'stale'));
  app.applyPng();
  await stale();
  assert.equal(s.params.prompt, 'edit');
  assert.deepEqual(paths('main'), submissions.at(-1).images);
  assert.ok(!s.params.openai_mask_path && !s.params.openai_mask_target);
  console.log('PASS: actual output PNG restores original reference order, excludes stale upload');
}

main().catch(error => { console.error(error); process.exitCode = 1; });
