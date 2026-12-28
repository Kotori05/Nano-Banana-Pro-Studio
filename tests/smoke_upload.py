"""Offline R10 integration smoke. Run `python tests/smoke_upload.py`.

Requires the Studio dependencies and Node 22.8+ on PATH or in NODE.
Uses a disposable working directory, loopback HTTP and fake credentials.
"""
import base64
from contextlib import closing, contextmanager
import io
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import httpx
from PIL import Image
import uvicorn


HERE = Path(__file__).resolve().parent


def equal(actual, expected):
    if actual != expected:
        raise AssertionError(f'{actual!r} != {expected!r}')


def offline(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        host = args[1][0] if event == 'socket.connect' else args[0]
        if host not in ('127.0.0.1', '::1', 'localhost', None):
            raise PermissionError('External network disabled for upload smoke')


@contextmanager
def running(app):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level='warning', ws='none'))
        thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 30
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError('FastAPI startup failed')
                time.sleep(0.05)
            yield f'http://127.0.0.1:{sock.getsockname()[1]}'
        finally:
            server.should_exit = True
            thread.join(15)
            equal(thread.is_alive(), False)


def names(paths):
    result = []
    for path in paths:
        image = Path(path).resolve(strict=True)
        equal(image.parent, Path.cwd() / 'uploads')
        result.append(image.name.split('_', 1)[1])
    return result


def verify(db, starts):
    # Read through a separate connection after application shutdown.
    with closing(sqlite3.connect(db)) as conn:
        jobs = conn.execute('SELECT id, request_json FROM jobs').fetchall()
        groups = json.loads(conn.execute(
            "SELECT value_json FROM workspace_kv WHERE key='queue_groups'").fetchone()[0])
    equal(sorted(c.args[0] for c in starts.call_args_list), sorted(job for job, _ in jobs))
    requests = [json.loads(raw) for _, raw in jobs]
    actual = []
    for request in requests:
        params = request['items'][0]['params']
        equal(params['extra']['user_images'], request['references'])
        actual.append((params['prompt'], names(request['references'])))
    equal(sorted(actual), [('B text', []), ('background', ['task1.png', 'task2.png']),
                           ('main', ['main1.png', 'main2.png'])])
    equal(sorted((g['prompt'], names(g['ref_images'])) for g in groups), [
        ('batch', ['batch.png']), ('queue', ['queue1.png', 'queue2.png']),
        ('queue next', ['queue3.png'])])
    session = Path('exports') / Path('session-id').read_text(encoding='ascii') / 'session.json'
    messages = json.loads(session.read_text(encoding='utf-8'))['messages']
    equal([(m['text'], names(m['images'])) for m in messages if m['role'] == 'user'],
          [('B text', []), ('main', ['main1.png', 'main2.png']),
           ('edit', ['other.png', 'target.png'])])
    print('PASS: isolated session, 3 SQLite jobs, 3 queue drafts, no worker launched')


def exercise(node):
    from nbp.web_app import create_web_app
    from nbp.queue_service import QueueService
    from nbp.task_runtime import TaskRuntime

    colors = {'target': (255, 0, 0, 255), 'other': (0, 255, 0, 255), 'mask': (0, 0, 255, 0)}
    for name, color in colors.items():
        Image.new('RGBA', (64, 64), color).save(name + '.png')

    async def edit(url, *, headers, data, files):
        equal(url, 'https://api.openai.com/v1/images/edits')
        equal(data['prompt'].splitlines()[-1], 'edit')
        received = []
        for field, (_, content, _) in files:
            with Image.open(io.BytesIO(content)) as im:
                received.append((field, im.convert('RGBA').getpixel((0, 0))))
        equal(received, [('image[]', colors['target']), ('image[]', colors['other']),
                         ('mask', colors['mask'])])
        encoded = base64.b64encode(Path('target.png').read_bytes()).decode('ascii')
        return httpx.Response(200, json={'data': [{'b64_json': encoded}]})

    with (
        patch.object(TaskRuntime, '_start') as starts,
        patch.object(QueueService, 'ensure_running') as runners,
        patch.object(QueueService, 'start_group') as groups,
        patch.object(httpx.AsyncClient, 'post', side_effect=edit) as edits,
    ):
        app = create_web_app()
        studio = app.state.studio
        db = studio.runtime.store.path
        equal(db.parent, Path.cwd() / 'state')
        with (
            patch.object(studio.generation, 'generate', side_effect=AssertionError('unexpected direct call')) as direct,
            running(app) as origin,
        ):
            print('Offline smoke: provider SEND/RECV logs use mocked HTTP responses.', flush=True)
            subprocess.run([node, str(HERE / 'smoke_upload.cjs'), origin], check=True, timeout=90)
        runners.assert_not_called()
        groups.assert_not_called()
        direct.assert_not_called()
        edits.assert_awaited_once()
        verify(db, starts)


def main():
    node = shutil.which(os.environ.get('NODE') or 'node')
    if not node:
        raise SystemExit('Set NODE to a Node 22.8+ executable or add it to PATH')
    node = str(Path(node).resolve())
    sys.addaudithook(offline)
    sys.path.insert(0, str(HERE.parent))
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='studio upload ') as tmp:
        os.chdir(tmp)
        try:
            for key in list(os.environ):
                if key.upper().startswith(('GOOGLE_', 'OPENAI_', 'GEMINI_', 'BANANA_', 'NODE_', 'HF_', 'GRADIO_')):
                    del os.environ[key]
            os.environ.update(BANANA_STUDIO_STATE_DIR=str(Path.cwd() / 'state'),
                              GRADIO_ANALYTICS_ENABLED='False', HF_HUB_OFFLINE='1', NO_PROXY='*')
            exercise(node)
        finally:
            os.chdir(cwd)


if __name__ == '__main__':
    main()
