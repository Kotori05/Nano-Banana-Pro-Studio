"""Offline Windows smoke test. Run with the freshly installed venv Python.

    python tests/smoke_release.py [path-to-unpacked-studio]

Only a disposable copy receives test data. No generation requests are made.
"""
from __future__ import annotations

import io
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from PIL import Image


def check(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def serve():
    def local_only(event, args):
        if event in ('socket.connect', 'socket.getaddrinfo'):
            host = args[1][0] if event == 'socket.connect' else args[0]
            if host not in ('127.0.0.1', '::1', 'localhost', None):
                raise PermissionError('Offline smoke test')

    sys.addaudithook(local_only)
    sys.path.insert(0, str(Path.cwd()))
    import launch
    import uvicorn

    # Keep the production launcher and lifespan. Choose an ephemeral port and
    # request a normal Uvicorn shutdown when the parent completes this phase.
    launch.find_free_port = lambda *args, **kwargs: int(sys.argv[2])
    run = uvicorn.Server.run

    def controlled_run(server, *args, **kwargs):
        def stop_on_signal():
            while not Path('stop-smoke').exists():
                time.sleep(0.1)
            server.should_exit = True

        threading.Thread(target=stop_on_signal, daemon=True).start()
        return run(server, *args, **kwargs)

    uvicorn.Server.run = controlled_run
    launch.main()


@contextmanager
def running(root):
    signal = root / 'stop-smoke'
    signal.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(
        ('GOOGLE_', 'OPENAI_', 'GEMINI_', 'BANANA_', 'PYTHON', 'HF_', 'GRADIO_'))}
    env.update(BANANA_STUDIO_STATE_DIR=str(root / 'state'), GRADIO_ANALYTICS_ENABLED='False',
               HF_HUB_OFFLINE='1', TEMP=str(root), TMP=str(root))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    cmd = [sys.executable, '-I', '-B', '-X', 'utf8', str(Path(__file__).resolve()), '--serve', str(port)]
    proc = subprocess.Popen(cmd, cwd=root, env=env)
    try:
        with httpx.Client(base_url=f'http://127.0.0.1:{port}', trust_env=False, timeout=60) as api:
            deadline = time.monotonic() + 60
            while True:
                check(proc.poll() is None, 'Launcher exited before readiness')
                try:
                    health = api.get('/api/health').raise_for_status().json()
                    break
                except httpx.ConnectError:
                    check(time.monotonic() < deadline, 'Launcher timeout')
                    time.sleep(0.2)
            check(health['ok'] and 'html' in api.get('/').raise_for_status().headers['content-type'], health)
            print('Ready:', health, flush=True)
            yield api
    finally:
        signal.touch()
        try:
            check(proc.wait(timeout=20) == 0, 'Launcher failed during shutdown')
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise


def plugins(api, root):
    sprite = Image.new('RGB', (128, 64), 'red')
    sprite.paste('blue', (64, 0, 128, 64))
    buf = io.BytesIO()
    sprite.save(buf, 'PNG')
    uploaded = api.post('/api/uploads', files={'files': ('sprite.png', buf.getvalue(), 'image/png')})
    path = uploaded.raise_for_status().json()['files'][0]['path']
    gif = api.post('/api/plugins/gif/convert', json={'path': path, 'rows': 1, 'cols': 2,
                   'duration': 100, 'loop': True}).raise_for_status().json()
    with Image.open(root / gif['path']) as im:
        check(im.format == 'GIF' and im.n_frames == 2 and im.size == (64, 64), gif)
        for i in range(2):
            im.seek(i)
            check(im.convert('RGB').getpixel((1, 1)) == sprite.getpixel((64*i+1, 1)), gif)
    print('GIF: 2 frames, 64x64, red then blue', flush=True)
    png = root / 'outputs' / 'smoke.png'
    source = sprite.resize((512, 256))
    source.save(png, compress_level=0)
    before = png.stat().st_size
    base = '/api/plugins/png-optimizer/'
    start = api.post(base + 'start', json={'folders': 'outputs', 'unmarked': True, 'level': 1})
    check(start.is_success, start.text)
    deadline = time.monotonic() + 90
    while True:
        result = api.get(base + 'status').raise_for_status().json()
        if not result['active']:
            break
        check(time.monotonic() < deadline, result)
        time.sleep(0.3)
    stats = result['stats'] or {}
    after = png.stat().st_size
    check(stats.get('optimized') == 1 and stats.get('failed') == 0 and after < before, result)
    with Image.open(png) as im:
        check(im.size == source.size and im.convert('RGBA').tobytes() == source.convert('RGBA').tobytes(),
              'PNG pixel mismatch')
    print(f'PNG: {before} -> {after} bytes, identical RGBA pixels', flush=True)


def main(src):
    check((src / 'tools' / 'oxipng.exe').is_file(), 'Missing Windows OxiPNG binary')
    with tempfile.TemporaryDirectory(prefix='r9 smoke 测试 ') as tmp:
        root = Path(tmp).resolve()
        for name in ('nbp', 'plugins', 'web', 'tools'):
            shutil.copytree(src / name, root / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for name in ('launch.py', 'nano_banana_pro.py', 'gemini_batch_progress.py', 'reencode_png.py'):
            shutil.copy2(src / name, root / name)
        with running(root) as api:
            session = api.post('/api/sessions').raise_for_status().json()
            check(session['id'] in session['markdown'], session)
            defaults = api.get('/api/bootstrap').raise_for_status().json()['defaults']
            draft = api.post('/api/queue/groups', json={'prompt': 'R9 离线草稿', 'count': 1, 'params': defaults})
            check(draft.is_success, draft.text)
            groups = draft.json()['groups']
            check(len(groups) == 1 and groups[0]['prompt'] == 'R9 离线草稿', groups)
        with running(root) as api:
            restored = api.get('/api/sessions/' + session['id']).raise_for_status().json()
            check(restored == session, restored)
            queue = api.get('/api/queue').raise_for_status().json()['groups']
            for key in ('id', 'prompt', 'status'):
                check(len(queue) == 1 and queue[0][key] == groups[0][key], queue)
            print('Restart OK:', session['id'], queue[0]['id'], queue[0]['status'], flush=True)
            plugins(api, root)
    print('PASS: Windows Studio offline smoke')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--serve']:
        serve()
    else:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
