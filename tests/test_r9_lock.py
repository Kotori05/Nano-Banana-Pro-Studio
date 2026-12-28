"""Offline single-writer and damaged draft regressions."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from nbp.studio_lock import StudioBusy
from nbp.task_store import TaskStore
from nbp.web_app import WebStudio, create_web_app
from nbp.version import VERSION


def add_draft(client, prompt):
    response = client.post('/api/queue/groups', json={
        'prompt': prompt, 'count': 1, 'strategy': '仅参数变化', 'model': 'gemini-nano-banana-3',
        'params': {'model_name': 'gemini-nano-banana-3', 'image_size': '2K', 'aspect_ratio': '16:9'}})
    assert response.status_code == 200, response.text
    return response.json()['groups'][-1]['id']


def hold_writer():
    studio = WebStudio(port=18761)
    client = TestClient(create_web_app(studio))
    gid = add_draft(client, 'before-crash')
    with patch.object(studio.runtime, '_start') as start:
        result = client.post(f'/api/queue/{gid}/batch', json={'google_key': 'offline-only'})
        assert result.status_code == 200, result.text
        start.assert_called_once()
        Path('ready').write_text(gid, encoding='utf-8')
        # A Windows venv executable may be only a launcher. Crash the owner
        # itself without running atexit or releasing the lock explicitly.
        deadline = time.monotonic() + 60
        while not Path('crash').exists() and time.monotonic() < deadline:
            time.sleep(.05)
        os._exit(17)


class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='离线 R9 ')
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.root = Path.cwd()
        self.state = self.root / 'state'
        env = patch.dict(os.environ, BANANA_STUDIO_STATE_DIR=str(self.state),
                         GOOGLE_API_KEY='', GOOGLE_CLOUD_API_KEY='', GEMINI_API_KEY='', OPENAI_API_KEY='')
        env.start()
        self.addCleanup(env.stop)

    def test_same_process_and_partial_startup_cleanup(self):
        active = WebStudio(port=18762)
        stale = TestClient(create_web_app(active))
        try:
            with self.assertRaisesRegex(StudioBusy, '127.0.0.1:18762'):
                WebStudio()
            with patch.dict(os.environ, BANANA_STUDIO_STATE_DIR=str(self.root / 'other')):
                with self.assertRaises(StudioBusy):
                    WebStudio()
        finally:
            active.close()
        with patch.object(WebStudio, '_restore_queue', side_effect=RuntimeError('startup')):
            with self.assertRaisesRegex(RuntimeError, 'startup'):
                WebStudio()
        with TestClient(create_web_app()) as client:
            self.assertEqual(client.get('/api/health').status_code, 200)
            self.assertEqual(stale.post('/api/queue/groups', json={}).status_code, 503)
        WebStudio().close()

    def test_launcher_conflict_and_failed_run_cleanup(self):
        import launch
        with patch.object(launch, '__file__', str(self.root / 'launch.py')), \
                patch.object(launch, 'find_free_port', return_value=18762), \
                patch.object(launch, 'load_google_api_key_from_file'), \
                patch.object(launch, 'load_openai_api_key_from_file'), \
                patch.object(launch.sys, 'argv', ['launch.py']), \
                patch.object(launch.asyncio, 'set_event_loop_policy'), \
                patch('uvicorn.run', side_effect=RuntimeError('server startup failed')) as run:
            active = WebStudio(port=18763)
            try:
                with self.assertRaisesRegex(SystemExit, '127.0.0.1:18763'):
                    launch.main()
                run.assert_not_called()
            finally:
                active.close()
            with self.assertRaisesRegex(RuntimeError, 'server startup failed'):
                launch.main()
            WebStudio().close()

    def test_two_processes_shared_state_and_crash(self):
        script = Path(__file__).resolve()
        env = dict(os.environ, PYTHONPATH=str(script.parents[1]) + os.pathsep + os.getenv('PYTHONPATH', ''))
        process = subprocess.Popen([sys.executable, str(script), '--hold'], env=env)
        try:
            deadline = time.monotonic() + 35
            ready = self.root / 'ready'
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertTrue(ready.exists(), process.poll())
            with self.assertRaisesRegex(StudioBusy, '127.0.0.1:18761'):
                WebStudio()
            other = self.root / 'other installation'
            other.mkdir()
            os.chdir(other)
            with self.assertRaisesRegex(StudioBusy, '127.0.0.1:18761'):
                WebStudio()
            with patch.dict(os.environ, BANANA_STUDIO_STATE_DIR=str(other / 'isolated')):
                WebStudio().close()
        finally:
            (self.root / 'crash').touch()
            self.assertEqual(process.wait(timeout=45), 17)
        gid = ready.read_text(encoding='utf-8')
        with patch('nbp.task_runtime.TaskRuntime._start') as start, TestClient(create_web_app()) as client:
            response = client.post(f'/api/queue/{gid}/batch', json={'google_key': 'offline-only'})
            self.assertEqual(response.status_code, 409, response.text)
            new = add_draft(client, 'after-crash')
            self.assertEqual([g['id'] for g in TaskStore().get_workspace_value('queue_groups')], [gid, new])
            self.assertEqual(len(TaskStore().list()), 1)
            start.assert_not_called()

    def test_damaged_records_survive_writes_and_restarts(self):
        store = TaskStore()
        with TestClient(create_web_app()) as client:
            good = add_draft(client, 'good')
        bad = {'id': 'R7', 'base_params': {'top_k': None, 'extra': {'accessToken': 'nested-secret'}},
               'api_key': 'old-secret', 'items': [], 'prompt': 'keep this draft', 'future_field': {'v': 2}}
        bad_item = {'id': 'bad-item', 'items': [{'params': {'top_p': 'old-secret'}}],
                    'openai_api_key': 'old-secret', 'headers': {'Authorization': 'hidden-value'}}
        store.set_workspace_value('queue_groups', [bad, *store.get_workspace_value('queue_groups'), bad_item])
        expected = [good]
        for i in range(3):
            with patch('nbp.task_runtime.TaskRuntime._start') as start, TestClient(create_web_app()) as client:
                info = client.get('/api/bootstrap').json()
                self.assertEqual(info['version'], VERSION)
                self.assertEqual([e['id'] for e in info['queue_recovery']], ['R7', 'bad-item'])
                self.assertIn('base_params.top_k', info['queue_recovery'][0]['reason'])
                self.assertIn('items[0].params.top_p', info['queue_recovery'][1]['reason'])
                self.assertEqual([g['id'] for g in client.get('/api/queue').json()['groups']], expected)
                expected.append(add_draft(client, f'new {i}'))
                result = client.get('/api/queue/recovery.json')
                self.assertIn('attachment', result.headers['content-disposition'])
                record = result.json()[0]['record']
                self.assertIsNone(record['base_params']['top_k'])
                self.assertEqual(record['prompt'], 'keep this draft')
                self.assertEqual(record['future_field'], {'v': 2})
                for secret in ('old-secret', bad['base_params']['extra']['accessToken'], bad_item['headers']['Authorization']):
                    self.assertNotIn(secret, result.text + json.dumps(info) + json.dumps(store.get_workspace_value('queue_groups')))
                start.assert_not_called()

    def test_unreadable_snapshot_is_not_replaced_by_empty_list(self):
        store = TaskStore()
        conn = sqlite3.connect(store.path)
        try:
            conn.execute("INSERT INTO workspace_kv VALUES('queue_groups', 'broken')")
            conn.commit()
            with self.assertRaises(json.JSONDecodeError):
                WebStudio()
            self.assertEqual(conn.execute("SELECT value_json FROM workspace_kv WHERE key='queue_groups'").fetchone()[0], 'broken')
        finally:
            conn.close()

    def test_incomplete_groups_remain_quarantined(self):
        store = TaskStore()
        with TestClient(create_web_app()) as client:
            good = add_draft(client, 'survivor')
        original, = store.get_workspace_value('queue_groups')
        groups = [original, dict(original, id='empty', items=[])]
        for field in ('status', 'total_count', 'prompt', 'result_count', 'done_count', 'base_params'):
            draft = dict(original, id=field)
            draft.pop(field)
            groups.append(draft)
        store.set_workspace_value('queue_groups', groups)
        for _ in range(2):
            with TestClient(create_web_app()) as client:
                self.assertEqual([g['id'] for g in client.get('/api/queue').json()['groups']], [good])
                self.assertEqual(len(client.get('/api/queue/recovery.json').json()), len(groups) - 1)

    def test_close_timeout_retains_lock_until_last_worker(self):
        studio = WebStudio()
        release = threading.Event()
        worker = threading.Thread(target=release.wait, args=(5,))
        studio.queue._runners.append(worker)
        worker.start()
        try:
            studio.close(timeout=0)
            with self.assertRaises(StudioBusy):
                WebStudio()
        finally:
            release.set()
            worker.join()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                WebStudio().close()
                return
            except StudioBusy:
                time.sleep(.01)
        self.fail('Ownership not released after worker exited')


if __name__ == '__main__':
    if '--hold' in sys.argv:
        hold_writer()
    else:
        unittest.main()
