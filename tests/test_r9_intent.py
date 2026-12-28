"""Offline background intent tests. Worker launch and accounting are intercepted."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from nbp.params import GenerationParams
from nbp.task_runtime import TaskRuntime
from nbp.task_store import TaskStore
from nbp.web_app import WebStudio, create_web_app


class BackgroundIntentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        cwd = Path.cwd()
        os.chdir(temp.name)
        self.addCleanup(os.chdir, cwd)
        self.db = Path(temp.name) / 'tasks.sqlite3'
        env = patch.dict(os.environ, {'BANANA_STUDIO_STATE_DIR': temp.name})
        env.start()
        self.addCleanup(env.stop)
        for name, target in [('start', 'TaskRuntime._start'), ('save', 'save_last_params'),
                             ('ledger', 'get_ledger')]:
            mock = patch('nbp.task_runtime.' + target)
            setattr(self, name, mock.start())
            self.addCleanup(mock.stop)
        self.charge = self.ledger.return_value.charge
        self.charge.return_value = 'offline-charge'
        self.body = {'params': {'model_name': 'gemini-nano-banana-3', 'image_size': '2K'},
                     'prompt': 'bird', 'operation_id': 'intent-1', 'google_key': 'offline-fake'}

    def client(self):
        studio = WebStudio()
        self.addCleanup(getattr(studio, 'close', studio.runtime.close))
        return TestClient(create_web_app(studio))

    def test_concurrent_claim_and_restart(self):
        runtimes = [TaskRuntime(TaskStore(self.db)) for _ in range(6)]
        for runtime in runtimes:
            self.addCleanup(runtime.close)
        ready = threading.Barrier(len(runtimes))

        def send(runtime):
            ready.wait(timeout=10)
            return runtime.submit('background', GenerationParams(prompt='bird'),
                                  google_key='offline-fake', operation_id='same-op')['id']

        with ThreadPoolExecutor(max_workers=len(runtimes)) as pool:
            ids = list(pool.map(send, runtimes))
        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(len(runtimes[0].store.list()), 1)
        self.start.assert_called_once_with(ids[0], 'offline-fake')
        runtimes[0].store.update(ids[0], status='completed', remote_id='remote-1')
        for runtime in runtimes:
            runtime.close()
        restarted = TaskRuntime(TaskStore(self.db))
        self.addCleanup(restarted.close)
        replay = restarted.submit('background', GenerationParams(prompt='bird'),
                                  google_key='rotated-fake', operation_id='same-op')
        self.assertEqual((replay['id'], replay['status'], replay['remote_id'], replay['ledger_key']),
                         (ids[0], 'completed', 'remote-1', 'offline-charge'))
        self.start.assert_called_once()
        self.charge.assert_called_once()
        self.save.assert_called_once()

    def test_http_replay_conflict_new_id_and_legacy(self):
        client = self.client()

        def post(payload, status=200):
            response = client.post('/api/tasks/background', json=payload)
            self.assertEqual(response.status_code, status, response.text)
            if status == 200:
                return response.json()['job']['id']

        first = post(self.body)
        self.assertEqual(post(self.body), first)
        post(dict(self.body, prompt='tree'), 409)
        post(dict(self.body, params=dict(self.body['params'], image_size='4K')), 409)
        self.assertEqual(post(self.body), first)
        self.start.assert_called_once()
        self.charge.assert_called_once()
        legacy = self.body.copy()
        legacy.pop('operation_id')
        self.assertEqual(len({first, post(dict(self.body, operation_id='intent-2')),
                              post(legacy), post(legacy)}), 4)
        self.assertEqual(self.start.call_count, 4)
        self.assertEqual(self.charge.call_count, 4)

    def test_malformed_id_and_failed_snapshot_do_not_consume_intent(self):
        client = self.client()
        for bad in (None, 1, [], '', ' ', 'a/b', 'x' * 129):
            response = client.post('/api/tasks/background', json=dict(self.body, operation_id=bad))
            self.assertIn(response.status_code, (400, 422), repr(bad))
        self.save.assert_not_called()
        self.save.side_effect = OSError('snapshot failed')
        self.assertEqual(client.post('/api/tasks/background', json=self.body).status_code, 400)
        self.start.assert_not_called()
        self.charge.assert_not_called()
        self.save.side_effect = None
        self.assertEqual(client.post('/api/tasks/background', json=self.body).status_code, 200)
        self.start.assert_called_once()
        self.charge.assert_called_once()
