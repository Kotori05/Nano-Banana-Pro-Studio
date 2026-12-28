"""Web dispatch and low-memory task snapshots. No provider traffic."""
import asyncio
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from nbp.params import GenerationParams
from nbp.web_app import WebStudio, create_web_app


class Round8Web(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        env = patch.dict(os.environ, BANANA_STUDIO_STATE_DIR=str(Path.cwd() / 'state'),
                         GOOGLE_API_KEY='', GOOGLE_CLOUD_API_KEY='', GEMINI_API_KEY='', OPENAI_API_KEY='')
        env.start()
        self.addCleanup(env.stop)
        self.studio = WebStudio()
        self.store = self.studio.runtime.store
        self.addCleanup(self.studio.close)
        self.app = create_web_app(self.studio)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def test_history_flag_before_session_and_routing(self):
        body = {'prompt': 'draw', 'params': {'model_name': 'gemini-nano-banana-3', 'image_size': '1K'}}
        with patch.object(self.studio.runtime, 'submit') as submit, patch.object(
                self.studio.generation, 'generate', return_value=('reply', [])) as generate:
            for value in ['maybe', 2, [], {}]:
                response = self.client.post('/api/generate', json=dict(body, include_history=value))
                self.assertEqual(response.status_code, 422)
            self.assertFalse(self.studio.live)
            submit.assert_not_called()
            generate.assert_not_called()
            sid = self.studio.new_session()['id']
            body['session_id'] = sid
            self.studio._meta(sid)['raw'].append({'role': 'user', 'text': 'past'})
            for i, value in enumerate(['false', '0', False, 0]):
                submit.return_value = {'id': f'local{i}', 'status': 'creating', 'mode': 'background'}
                response = self.client.post('/api/generate', json=dict(body, include_history=value))
                self.assertEqual(response.json()['kind'], 'job')
            generate.assert_not_called()
            response = self.client.post('/api/generate', json=dict(body, include_history='true'))
            self.assertEqual(response.json()['kind'], 'reply')
            self.assertTrue(generate.call_args.args[2])

    async def chunks(self, count):
        route = next(r for r in self.app.routes if r.path == '/api/events')
        request = AsyncMock()
        request.is_disconnected.return_value = False
        response = await route.endpoint(request)
        iterator = response.body_iterator
        try:
            return [await anext(iterator) for _ in range(count)]
        finally:
            await iterator.aclose()

    def test_snapshots_never_read_request_column(self):
        params = GenerationParams(prompt='字' * 150, model_name='gemini-nano-banana-3')
        req = {'items': [{'params': params.public_dict()}], 'remote_items': ['x' * 2**20]}
        job = self.store.create('Google', 'batch', params.model_name, req, remote_id='batches/mock')
        self.studio.queue.submit_group('draw', [], 1, '仅参数变化', params, {}, '')
        self.studio.queue.mark_batch_submitted(self.studio.queue.snapshot()[0]['id'], job['id'])
        self.studio.register_pending(self.studio.new_session()['id'], job, params, [])
        connect = self.store._connect
        denied = []

        def guarded():
            conn = connect()
            def authorize(action, table, column, db, source):
                if action == sqlite3.SQLITE_READ and table == 'jobs' and column == 'request_json':
                    denied.append(column)
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            conn.set_authorizer(authorize)
            return conn

        with patch.object(self.store, '_connect', guarded):
            self.assertEqual(self.client.get('/api/bootstrap').status_code, 200)
            self.assertEqual(self.client.get('/api/tasks').json()['tasks'][0]['item_count'], 1)
            chunk, = asyncio.run(self.chunks(1))
            task = json.loads(chunk.split('data: ', 1)[1])['tasks'][0]
            self.assertEqual(task['prompt'], '字' * 80)
            self.assertEqual(task['params'], {})
            self.assertFalse(denied)
        self.assertEqual(self.client.get('/api/tasks/' + job['id']).json()['job']['prompt'], params.prompt)
        self.assertEqual(self.store.get(job['id'])['request_json'], req)

    def test_sse_recovers_after_memory_pressure(self):
        with patch.object(self.store, 'list_public', side_effect=[MemoryError(), [], []]), \
                patch('nbp.web_app.asyncio.sleep', new_callable=AsyncMock):
            delayed, snapshot, keepalive = asyncio.run(self.chunks(3))
        self.assertTrue(delayed.startswith(':'))
        self.assertTrue(snapshot.startswith('event: snapshot'))
        self.assertTrue(keepalive.startswith(': keepalive'))
