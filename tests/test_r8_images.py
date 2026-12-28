"""Offline regression tests for R8-03, R8-04 and R8-06."""
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from nbp.config import NANO_BANANA_3_MODEL
from nbp.nano_banana_3 import build_nano_banana_config
from nbp.params import GenerationParams
from nbp.task_runtime import TaskInputError, TaskRuntime, google_batch_request, inspect_local_results
from nbp.task_store import TaskStore


def png(color):
    buf = io.BytesIO()
    Image.new('RGB', (8, 8), color).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


class R8Images(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(temp.name)
        self.runtime = TaskRuntime(TaskStore('jobs.db'))
        self.good = [png('red'), png('green'), png('blue')]

    def create(self, provider):
        model = NANO_BANANA_3_MODEL if provider == 'Google' else 'gpt-image-2.6-sunburst'
        params = GenerationParams(prompt='test', model_name=model)
        return self.runtime.store.create(provider, 'batch', model, {'items': [
            {'id': '0', 'params': params.public_dict()},
        ]}, status='running', remote_id=os.urandom(8).hex())

    def finalize(self, job, values):
        if job['provider'] == 'Google':
            parts = [{'inlineData': {'mimeType': 'image/png', 'data': value}} for value in values]
            row = {'key': '0', 'response': {'candidates': [{'content': {'parts': parts}}]}}
            self.runtime._finalize_google_batch(job, {'response': {'inlinedResponses': [row]}})
        else:
            data = [{'b64_json': value} for value in values]
            row = {'custom_id': 'studio-0', 'response': {'status_code': 200, 'body': {'data': data}}}
            self.runtime._finalize_openai_batch(job, json.dumps(row).encode(), {'status': 'completed'})
        return self.runtime.store.get(job['id'])

    def test_slots_survive_restart_legacy_replay_and_repair(self):
        for provider in ('Google', 'OpenAI'):
            for count, hole, bad in ((2, 0, '!!!'), (3, 1, '!!!'), (2, 0, '')):
                with self.subTest(provider=provider, hole=hole, bad=bad):
                    values = self.good[:count]
                    values[hole] = bad
                    job = self.finalize(self.create(provider), values)
                    self.assertEqual(job['status'], 'partial')
                    rec = job['summary_json']['items'][0]
                    self.assertEqual(rec['status'], 'failed')
                    self.assertIn(f'第 {hole + 1} 张', rec['error'])
                    self.assertEqual(set(rec['image_slots']), {str(i + 1) for i in range(count) if i != hole})
                    saved = job['result_json']
                    self.assertEqual(len(set(saved)), count - 1)
                    for legacy in (False, True):
                        self.runtime = TaskRuntime(TaskStore('jobs.db'))
                        job = self.runtime.store.get(job['id'])
                        if legacy:
                            del job['summary_json']['items'][0]['image_slots']
                        with patch('nbp.task_runtime.save_generated_image') as save:
                            job = self.finalize(job, values)
                            save.assert_not_called()
                        self.assertEqual(job['status'], 'partial')
                        self.assertEqual(job['summary_json']['items'][0]['error'], rec['error'])
                        self.assertEqual(job['result_json'], saved)
                    job = self.finalize(job, self.good[:count])
                    self.assertEqual(job['status'], 'completed')
                    self.assertEqual(len(set(job['result_json'])), count)
                    self.assertTrue(set(saved).issubset(job['result_json']))

    def test_query_repairs_only_corrupt_slot(self):
        for bad in (b'', b'bad', base64.b64decode(self.good[0])[:-1]):
            with self.subTest(length=len(bad)):
                job = self.finalize(self.create('OpenAI'), self.good[:2])
                intact, damaged = map(Path, job['result_json'])
                stamp = intact.stat().st_mtime_ns
                damaged.write_bytes(bad)
                with patch('nbp.task_runtime.validate_png_file') as validate:
                    light = inspect_local_results(job, deep=False)
                    self.assertEqual(light['corrupt_count'], int(not bad))
                    validate.assert_not_called()
                with patch.object(self.runtime, '_start') as start:
                    info = self.runtime.query('OpenAI', 'batch', job['remote_id'])['_integrity']
                    start.assert_not_called()
                    self.assertEqual(info['corrupt_items'], ['studio-0'])
                    self.assertEqual(info['corrupt_files'], [str(damaged)])
                    self.assertEqual(info['missing_count'], 0)
                    self.assertEqual(info['present_count'], 1)
                    self.assertIn('损坏 1', self.runtime.last_message)
                def poll(jid, key):
                    self.assertEqual(jid, job['id'])
                    self.finalize(self.runtime.store.get(jid), self.good[:2])
                with patch.object(self.runtime.store, 'create') as create, patch.object(self.runtime, '_start', side_effect=poll) as start:
                    self.runtime.query('OpenAI', 'batch', job['remote_id'], openai_key='fake', refetch_missing=True)
                    start.assert_called_once()
                    create.assert_not_called()
                self.assertEqual(intact.stat().st_mtime_ns, stamp)
                self.assertEqual(inspect_local_results(job)['present_count'], 2)
                self.assertEqual(self.runtime.store.get(job['id'])['result_json'], job['result_json'])

    def test_unreadable_is_not_overwritten(self):
        job = self.finalize(self.create('Google'), self.good[:1])
        with patch('nbp.task_runtime.validate_png_file', side_effect=PermissionError()), patch.object(self.runtime, '_start') as start:
            info = self.runtime.query('Google', 'batch', job['remote_id'], refetch_missing=True)['_integrity']
            self.assertEqual(info['unreadable_items'], ['0'])
            self.assertEqual(info['corrupt_count'], 0)
            start.assert_not_called()

    def test_nb3_search_switches(self):
        plain = GenerationParams(prompt='plain', model_name=NANO_BANANA_3_MODEL)
        self.assertNotIn('tools', json.dumps(google_batch_request(plain, [])))
        for web, images in ((True, False), (False, True), (True, True)):
            with self.subTest(web=web, images=images):
                p = GenerationParams(prompt='search', model_name=NANO_BANANA_3_MODEL,
                                     enable_search=web, nano_banana_search_images=images)
                with self.assertRaisesRegex(TaskInputError, 'NB3 Batch.*普通队列'):
                    google_batch_request(p, [])
                with patch.object(self.runtime.store, 'create') as create, patch.object(self.runtime, '_start') as start, patch('nbp.task_runtime.save_last_params') as save:
                    with self.assertRaisesRegex(TaskInputError, 'NB3 Batch'):
                        self.runtime.submit('batch', plain, google_key='fake', prepared_params=[plain, p])
                    create.assert_not_called()
                    start.assert_not_called()
                    save.assert_not_called()
                tools = build_nano_banana_config(p).http_options.extra_body['tools']
                types = tools[0]['googleSearch']['searchTypes']
                self.assertEqual('webSearch' in types, web)
                self.assertEqual('imageSearch' in types, images)
