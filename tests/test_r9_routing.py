"""R9-03. Exercise the Web API through the SDK's final HTTP serialization offline."""
import asyncio
import base64
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
import httpx
from PIL import Image

from nbp.config import NANO_BANANA_3_MODEL
from nbp.params import GenerationParams
from nbp.task_runtime import TaskInputError
from nbp.web_app import WebStudio, create_web_app


class RoutingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        env = patch.dict(os.environ, BANANA_STUDIO_STATE_DIR=str(Path.cwd() / 'state'),
                         GEMINI_API_KEY='', GOOGLE_API_KEY='', GOOGLE_CLOUD_API_KEY='',
                         GOOGLE_CLOUD_PROJECT='', GRADIO_ANALYTICS_ENABLED='False')
        env.start()
        self.addCleanup(env.stop)
        self.studio = WebStudio()
        self.addCleanup(self.studio.close)
        self.runtime = self.studio.runtime
        self.client = TestClient(create_web_app(self.studio))
        self.addCleanup(self.client.close)
        self.base = 'uploads/source.png'
        self.mask = 'uploads/mask.png'
        self.video = 'uploads/source.mp4'
        Image.new('RGB', (32, 32), 'blue').save(self.base)
        Image.new('L', (32, 32), 255).save(self.mask)
        Path(self.video).write_bytes(b'test-video')
        self.wire = []
        self.transport = httpx.MockTransport(self.capture)

        class OfflineClient(genai.Client):
            def __init__(client, **kwargs):
                if kwargs['vertexai']:
                    kwargs['credentials'] = Credentials(token='offline')
                http = httpx.Client(transport=self.transport, trust_env=False)
                self.addCleanup(http.close)
                super().__init__(**kwargs, http_options=types.HttpOptions(httpx_client=http))

        for mock in (patch('nbp.generation.genai.Client', OfflineClient),
                     patch('nbp.nano_banana_3.requests.post', side_effect=AssertionError('unexpected POST'))):
            mock.start()
            self.addCleanup(mock.stop)
        worker = patch.object(self.runtime, '_start')
        self.start = worker.start()
        self.addCleanup(worker.stop)

    def capture(self, request):
        self.wire.append((request.url, json.loads(request.content)))
        if request.url.path.endswith('/interactions'):
            return httpx.Response(200, json={'id': 'offline-job', 'status': 'in_progress'})
        data = base64.b64encode(Path(self.base).read_bytes()).decode('ascii')
        part = {'inlineData': {'data': data, 'mimeType': 'image/png'}, 'thoughtSignature': '//8='}
        return httpx.Response(200, json={'candidates': [{'finishReason': 'STOP', 'content': {
            'role': 'model', 'parts': [part]}}]})

    def send(self, *, images=(), key='offline', endpoint='/api/generate', mode='auto', **options):
        params = {'model_name': NANO_BANANA_3_MODEL, 'image_size': '2K', **options}
        return self.client.post(endpoint, json={'prompt': 'draw', 'images': list(images), 'params': params,
                                                'request_mode': mode, 'google_key': key})

    def direct(self, **options):
        count = len(self.wire)
        response = self.send(**options)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['kind'], 'reply')
        self.assertEqual(len(self.wire), count + 1)
        url, body = self.wire[-1]
        self.assertTrue(url.path.endswith(':generateContent'))
        return body

    def test_auto_default_search_and_svg(self):
        response = self.send()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['kind'], 'job')
        job = self.runtime.store.get(response.json()['job']['id'])
        with patch('nbp.task_runtime.httpx.AsyncClient', return_value=httpx.AsyncClient(transport=self.transport)):
            asyncio.run(self.runtime._submit_remote(job, 'offline'))
        (url, body), = self.wire
        self.assertTrue(url.path.endswith('/interactions'))
        self.assertTrue(body['background'])
        self.assertEqual(body['response_format']['image_size'], '2K')
        self.assertNotIn('tools', body)
        for web, image, types_ in ((True, False, ['webSearch']), (False, True, ['imageSearch']),
                                   (True, True, ['webSearch', 'imageSearch'])):
            result = self.direct(enable_search=web, nano_banana_search_images=image)
            self.assertEqual(result['tools'], [{'googleSearch': {'searchTypes': {k: {} for k in types_}}}])
        svg = self.direct(nano_banana_task='SVG_LAYERING')
        self.assertEqual(svg['generationConfig']['imageConfig']['task'], 'SVG_LAYERING')
        self.start.assert_called_once()

    def test_mask_upscale_video(self):
        mask = self.direct(images=[self.base, self.mask], nano_banana_task='MASK_EDIT')
        self.assertEqual([p['imageMetadata']['referenceType'] for p in mask['contents'][0]['parts']
                          if 'inlineData' in p], ['BASE_IMAGE', 'MASK'])
        upscale = self.direct(images=[self.base], nano_banana_task='UPSCALE')
        self.assertEqual(upscale['generationConfig']['imageConfig'], {'imageSize': '2K', 'task': 'UPSCALE'})
        video = self.direct(images=[self.video])['contents'][0]['parts'][-1]['inlineData']
        self.assertEqual(video['mimeType'], 'video/mp4')
        self.assertEqual(base64.urlsafe_b64decode(video['data']), Path(self.video).read_bytes())
        self.start.assert_not_called()

    def test_immediate_image_and_signature_survive_session_reload(self):
        response = self.send(enable_search=True)
        self.assertEqual(response.status_code, 200, response.text)
        sid = response.json()['session']['id']
        self.studio.live.pop(sid)
        response = self.client.post('/api/generate', json={
            'session_id': sid, 'include_history': True, 'prompt': 'again', 'google_key': 'offline',
            'params': {'model_name': NANO_BANANA_3_MODEL, 'image_size': '2K'}})
        self.assertEqual(response.status_code, 200, response.text)
        previous = self.wire[-1][1]['contents'][1]['parts'][0]
        self.assertEqual(base64.urlsafe_b64decode(previous['thoughtSignature']), b'\xff\xff')
        self.assertEqual(base64.urlsafe_b64decode(previous['inlineData']['data']), Path(self.base).read_bytes())
        self.start.assert_not_called()

    def test_vertex_project_without_api_key_and_custom_size(self):
        os.environ['GOOGLE_CLOUD_PROJECT'] = 'offline-project'
        keys = self.client.get('/api/bootstrap').json()['keys']
        self.assertTrue(keys['vertex'])
        self.assertFalse(keys['google'])
        for size in ['2K', '1920x1080']:
            result = self.direct(key='', image_size=size)
            self.assertEqual(result['generationConfig']['imageConfig']['imageSize'], size)
            self.assertEqual(self.wire[-1][0].host, 'aiplatform.googleapis.com')
        self.start.assert_not_called()
        self.assertIn('API Key', self.send(key='', mode='background').json()['detail'])
        self.assertFalse(self.runtime.store.list_public(10))

    def test_reject_before_dispatch_and_billing(self):
        with patch('nbp.task_runtime.get_ledger') as ledger, patch('nbp.generation.record_sync_estimate') as estimate:
            for endpoint in ['/api/generate', '/api/tasks/background']:
                for options, hint in [({'enable_search': True}, '搜索'), ({'nano_banana_search_images': True}, '搜索'),
                                      ({'nano_banana_task': 'SVG_LAYERING'}, 'SVG_LAYERING'),
                                      ({'nano_banana_task': 'MASK_EDIT', 'images': [self.base, self.mask]}, 'MASK_EDIT'),
                                      ({'nano_banana_task': 'UPSCALE', 'images': [self.base]}, 'UPSCALE'),
                                      ({'images': [self.video]}, '视频'), ({'image_size': '1920x1080'}, 'Vertex')]:
                    with self.subTest(endpoint=endpoint, options=options):
                        response = self.send(endpoint=endpoint, mode='background', **options)
                        self.assertIn(response.status_code, (400, 422), response.text)
                        self.assertIn(hint, response.json()['detail'])
            self.assertEqual(self.send(enable_search=True, nano_banana_task='SVG_LAYERING').status_code, 422)
            self.assertIn('Vertex', self.send(image_size='1920x1080').json()['detail'])
            params = GenerationParams(model_name=NANO_BANANA_3_MODEL, prompt='draw', image_size='1920x1080')
            with self.assertRaisesRegex(TaskInputError, '标准尺寸'):
                self.runtime.submit('batch', params, google_key='offline')
            ledger.return_value.charge.assert_not_called()
            estimate.assert_not_called()
        self.assertFalse(self.wire)
        self.assertFalse(self.runtime.store.list_public(10))
        self.start.assert_not_called()
