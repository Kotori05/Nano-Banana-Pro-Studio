"""Exercise the full Web flow with an isolated, credential-free loopback gateway."""
import base64
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from fastapi.testclient import TestClient
from nbp.web_app import create_web_app


class ServiceRoutes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        env = patch.dict(os.environ, BANANA_STUDIO_STATE_DIR=str(Path.cwd() / 'state'))
        env.start()
        self.addCleanup(env.stop)
        buf = io.BytesIO()
        Image.new('RGB', (12, 12), 'red').save(buf, 'PNG')
        image = buf.getvalue()
        encoded = base64.b64encode(image).decode()
        calls = self.calls = []

        class Gateway(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self, data, status=200):
                calls.append((self.command, self.path, self.headers.get('Authorization'), self.headers.get('x-goog-api-key')))
                self.send_response(status)
                self.end_headers()
                self.wfile.write(data if isinstance(data, bytes) else json.dumps(data).encode())

            def do_GET(self):
                if self.path.startswith('/minimal/'):
                    self.answer({}, 404)
                elif self.path.startswith('/v1/api/result'):
                    self.answer({'error': 'task not found'}, 404)
                elif self.path == '/picture':
                    self.answer(image)
                else:
                    self.answer({'data': [{'id': 'demo'}], 'models': [{'name': 'models/demo'}]})

            def do_OPTIONS(self):
                self.send_response(204)
                if self.path == '/minimal/v1/images/generations':
                    self.send_header('Allow', 'POST, OPTIONS')
                self.end_headers()

            def do_POST(self):
                self.rfile.read(int(self.headers['content-length']))
                self.answer({'status': 'succeeded', 'results': [{'url': root + '/picture'}],
                             'data': [{'b64_json': encoded}], 'candidates': [{'content': {
                                 'parts': [{'inlineData': {'data': encoded}}]}}]})

        server = ThreadingHTTPServer(('127.0.0.1', 0), Gateway)
        root = self.root = 'http://127.0.0.1:' + str(server.server_port)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.app = create_web_app()
        self.studio = self.app.state.studio
        self.addCleanup(self.studio.close)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.body = dict(base_url=root, local_model='gemini-nano-banana-3', model='demo',
                         api_key='local-test-value', protocol='compatible', acknowledge=True)

    def setup_profile(self, provider, body):
        endpoint = '/api/services/' + provider
        checked = self.client.post(endpoint + '/check', json=body)
        self.assertEqual(checked.status_code, 200, checked.text)
        self.assertNotIn(body['api_key'], checked.text)
        token = checked.json()['check_token']
        result = self.client.post(endpoint + '/save', json=dict(body, check_token=token, confirm_unverified=True))
        self.assertEqual(result.status_code, 200, result.text)
        self.assertNotIn(body['api_key'], result.text)
        return result.json()[provider]['revision']

    def test_custom_dispatch_and_stale_group(self):
        rev = self.setup_profile('Google', dict(self.body, api_name='我的图像服务'))
        self.assertEqual(self.studio.services.public()['Google']['api_name'], '我的图像服务')
        self.assertEqual([r[0] for r in self.calls], ['GET'])
        self.assertNotIn(self.body['api_key'], self.client.get('/api/bootstrap').text)
        body = dict(params={'model_name': self.body['local_model'], 'image_size': '1K'}, prompt='hello',
                    google_key='wrong-official-key', service_revision=rev)
        with patch.object(self.studio.runtime, 'submit', side_effect=AssertionError('official dispatch')):
            self.assertEqual(self.client.post('/api/tasks/background', json=body).status_code, 422)
            self.assertEqual(self.client.post('/api/generate', json=dict(body, include_history=True)).status_code, 422)
            self.assertEqual(self.client.post('/api/generate', json=dict(body, service_revision='official')).status_code, 409)
            reply = self.client.post('/api/generate', json=body)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertTrue(Path(reply.json()['images'][0]).is_file())
            saved = self.client.post('/api/queue/groups', json=body)
            self.assertEqual(saved.status_code, 200, saved.text)
            group = saved.json()['groups'][0]
            self.assertIn('我的图像服务', group['service_label'])
            self.assertIsNone(group['estimate_usd'])
            endpoint = '/api/queue/' + group['id']
            self.assertEqual(self.client.post(endpoint + '/batch', json={}).status_code, 422)
            result = self.client.post(endpoint + '/action', json=dict(action='resume', service_revision=rev))
            self.assertEqual(result.status_code, 200, result.text)
            self.studio.queue.wait_for_idle()
            self.assertEqual(self.studio.queue.get_group(group['id'])['status'], 'completed')
            self.assertEqual(len(self.calls), 3)
            self.assertTrue(all(c[3] == self.body['api_key'] and not c[2] for c in self.calls))
            other = self.client.post('/api/queue/groups', json=body).json()['groups'][-1]
            self.client.post('/api/services/Google/reset', json={}).raise_for_status()
            r = self.client.post('/api/queue/' + other['id'] + '/action', json={'action': 'resume'})
            self.assertEqual(r.status_code, 409)
        for p in Path.cwd().rglob('*'):
            if p.is_file() and p.suffix in ('.sqlite3', '.md', '.json', '.png'):
                self.assertNotIn(self.body['api_key'].encode(), p.read_bytes())

    def test_official_txt_requires_check_and_never_uses_supplied_url(self):
        for name, model, host, filename in (
            ('Google', 'gemini-nano-banana-3', 'https://generativelanguage.googleapis.com', 'GOOGLE_CLOUD_API_KEY.txt'),
            ('OpenAI', 'gpt-image-2', 'https://api.openai.com', 'OPENAI_API_KEY.txt'),
        ):
            endpoint = '/api/services/' + name + '/official-'
            key = 'offline-' + name
            data = dict(local_model=model, base_url=self.root, api_key=key, acknowledge=True)
            path = Path(filename)
            path.write_text('old')
            with patch('nbp.service_settings._probe', return_value=True) as probe:
                check = self.client.post(endpoint + 'check', json=data).json()
                self.assertEqual(probe.call_args.args[0]['base_url'], host)
                self.assertEqual(probe.call_args.args[0]['model'], model)
            self.assertNotIn(key, str(check))
            data.update(check_token=check['check_token'])
            self.assertEqual(self.client.post(endpoint + 'save', json=dict(data, api_key='changed')).status_code, 422)
            self.assertEqual(path.read_text(), 'old')
            saved = self.client.post(endpoint + 'save', json=data)
            self.assertEqual(saved.status_code, 200, saved.text)
            self.assertTrue(saved.json()[name]['official_file'])
            self.assertEqual(path.read_text().strip(), key)
            self.assertNotIn(key, saved.text + self.client.get('/api/bootstrap').text)
            self.assertEqual(self.client.post(endpoint + 'save', json=data).status_code, 422)
            with patch.object(self.studio.runtime, 'submit', return_value={'id':'offline','status':'creating'}) as submit:
                res = self.client.post('/api/tasks/background', json={'params':{'model_name':model, 'image_size':'1K'}, 'prompt':'hello'})
                self.assertEqual(res.status_code, 200, res.text)
                self.assertEqual(submit.call_args.kwargs[name.lower() + '_key'], key)
        self.assertEqual(self.calls, [])

    def test_arbitrary_openai_gateway_model_and_base_path(self):
        profile = dict(self.body, local_model='gpt-image-2', base_url=self.root + '/custom/v1')
        revision = self.setup_profile('OpenAI', profile)
        reply = self.client.post('/api/generate', json=dict(prompt='boat', service_revision=revision,
                                 params={'model_name':'gpt-image-2','image_size':'1K'}))
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual([r[1] for r in self.calls], ['/custom/v1/models', '/custom/v1/images/generations'])

    def test_gateway_without_model_list_needs_explicit_confirmation(self):
        body = dict(self.body, local_model='gpt-image-2', base_url=self.root + '/minimal/v1/images/generations')
        checked = self.client.post('/api/services/OpenAI/check', json=body).json()
        self.assertTrue(checked['requires_confirmation'])
        self.assertFalse(checked['verified'])
        body['check_token'] = checked['check_token']
        self.assertEqual(self.client.post('/api/services/OpenAI/save', json=body).status_code, 422)
        self.assertEqual(self.client.post('/api/services/OpenAI/save', json=dict(body, confirm_unverified=True)).status_code, 200)
        self.assertEqual([r[0] for r in self.calls], ['GET'])

    def test_grsai_requires_confirmation_and_download_has_no_key(self):
        body = dict(self.body, local_model='gpt-image-2', protocol='grsai', model='gpt-image-2.6',
                    params={'image_size': '2K'})
        endpoint = '/api/services/OpenAI'
        self.assertEqual(self.client.post(endpoint + '/check', json=body, headers={'Origin':'https://elsewhere.invalid'}).status_code, 403)
        checked = self.client.post(endpoint + '/check', json=body).json()
        self.assertFalse(checked['params_match'])
        self.assertNotIn('check_token', checked)
        checked = self.client.post(endpoint + '/check', json=dict(body, params={'image_size':'1K'})).json()
        self.assertFalse(checked['verified'])
        self.assertEqual(self.client.post(endpoint + '/save', json=dict(body, check_token=checked['check_token'])).status_code, 422)
        rev = self.setup_profile('OpenAI', dict(body, params={'image_size': '1K'}))
        request = dict(service_revision=rev, params={'model_name':'gpt-image-2','image_size':'1K'}, prompt='demo')
        result = self.client.post('/api/generate', json=request)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.calls[-2], ('POST', '/v1/api/generate', 'Bearer ' + self.body['api_key'], None))
        self.assertEqual(self.calls[-1], ('GET', '/picture', None, None))
