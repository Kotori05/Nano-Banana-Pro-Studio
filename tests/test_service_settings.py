"""Offline tests. Only mocks and temporary profile storage, no provider calls."""
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import httpx

from nbp import service_settings as settings


OPENAI = dict(protocol='compatible', base_url='https://8.8.8.8/proxy/v1/images/generations/',
              model='remote', local_model='gpt-image-2', api_key='fake-secret-123', params={'ignored': True})
GOOGLE = dict(OPENAI, local_model='gemini-nano-banana-3', api_key='different-secret',
              base_url='http://127.0.0.1:8000/v1beta/models/model:generateContent')


class SettingsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        directory = patch.object(settings, 'state_dir', return_value=self.folder)
        directory.start()
        self.addCleanup(directory.stop)
        self.service = settings.ServiceSettings()
        self.requests = []
        self.response = (200, {'data': [{'id': 'remote'}]})

        def reply(request):
            self.requests.append(request)
            status, data = self.response
            return httpx.Response(status, stream=httpx.ByteStream(json.dumps(data).encode()))

        transport = patch.object(httpx.HTTPTransport, 'handle_request', side_effect=reply)
        transport.start()
        self.addCleanup(transport.stop)

    def checked(self, provider='OpenAI', body=OPENAI):
        result = self.service.check(provider, body)
        self.assertNotIn(body['api_key'], json.dumps(result))
        self.assertTrue(result['verified'])
        self.assertFalse(result['requires_confirmation'])
        return dict(body, check_token=result['check_token'])

    def test_isolation_redaction_and_storage(self):
        self.assertIsNone(self.service.profile('OpenAI'))
        first = self.service.save('OpenAI', self.checked())
        self.assertEqual(self.requests[0].method, 'GET')
        self.assertEqual(str(self.requests[0].url), 'https://8.8.8.8/proxy/v1/models')
        self.assertEqual(self.requests[0].headers['Authorization'], 'Bearer ' + OPENAI['api_key'])
        self.assertEqual(first['OpenAI']['revision'], self.service.profile('OpenAI')['revision'])
        self.assertEqual(first['Google']['revision'], 'official')
        self.assertTrue(first['OpenAI']['has_key'])
        self.response = (200, {'models': [{'name': 'models/remote'}]})
        both = self.service.save('Google', self.checked('Google', GOOGLE))
        self.assertEqual(both['OpenAI'], first['OpenAI'])
        self.assertEqual(both['Google']['base_url'], 'http://127.0.0.1:8000')
        self.assertEqual(self.requests[-1].url.path, '/v1beta/models')
        self.assertEqual(self.requests[-1].headers['x-goog-api-key'], GOOGLE['api_key'])
        self.assertEqual(self.requests[-1].method, 'GET')
        self.assertNotIn('api_key', json.dumps(both))
        for body in (OPENAI, GOOGLE):
            self.assertNotIn(body['api_key'], json.dumps(both))
            for path in self.folder.iterdir():
                self.assertNotIn(body['api_key'].encode(), path.read_bytes())
        if os.name == 'nt':
            self.assertEqual(len(list(self.folder.iterdir())), 1)
            restored = settings.ServiceSettings()
            self.assertEqual(restored.public(), both)
            self.assertEqual(restored.profile('Google')['api_key'], GOOGLE['api_key'])
            with patch.object(settings.os, 'replace', side_effect=OSError(GOOGLE['api_key'])):
                with self.assertRaises(ValueError) as failure:
                    self.service.reset('Google')
                self.assertNotIn(GOOGLE['api_key'], str(failure.exception))
            self.assertEqual(self.service.public(), both)
            self.assertEqual(settings.ServiceSettings().public(), both)
        self.assertEqual(self.service.reset('Google'), first)
        self.assertIsNone(self.service.profile('Google'))
        self.assertEqual(self.service.profile('OpenAI')['api_key'], OPENAI['api_key'])

    def test_google_paging_and_generation_support(self):
        with patch.object(settings, '_get', side_effect=[
            (200, {'models': [], 'nextPageToken': 'page2'}),
            (200, {'models': [{'name': 'models/remote', 'supportedGenerationMethods': ['generateContent']}]}),
        ]) as get:
            self.checked('Google', GOOGLE)
            self.assertEqual(get.call_args.args[-1]['pageToken'], 'page2')
        self.response = (200, {'models': [{'name': 'models/remote', 'supportedGenerationMethods': ['embedContent']}]})
        with self.assertRaises(ValueError):
            self.service.check('Google', GOOGLE)

    def test_reset_while_check_pending_cannot_restore_previous_check(self):
        def finish_after_reset(profile):
            self.service.reset(profile['provider'])
            return True

        with patch.object(settings, '_probe', side_effect=finish_after_reset), self.assertRaises(ValueError):
            self.service.check('Google', GOOGLE)
        self.assertIsNone(self.service.profile('Google'))

    def test_session_only(self):
        with patch.object(settings, '_PERSIST', False):
            self.service.save('OpenAI', self.checked())
            self.assertTrue(self.service.public()['OpenAI']['has_key'])
            self.assertIsNone(settings.ServiceSettings().profile('OpenAI'))
            self.assertEqual(list(self.folder.iterdir()), [])

    def test_token_binds_provider_fields_expiration_and_single_use(self):
        checked = self.checked()
        for change in (dict(api_key='other'), dict(model='other'), dict(protocol='grsai'),
                       dict(base_url='https://1.1.1.1'), dict(local_model='gpt-image-2.5-flare'),
                       dict(check_token='bogus'), dict(check_token='')):
            with self.assertRaises(ValueError):
                self.service.save('OpenAI', dict(checked, **change))
        with self.assertRaises(ValueError):
            self.service.save('Google', dict(GOOGLE, check_token=checked['check_token']))
        with patch.object(settings.time, 'monotonic', return_value=float('inf')):
            with self.assertRaises(ValueError):
                self.service.save('OpenAI', checked)
        newer = self.checked()
        with self.assertRaises(ValueError):
            self.service.save('OpenAI', checked)
        self.service.save('OpenAI', dict(newer, params={}))
        with self.assertRaises(ValueError):
            self.service.save('OpenAI', newer)
        pending = self.checked()
        self.service.reset('OpenAI')
        with self.assertRaises(ValueError):
            self.service.save('OpenAI', pending)

    def test_key_reuse_requires_same_root(self):
        self.service.save('OpenAI', self.checked())
        self.service.check('OpenAI', dict(OPENAI, api_key=''))
        self.assertIn(OPENAI['api_key'], self.requests[-1].headers['Authorization'])
        with self.assertRaises(ValueError):
            self.service.check('OpenAI', dict(OPENAI, base_url='https://1.1.1.1', api_key=''))
        self.assertEqual(len(self.requests), 2)

    def test_grsai_requires_confirmation(self):
        body = dict(GOOGLE, protocol='grsai', model='nano-banana-3', base_url='http://localhost:9000/v1/api/generate')
        self.response = (400, {'error': 'task not found'})
        result = self.service.check('Google', body)
        self.assertFalse(result['verified'])
        self.assertTrue(result['requires_confirmation'])
        request, = self.requests
        self.assertEqual(request.method, 'GET')
        self.assertEqual(request.url.path, '/v1/api/result')
        self.assertTrue(request.url.params['id'].startswith('1-'))
        self.assertEqual(request.headers['host'], 'localhost:9000')
        self.assertEqual(request.url.host, '127.0.0.1')
        body['check_token'] = result['check_token']
        for false in (False, None, 'true', 1):
            with self.assertRaises(ValueError):
                self.service.save('Google', dict(body, confirm_unverified=false, verified=True))
        self.service.save('Google', dict(body, confirm_unverified=True))
        self.assertEqual(len(self.requests), 1)
        for status in (200, 400, 401, 403, 404, 500):
            self.response = (status, {'message': 'invalid API key, task not found'})
            with self.assertRaises(ValueError):
                self.service.check('Google', body)

    def test_reject_invalid_or_redirect_and_do_not_echo_response(self):
        for response in ((302, {}), (200, {'data': [{'id': 'unknown'}]}), (200, {'data': []}),
                         (200, {'error': OPENAI['api_key']}), (401, {}), (403, {}), (500, {})):
            self.response = response
            with self.assertRaises(ValueError) as failure:
                self.service.check('OpenAI', OPENAI)
            self.assertNotIn(OPENAI['api_key'], str(failure.exception))
        for invalid in (dict(model=''), dict(model='../escape'), dict(local_model=GOOGLE['local_model']),
                        dict(api_key='fake\nheader'), dict(base_url='https://8.8.8.8?key=fake')):
            with self.assertRaises(ValueError):
                self.service.check('OpenAI', dict(OPENAI, **invalid))


class AddressTests(unittest.TestCase):
    def test_urls(self):
        for url in ('http://127.0.0.1:8000', 'http://[::1]:8000', 'http://localhost',
                    'https://8.8.8.8/img.png?sig=AB%2FC+x&b=42'):
            self.assertEqual(settings.validate_url(url), url)
        for url in ('https://user:pass@8.8.8.8', 'http://8.8.8.8', 'https://10.1.2.3', 'http://localhost@8.8.8.8',
                    'https://169.254.169.254', 'https://192.168.1.1', 'https://100.64.1.1', 'https://0.0.0.0',
                    'https://[::ffff:127.0.0.1]', 'https://[fc00::1]', 'https://224.0.0.1', 'file:///path',
                    'https://[::1]other', 'https://8.8.8.8#fragment', 'https://8.8.8.8\\@9.9.9.9'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                settings.validate_url(url)
        for suffix in ('/v1', '/v1beta/', '/v1/api/generate', '/v1/images/edits',
                       '/v1beta/models/test:streamGenerateContent'):
            self.assertEqual(settings._root('https://8.8.8.8/a' + suffix), 'https://8.8.8.8/a')

    def test_pin_exact_address_preserving_host_and_sni(self):
        public = (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('8.8.8.8', 443))
        private = (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('127.0.0.1', 443))
        url = 'https://service.test/path?a=1'
        with patch.object(socket, 'getaddrinfo', side_effect=[[public], [private], [private, public]]):
            with settings.PinnedTransport() as transport, patch.object(httpx.HTTPTransport, 'handle_request',
                                                                       return_value=httpx.Response(200)) as send:
                transport.handle_request(httpx.Request('GET', url))
                pinned, = send.call_args.args
                self.assertEqual(str(pinned.url), 'https://8.8.8.8/path?a=1')
                self.assertEqual(pinned.headers['host'], 'service.test')
                self.assertEqual(pinned.extensions['sni_hostname'], 'service.test')
                for _ in range(2):
                    with self.assertRaises(ValueError):
                        transport.handle_request(httpx.Request('GET', url))
                send.assert_called_once()
