import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from PIL import Image

from nbp import custom_images as adapter
from nbp.config import NANO_BANANA_3_MODEL
from nbp.params import GenerationParams


def png(color):
    buf = io.BytesIO()
    Image.new('RGBA', (4, 4), color).save(buf, 'PNG')
    return buf.getvalue()


class CustomImagesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ref = str(Path(temp.name) / 'private.png')
        self.mask = str(Path(temp.name) / 'mask.png')
        Path(self.ref).write_bytes(png('blue'))
        Path(self.mask).write_bytes(png((0, 0, 0, 0)))
        self.profile = dict(provider='OpenAI', protocol='compatible', model='gpt-image-2-vip',
                            local_model='gpt-image-2', base_url='https://127.0.0.1/proxy', api_key='secret-key')
        self.params = GenerationParams(model_name='gpt-image-2', image_size='1K', aspect_ratio='1:1', prompt='boat')
        self.encoded = base64.b64encode(png('red')).decode()
        self.reply = {'data': [{'b64_json': self.encoded}]}
        self.requests = []
        self.snapshot = self.start_patch('save_last_params')
        self.save = self.start_patch('save_generated_image', return_value=Path('output.png'))
        self.ledger = self.start_patch('get_ledger').return_value
        self.start_patch('PinnedTransport', side_effect=lambda: httpx.MockTransport(self.handle))

    def start_patch(self, name, **kwargs):
        p = patch.object(adapter, name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def handle(self, request):
        self.requests.append(request)
        self.snapshot.assert_called_once_with(self.params)
        self.assertIsNone(self.ledger.charge.call_args.kwargs['amount'])
        if request.method == 'GET':
            for name in ('authorization', 'cookie', 'x-goog-api-key'):
                self.assertNotIn(name, request.headers)
            return httpx.Response(200, content=png('red'))
        if isinstance(self.reply, httpx.Response):
            return self.reply
        return httpx.Response(200, json=self.reply, headers={'Set-Cookie': 'secret=value; Path=/'})

    def google(self):
        self.params.model_name = NANO_BANANA_3_MODEL
        self.profile.update(provider='Google', model='nano-banana-3', local_model=NANO_BANANA_3_MODEL)

    def test_openai_options(self):
        self.params.extra.update(openai_quality='high', openai_format='webp', openai_compression=30,
                                 openai_n=2, openai_background='transparent')
        self.reply['data'] *= 2
        _, paths = adapter.generate_custom(self.profile, self.params, None)
        self.assertEqual(len(paths), 2)
        request = self.requests[0]
        self.assertEqual(request.url.path, '/proxy/v1/images/generations')
        self.assertEqual(request.headers['authorization'], 'Bearer secret-key')
        self.assertEqual(json.loads(request.content), dict(prompt='boat', model='gpt-image-2-vip', n=2,
            size='1024x1024', background='transparent', output_format='webp', output_compression=30, quality='high'))
        self.assertEqual(self.save.call_args.args[0], png('red'))
        self.assertEqual(self.save.call_args.args[2], self.params)

    def test_mask_first_and_history(self):
        self.params.extra.update(openai_mask_target=self.ref, openai_mask_path=self.mask)
        old = str(Path(self.ref).with_name('old.png'))
        Path(old).write_bytes(png('green'))
        adapter.generate_custom(self.profile, self.params, [self.ref], [{'text': 'forest', 'images': [old]}])
        request = self.requests[0]
        self.assertEqual(request.url.path, '/proxy/v1/images/edits')
        self.assertIn(b'forest', request.content)
        self.assertNotIn(b'private.png', request.content)
        self.assertLess(request.content.index(png('blue')), request.content.index(png('green')))
        self.assertIn(b'name="mask"', request.content)

    def test_gemini(self):
        self.google()
        self.params.nano_banana_search_images = True
        self.params.system_instruction = 'paint'
        self.params.temperature = 0.4
        self.reply = {'candidates': [{'content': {'parts': [{'text': 'ok'}, {'inlineData': {'data': self.encoded}}]}}]}
        text, paths = adapter.generate_custom(self.profile, self.params, [self.ref], [{'role': 'model', 'text': 'prior'}])
        self.assertEqual((text, paths), ('ok', ['output.png']))
        req = self.requests[0]
        self.assertEqual(req.url.path, '/proxy/v1beta/models/nano-banana-3:generateContent')
        self.assertEqual(req.headers['x-goog-api-key'], 'secret-key')
        body = json.loads(req.content)
        self.assertEqual(body['generationConfig']['temperature'], 0.4)
        self.assertEqual(body['generationConfig']['imageConfig']['imageSize'], '1K')
        self.assertIn('imageSearch', body['tools'][0]['googleSearch']['searchTypes'])
        self.assertEqual(len(body['contents']), 2)
        self.assertIn('inlineData', body['contents'][1]['parts'][1])
        self.assertIn('paint', str(body['systemInstruction']))

    def grsai(self):
        self.profile['protocol'] = 'grsai'
        self.reply = {'status': 'succeeded', 'results': [{'url': 'https://127.0.0.1/img?signature=signed'}]}
        adapter.generate_custom(self.profile, self.params, [self.ref])
        post, download = self.requests
        self.assertEqual(post.url.path, '/proxy/v1/api/generate')
        self.assertEqual(post.headers['authorization'], 'Bearer secret-key')
        self.assertEqual(download.url.query, b'signature=signed')
        body = json.loads(post.content)
        self.assertEqual(body['replyType'], 'json')
        self.assertEqual(base64.b64decode(body['images'][0]), png('blue'))
        return body

    def test_grsai_google(self):
        self.google()
        body = self.grsai()
        self.assertEqual((body['imageSize'], body['aspectRatio']), ('1K', '1:1'))

    def test_grsai_openai(self):
        self.params.extra.update(openai_background='transparent', openai_quality='high')
        body = self.grsai()
        self.assertEqual((body['quality'], body['aspectRatio'], body['background']), ('high', '1024x1024', 'transparent'))

    def test_invalid_settings_before_dispatch(self):
        self.profile['protocol'] = 'grsai'
        for extra in ({'openai_n': 2}, {'openai_format': 'webp'}, {'openai_background': 'opaque'}):
            self.params.extra = extra
            with self.assertRaises(ValueError):
                adapter.generate_custom(self.profile, self.params, [])
        self.params.extra = {}
        self.profile['local_model'] = 'other'
        with self.assertRaisesRegex(ValueError, '模型'):
            adapter.generate_custom(self.profile, self.params, [])
        self.google()
        self.params.image_size = '8K'
        with self.assertRaisesRegex(ValueError, '4K'):
            adapter.generate_custom(self.profile, self.params, [])
        self.assertFalse(self.requests)
        self.snapshot.assert_not_called()

    def test_no_redirect_or_error_echo(self):
        self.reply = httpx.Response(302, headers={'Location': 'https://127.0.0.1/secret-key'}, text='secret-key')
        with self.assertRaisesRegex(RuntimeError, '302') as error:
            adapter.generate_custom(self.profile, self.params, [])
        self.assertNotIn('secret-key', str(error.exception))
        self.assertEqual(len(self.requests), 1)

    def test_no_private_download(self):
        self.reply = {'data': [{'url': 'http://10.0.0.1/img?secret-key'}]}
        with self.assertRaises(RuntimeError) as error:
            adapter.generate_custom(self.profile, self.params, [])
        self.assertNotIn('secret-key', str(error.exception))
        self.assertEqual(len(self.requests), 1)
        self.save.assert_not_called()

    def test_no_cross_origin_loopback(self):
        self.reply = {'data': [{'url': 'https://127.0.0.1:8000/image'}]}
        with self.assertRaises(RuntimeError):
            adapter.generate_custom(self.profile, self.params, [])
        self.assertEqual(len(self.requests), 1)

    def test_failed_grsai_never_downloads_or_echoes(self):
        self.profile['protocol'] = 'grsai'
        self.reply = {'status': 'failed', 'error': 'secret-key', 'results': [{'url': 'https://127.0.0.1/img'}]}
        with self.assertRaises(RuntimeError) as error:
            adapter.generate_custom(self.profile, self.params, [])
        self.assertNotIn('secret-key', str(error.exception))
        self.assertEqual(len(self.requests), 1)
