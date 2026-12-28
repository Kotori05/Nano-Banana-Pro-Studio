import base64
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, PngImagePlugin
from google.genai import types

from nbp.config import NANO_BANANA_3_MODEL
from nbp.generation import GenerationService
from nbp.openai_images import call_openai_images
from nbp.params import GenerationParams
from nbp.png_integrity import verify_png
from nbp.png_metadata import read_png_parameters, save_generated_image
from nbp.png_marker import read_header
from reencode_png import main as batch


def picture(fmt='PNG'):
    buf = io.BytesIO()
    if fmt == 'JPEG':
        Image.new('RGB', (17, 13), 'purple').save(buf, format='JPEG')
    else:
        info = PngImagePlugin.PngInfo()
        info.add_text('parameters', 'stale')
        info.add_text('note', 'keep')
        info.add(b'gAMA', (45455).to_bytes(4, 'big'))
        Image.new('RGBA', (80, 32), (11, 22, 33, 0)).save(
            buf, format='PNG', pnginfo=info, compress_level=0, dpi=(144, 144), icc_profile=b'fake icc',
        )
    return buf.getvalue()


class StorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        self.params = GenerationParams(model_name=NANO_BANANA_3_MODEL, prompt='无损测试')

    def save(self, data):
        return save_generated_image(data, 'model.png', self.params, api='v1beta', response_mime='image/png')

    def test_jpeg_overrides_declared_png_on_both_providers(self):
        raw = picture('JPEG')
        part = types.Part.from_bytes(data=raw, mime_type='image/png')
        candidate = types.Candidate(content=types.Content(parts=[part]))
        client = Mock(vertexai=False)
        client.models.generate_content.return_value = types.GenerateContentResponse(candidates=[candidate])
        with patch('nbp.generation.create_client', return_value=client), patch('subprocess.Popen') as schedule, redirect_stdout(io.StringIO()) as log:
            _, google = GenerationService().generate('mock', self.params)
            with patch('nbp.openai_images.requests.post') as post:
                post.return_value.json.return_value = {'output_format': 'png', 'data': [{'b64_json': base64.b64encode(raw).decode()}]}
                _, openai = call_openai_images('mock', GenerationParams(model_name='gpt-image-2'), [], [])
            schedule.assert_not_called()
        for path in google + openai:
            self.assertEqual(Path(path).suffix, '.jpg')
            self.assertEqual(Path(path).read_bytes(), raw)
        for value in ('[IMAGE]', 'image/png', 'JPEG', '17x13', 'RGB', 'original_mib'):
            self.assertIn(value, log.getvalue())

    def test_switch_removes_only_parameters_and_preserves_hidden_samples(self):
        self.params.save_png_parameters = False
        with patch('subprocess.Popen') as schedule:
            path = self.save(picture())
            schedule.assert_not_called()
        with Image.open(path) as image:
            self.assertEqual(image.getpixel((0, 0)), (11, 22, 33, 0))
            self.assertNotIn('parameters', image.text)
            self.assertEqual(image.text['note'], 'keep')
            self.assertEqual(image.info['icc_profile'], b'fake icc')
            self.assertEqual(image.info['gamma'], 0.45455)
            self.assertAlmostEqual(image.info['dpi'][0], 144, places=1)

    def test_recovery_from_initial_write_failure(self):
        raw = picture()
        with patch('nbp.png_metadata._publish', side_effect=OSError('disk full')), redirect_stdout(io.StringIO()) as log:
            path = self.save(raw)
        self.assertIn('L6', log.getvalue())
        self.assertEqual(path.read_bytes(), raw)
        with patch('nbp.png_metadata._publish', side_effect=OSError('disk full')), self.assertRaisesRegex(OSError, 'L6'):
            self.save(raw)
        self.assertEqual(path.read_bytes(), raw)

    def test_atomic_save_pending_even_when_parameters_disabled(self):
        real_replace = os.replace
        def inspect(temp, dest):
            self.assertEqual(temp.suffix, '.part')
            self.assertFalse(dest.exists())
            self.assertEqual(read_header(temp), 'pending')
            real_replace(temp, dest)
        with patch('nbp.png_metadata.os.replace', side_effect=inspect), patch('subprocess.Popen') as spawn:
            path = self.save(picture())
            spawn.assert_not_called()
        self.assertEqual(read_png_parameters(path)[0].prompt, self.params.prompt)
        self.params.save_png_parameters = False
        self.assertEqual(read_header(self.save(picture())), 'pending')
        self.assertFalse(list(Path('.').glob('*.part')))

    def test_batch_never_overwrites_existing_destination(self):
        raw = picture()
        src = Path('source/nested/input.PNG')
        src.parent.mkdir(parents=True)
        src.write_bytes(raw)
        dest = Path('out/nested/input.PNG')
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b'other')
        with self.assertRaises(SystemExit), patch('sys.stderr', io.StringIO()):
            batch(['source', '--output', 'out'])
        self.assertEqual(dest.read_bytes(), b'other')
        self.assertEqual(src.read_bytes(), raw)
