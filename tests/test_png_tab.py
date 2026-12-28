import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from nbp.ui import create_gradio_app
from nbp.png_marker import read_header


class TabTests(unittest.TestCase):
    def test_builtin_loader_and_worker(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, LOCALAPPDATA=tmp, GRADIO_ANALYTICS_ENABLED='False'):
            previous = Path.cwd()
            os.chdir(root)
            try:
                app = create_gradio_app()
            finally:
                os.chdir(previous)
            self.addCleanup(app.close)
            tabs = [c['props']['label'] for c in app.config['components'] if c['type'] == 'tabitem']
            self.assertIn('PNG 无损优化', tabs)
            self.assertTrue(any('GIF' in label for label in tabs))
            fn = next(f for f in app.fns.values() if getattr(f.fn, '__module__', '') == 'png_optimizer' and f.fn.__name__ == 'start')
            controller = fn.fn.__self__
            self.assertFalse(controller.active())
            self.assertEqual([x.value for x in fn.inputs[1:]], [True, False, False, False, 1, 2, 30, 0])
            if not (root/'tools'/('oxipng.exe' if os.name == 'nt' else 'oxipng')).is_file():
                self.skipTest('No packaged OxiPNG')
            path = Path(tmp)/'probe.png'
            Image.new('RGBA', (360, 240), (17, 32, 44, 0)).save(path, compress_level=0)
            try:
                def safe_header():
                    for attempt in range(5):
                        try:
                            return read_header(path)
                        except PermissionError:
                            if attempt >= 4:
                                raise
                            time.sleep(0.05)
                    return None

                fn.fn(tmp, True, True, False, True, 2, 1, 0, 0)
                deadline = time.monotonic() + 15
                while controller.active() and safe_header() != 'optimized' and time.monotonic() < deadline:
                    time.sleep(.2)
                self.assertEqual(safe_header(), 'optimized', controller.status())
                with Image.open(path) as image:
                    self.assertEqual(json.loads(image.info['StudioOptimization'])['level'], 1)
                controller.stop()
                self.assertEqual(controller.process.wait(timeout=8), 0)
            finally:
                controller.close()
