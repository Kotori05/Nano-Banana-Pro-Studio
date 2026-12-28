from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from nbp.png_marker import read_header
from nbp.png_integrity import verify_png, with_parameters
from plugins.png_plugin import guard, watchdog, engine
from plugins.png_plugin.runner import Settings, run, instance_lock


def png(compression=0, pixel=(7, 8, 9, 0)):
    info = PngImagePlugin.PngInfo()
    info.add_text('important', 'metadata')
    buf = io.BytesIO()
    Image.new('RGBA', (128, 128), pixel).save(buf, format='PNG', pnginfo=info, compress_level=compression)
    return with_parameters(buf.getvalue(), '生成参数', pending=True)


class PluginTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.file = self.root / 'source.png'
        self.original = png()
        self.file.write_bytes(self.original)
        self.cancel = threading.Event()
        memory = patch.object(watchdog, 'available_gib', return_value=8)
        memory.start()
        self.addCleanup(memory.stop)

    def call(self, trial, **kw):
        with patch.object(watchdog, 'run_trial', side_effect=trial):
            return engine.optimize(self.file, guard.version(self.file), 'oxipng', 'oxipng test',
                                   cancel=self.cancel, notify=lambda _: None, retry_delay=0, **kw)

    def test_base_unlimited_then_choose_smallest_valid_level(self):
        levels = []
        def trial(binary, src, output, level, **kw):
            self.assertNotEqual(src, self.file)
            self.assertEqual(src.read_bytes(), self.original)
            levels.append(level)
            if level == 2:
                self.assertIsNone(kw['budget'])
            else:
                self.assertLessEqual(kw['budget'], 30)
            if level == 5:
                raise watchdog.BudgetExceeded('enough')
            output.write_bytes(png(9 if level == 3 else 1))
            return 4
        result = self.call(trial)
        self.assertEqual(levels, [2,3,4,5])
        self.assertEqual((result.state, result.level), ('optimized', 3), result)
        self.assertEqual(read_header(self.file), 'optimized')
        with Image.open(self.file) as image:
            meta = json.loads(image.info['StudioOptimization'])
            self.assertEqual((meta['level'], meta['engine']), (3, 'oxipng test'))
            self.assertEqual(image.text['parameters'], '生成参数')
            self.assertEqual(image.getpixel((0, 0)), (7,8,9,0))
        self.assertEqual(result.saved, len(self.original)-self.file.stat().st_size)

    def test_no_gain_never_expands_or_rewrites(self):
        before = guard.version(self.file)
        def trial(binary, src, output, level, **kw):
            output.write_bytes(src.read_bytes())
            return 0
        self.assertEqual(self.call(trial, threshold=0).state, 'no_gain')
        self.assertEqual(before, guard.version(self.file))
        self.assertEqual(self.file.read_bytes(), self.original)

    def test_corrupt_later_trial_abandons_all_candidates(self):
        def trial(binary, src, output, level, **kw):
            output.write_bytes(png(9, (7,8,9 if level == 2 else 11,0)))
            return 0
        self.assertEqual(self.call(trial).state, 'skipped')
        self.assertEqual(self.file.read_bytes(), self.original)

    def test_retry_stalled_base_once_and_clear_attempt(self):
        attempts = []
        def trial(binary, src, output, level, **kw):
            self.assertTrue(all(not p.exists() for p in attempts))
            attempts.append(src)
            raise watchdog.Stalled('stuck')
        result = self.call(trial)
        self.assertEqual((result.state, result.retries, len(attempts)), ('failed',1,2))
        self.assertFalse(list(self.root.glob('.oxipng-*')))
        self.assertEqual(self.file.read_bytes(), self.original)

    def test_cancel_prevents_publish(self):
        def trial(binary, src, output, level, **kw):
            output.write_bytes(png(9))
            self.cancel.set()
            return 1
        self.assertEqual(self.call(trial).state, 'cancelled')
        self.assertEqual(self.file.read_bytes(), self.original)

    def test_memory_gate_and_termination(self):
        options = Settings((self.root,), db=self.root/'db')
        log = []
        def notify(message):
            log.append(message)
            if '资源保护' in message:
                self.cancel.set()
        with patch.object(watchdog, 'available_gib', return_value=1), patch.object(engine, '_binary', return_value='fake'), patch.object(watchdog, 'engine_version', return_value='oxipng test'), patch.object(engine, 'optimize') as fn:
            stats = run(options, self.cancel, notify)
        self.assertEqual(stats['queued'], 1)
        fn.assert_not_called()

    def test_job_limit_and_lock(self):
        for jobs in [0,4]:
            with self.assertRaises(ValueError): Settings((self.root,), jobs=jobs)
        with instance_lock(self.root/'lockdb'):
            with self.assertRaises(RuntimeError), instance_lock(self.root/'lockdb'):
                self.fail('Second instance must be rejected')

    def test_real_engine_end_to_end(self):
        if not engine._binary(None): self.skipTest('OxiPNG CLI unavailable')
        original = self.root/'reference.bin'
        original.write_bytes(self.original)
        options = Settings((self.root,), threshold=0, db=self.root/'queue.db')
        result = run(options, self.cancel, lambda _:None)
        self.assertEqual(result['optimized'],1, result)
        verify_png(original,self.file,ignore_marker=True)
        self.assertEqual(run(options,self.cancel,lambda _:None)['total'],0)
