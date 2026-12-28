import io
import os
import stat
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from nbp.png_marker import marker
from plugins.png_plugin import catalog
from plugins.png_plugin.guard import version


class CatalogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / '测试 A'
        self.other = self.root / 'B'
        self.db = self.root / 'data' / 'catalog.db'
        self.cat = catalog.Catalog(self.db)
        self.addCleanup(lambda: self.cat.close())

    def image(self, name='a.png', state='pending', root=None, color='red'):
        path = (root or self.directory) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = io.BytesIO()
        Image.new('RGB', (4, 3), color).save(stream, 'PNG')
        data = stream.getvalue()
        path.write_bytes(data[:33] + (marker(state) if state else b'') + data[33:])
        return path

    def scan(self, *roots, **options):
        return self.cat.scan(list(roots) or [self.directory], stable_seconds=0, **options)

    def restart(self):
        self.cat.close()
        self.cat = catalog.Catalog(self.db)

    def test_roots_recursive_and_eligible_files_only(self):
        sub = self.image('sub/中 文.PNG')
        other = self.image(root=self.other)
        self.image('.oxipng-abc/input.png')
        self.image('sub/.OXIPNG-test/input.png')
        self.image('done.png', 'optimized')
        self.image('same.png', 'no_gain')
        self.image('history.png', None)
        self.image('ignored.png.tmp')
        with patch('PIL.Image.open', side_effect=AssertionError('Full image load during scan')):
            self.assertEqual(self.scan(recursive=False), 0)
            self.assertEqual(self.scan(self.directory, sub.parent, self.other, self.directory, self.root / 'absent'), 2)
            self.assertEqual({self.cat.claim()[0], self.cat.claim()[0]}, {sub, other})
            self.assertIsNone(self.cat.claim())
        self.assertEqual(self.scan(unmarked=True), 1)
        self.assertEqual(self.cat.claim()[0].name, 'history.png')
        self.assertEqual(self.scan(reoptimize=True), 2)

    def test_skip_animated_corrupt_and_partially_written_files(self):
        animated = self.image('animation.png', None)
        Image.new('RGBA', (2, 2), 'red').save(animated, save_all=True,
            append_images=[Image.new('RGBA', (2, 2), 'blue')], duration=30, loop=0)
        partial = self.image('historical.png', None)
        data = partial.read_bytes()
        partial.write_bytes(data[:-12])
        bad = self.image('bad.png')
        bad.write_bytes(bad.read_bytes()[:-1] + b'!')
        self.image('invalid.png').write_bytes(b'garbage')
        self.assertEqual(self.scan(unmarked=True, reoptimize=True), 0)
        partial.write_bytes(data)
        self.assertEqual(self.scan(unmarked=True), 1)
        self.assertEqual(self.cat.claim(), (partial, version(partial)))

    def test_skip_reparse_directories_even_if_selected_explicitly(self):
        junction = self.image('junction/dir/hidden.png').parent.parent
        base = Path.lstat
        def simulate(path, *args, **kwargs):
            if path == junction:
                return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
            return base(path, *args, **kwargs)
        with patch.object(Path, 'lstat', simulate):
            self.assertEqual(self.scan(self.directory, junction, junction / 'dir'), 0)

    def test_skip_symlink_directories_and_files(self):
        target = self.image('nested/target.png', root=self.other)
        self.directory.mkdir()
        link = self.directory / 'link'
        try:
            link.symlink_to(self.other, target_is_directory=True)
            (self.directory / 'link.png').symlink_to(target)
        except (OSError, NotImplementedError):
            # Win32 without Developer Mode cannot create symlinks. Exercise the
            # lstat path with the same link mode reported on POSIX instead.
            if link.is_symlink():
                link.unlink()
            link.mkdir(exist_ok=True)
            self.image('nested/hidden.png', root=link)
            item = self.image('hidden.png')
            base = Path.lstat
            def simulate(path, *args, **kwargs):
                if path in (link, item):
                    return SimpleNamespace(st_mode=stat.S_IFLNK, st_ino=1, st_file_attributes=0)
                return base(path, *args, **kwargs)
            with patch.object(Path, 'lstat', simulate):
                self.assertEqual(self.scan(self.directory, link / 'nested'), 0)
        else:
            self.assertEqual(self.scan(self.directory, link / 'nested'), 0)

    def test_stability_wait_is_shared_and_changed_files_are_discovered_later(self):
        files = [self.image(f'{i}.png') for i in range(10)]
        seen = []
        def changing(path):
            seen.append(path)
            if path == files[1] and seen.count(path) == 2:
                path.write_bytes(path.read_bytes() + b'not done')
            return version(path)
        with patch.object(catalog, 'version', changing), patch.object(self.cat._closing, 'wait') as wait, \
             patch.object(time, 'monotonic', side_effect=[0, 0, 0.01]):
            self.assertEqual(self.cat.scan([self.directory], stable_seconds=0.01), 9)
            wait.assert_called_once_with(0.01)
        self.assertEqual(len(seen), 20)
        self.image('1.png')
        self.assertEqual(self.scan(), 1)
        self.assertEqual(self.scan(), 0)
        self.assertEqual(self.cat.stats()['queued'], 10)

    def test_cancel_during_wait_and_before_discovery(self):
        self.image()
        self.assertEqual(self.scan(cancel=lambda: True), 0)
        cancel = threading.Event()
        with patch.object(self.cat._closing, 'wait', side_effect=lambda _: cancel.set()):
            self.assertEqual(self.cat.scan([self.directory], stable_seconds=1.0, cancel=cancel), 0)
        self.assertIsNone(self.cat.claim())
        self.assertEqual(self.scan(), 1)

    def test_recovery_cannot_claim_stale_directories(self):
        self.image('one.png')
        self.image('two.png')
        other = self.image(root=self.other)
        self.assertEqual(self.scan(), 2)
        self.assertIsNotNone(self.cat.claim())
        self.restart()
        self.assertIsNone(self.cat.claim())
        self.assertEqual(self.scan(self.other), 1)
        self.assertEqual(self.cat.claim()[0], other)
        self.assertIsNone(self.cat.claim())
        self.assertEqual(self.scan(), 2)
        self.assertEqual(self.scan(self.other), 0)
        self.assertIsNone(self.cat.claim())

    def test_final_fingerprint_dedup_and_persistent_totals(self):
        path = self.image()
        self.assertEqual(self.scan(), 1)
        self.assertEqual(self.cat.claim(), (path, version(path)))
        self.image(state='pending', color='navy')
        final = version(path)
        self.cat.finish(path, 'optimized', final_version=final, digest='123', saved=42, level=2,
                        engine='OxiPNG', retries=1, reason='smaller')
        self.cat.finish(path, 'optimized', saved=42)
        self.assertEqual(self.cat.stats()['saved'], 42)
        self.assertEqual(self.scan(reoptimize=True), 0)
        record, = self.cat.recent(limit=1)
        self.assertEqual([record[x] for x in ('state','digest','saved','level','engine','retries','reason','version')],
                         ['optimized','123',42,2,'OxiPNG',1,'smaller',final])
        self.restart()
        self.assertEqual(self.cat.stats()['saved_bytes'], 42)
        self.assertEqual(self.scan(), 0)
        self.assertEqual(self.scan(reoptimize=True), 1)
        self.cat.claim()
        self.cat.finish(path, 'no_gain', saved=99)
        self.restart()
        self.assertEqual(self.scan(), 0)
        self.assertEqual(self.cat.stats()['saved_bytes'], 42)
        self.image(color='green')
        self.assertEqual(self.scan(), 1)

    def test_changed_after_scan_not_claimed_and_failure_retries_next_run_only(self):
        path = self.image()
        self.assertEqual(self.scan(), 1)
        path.unlink()
        self.assertIsNone(self.cat.claim())
        self.image(state='pending', color='white')
        self.assertEqual(self.scan(), 1)
        self.assertEqual(self.cat.claim()[0], path)
        self.cat.finish(path, 'failed', reason='timeout')
        self.assertEqual(self.scan(), 0)
        self.assertEqual(self.cat.stats()['failed'], 1)
        self.restart()
        self.assertEqual(self.scan(), 1)
        self.cat.claim()
        self.cat.finish(path, 'cancelled')
        self.assertEqual(self.scan(), 0)
        self.assertEqual(self.cat.recent(1)[0]['state'], 'cancelled')

    def test_new_version_can_supersede_queued_task(self):
        path = self.image()
        self.assertEqual(self.scan(), 1)
        newer = self.image('replacement.tmp', color='green')
        newer.replace(path)
        self.assertEqual(self.scan(), 1)
        self.assertEqual(self.cat.stats()['queued'], 1)
        self.assertEqual(self.cat.claim(), (path, version(path)))
        self.assertIsNone(self.cat.claim())

    def test_concurrent_claim_and_finish(self):
        paths = {self.image(f'item-{i}.png') for i in range(30)}
        with ThreadPoolExecutor(max_workers=5) as pool:
            self.assertEqual(sum(pool.map(lambda _: self.scan(), range(2))), 30)
            def worker(_):
                result = []
                while job := self.cat.claim():
                    self.cat.finish(job[0], 'optimized', saved=2)
                    result.append(job[0])
                return result
            claimed = [p for batch in pool.map(worker, range(5)) for p in batch]
        self.assertEqual(len(claimed), len(paths))
        self.assertEqual(set(claimed), paths)
        self.assertEqual(self.cat.stats()['saved'], 60)
        self.assertEqual(self.cat.stats()['optimized'], 30)
        self.assertEqual(self.scan(), 0)
