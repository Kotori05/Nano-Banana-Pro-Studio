from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from plugins.png_plugin import guard
from plugins.png_plugin.guard import UnsafeFile, publish, snapshot, version


class GuardTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.folder = self.root / 'photos'
        self.folder.mkdir()
        self.path = self.folder / 'source image.png'
        self.dest = self.root / 'snapshot.png'
        self.candidate = self.root / 'smaller.png'
        self.raw = b'original' * 200000 + b'end'
        self.path.write_bytes(self.raw)
        self.candidate.write_bytes(b'candidate')
        self.digest = hashlib.sha256(self.raw).hexdigest()
        self.expected = version(self.path)

    def publish(self):
        publish(self.path, self.candidate, self.expected, self.digest)

    def test_version_avoids_hash_and_tracks_parent_identity(self):
        with patch.object(hashlib, 'sha256', side_effect=AssertionError('unexpected hash')):
            self.assertEqual(version(self.path), self.expected)
        self.assertNotIn(self.digest, self.expected)
        self.folder.rename(self.root / 'previous')
        self.folder.mkdir()
        (self.root / 'previous' / self.path.name).rename(self.path)
        self.assertNotEqual(version(self.path), self.expected)
        with self.assertRaises(UnsafeFile):
            self.publish()

    def test_snapshot_then_publish_keeps_times(self):
        initial = self.path.stat()
        self.assertEqual(snapshot(self.path, self.dest, self.expected), self.digest)
        self.assertEqual(self.dest.read_bytes(), self.raw)
        self.publish()
        self.assertEqual(self.path.stat().st_mtime_ns, initial.st_mtime_ns)
        if os.name == 'nt':
            self.assertEqual(self.path.stat().st_ctime_ns, initial.st_ctime_ns)
        self.assertEqual(self.path.read_bytes(), b'candidate')
        self.assertFalse(self.candidate.exists())

    def test_candidate_digest_checked_under_lock_before_times(self):
        digest = hashlib.sha256(b'candidate').hexdigest()
        self.candidate.write_bytes(b'candidaXX')
        with self.assertRaisesRegex(UnsafeFile, 'Candidate fingerprint'):
            publish(self.path, self.candidate, self.expected, self.digest, candidate_digest=digest)
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.candidate.write_bytes(b'candidate')
        before = self.path.stat()
        publish(self.path, self.candidate, self.expected, self.digest, candidate_digest=digest)
        self.assertEqual(self.path.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertNotEqual(version(self.path), self.expected)
        self.assertEqual(self.path.read_bytes(), b'candidate')

    def test_no_existing_destination(self):
        self.dest.write_bytes(b'keep')
        with self.assertRaises(UnsafeFile):
            snapshot(self.path, self.dest, self.expected)
        self.assertEqual(self.dest.read_bytes(), b'keep')

    def test_same_size_same_mtime_replacement(self):
        info = self.path.stat()
        newer = self.root / 'new.png'
        newer.write_bytes(self.raw)
        os.utime(newer, ns=(info.st_atime_ns, info.st_mtime_ns))
        os.replace(newer, self.path)
        self.assertNotEqual(version(self.path), self.expected)
        with self.assertRaises(UnsafeFile):
            self.publish()
        with self.assertRaises(UnsafeFile):
            snapshot(self.path, self.dest, self.expected)
        self.assertFalse(self.dest.exists())

    def test_same_inode_same_size_and_restored_times_final_hash(self):
        initial = self.path.stat()
        with self.path.open('r+b') as writer:
            writer.seek(-1, os.SEEK_END)
            writer.write(b'X')
        os.utime(self.path, ns=(initial.st_atime_ns, initial.st_mtime_ns))
        # Deliberately supply a fresh cheap version to exercise SHA even on Linux.
        self.expected = version(self.path)
        with self.assertRaisesRegex(UnsafeFile, 'fingerprint'):
            self.publish()
        self.assertEqual(self.path.read_bytes(), self.raw[:-1] + b'X')

    def test_zero_equal_larger_rejected(self):
        for data in (b'', self.raw, self.raw + b'1'):
            with self.subTest(size=len(data)):
                self.candidate.write_bytes(data)
                with self.assertRaises(UnsafeFile):
                    self.publish()
                self.assertEqual(self.path.read_bytes(), self.raw)

    def test_open_writer_without_cooperative_lock(self):
        with self.path.open('r+b'):
            with self.assertRaises(UnsafeFile):
                snapshot(self.path, self.dest, self.expected)
            with self.assertRaises(UnsafeFile):
                self.publish()
        with self.candidate.open('r+b'):
            with self.assertRaises(UnsafeFile):
                self.publish()
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_no_unlocked_fallback(self):
        with patch.object(guard, '_protect', side_effect=PermissionError('lock unavailable')):
            with self.assertRaises(UnsafeFile):
                self.publish()
            with self.assertRaises(UnsafeFile):
                snapshot(self.path, self.dest, self.expected)
        with patch.object(guard, '_rename', side_effect=OSError('unsupported')):
            with self.assertRaises(UnsafeFile):
                self.publish()
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.assertTrue(self.candidate.exists())

    def test_rejects_hard_links_and_directories(self):
        with self.assertRaises(UnsafeFile):
            version(self.folder)
        os.link(self.path, self.dest)
        with self.assertRaises(UnsafeFile):
            version(self.path)
        with self.assertRaises(UnsafeFile):
            self.publish()
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_directory_link_and_linked_output(self):
        alias = self.root / 'redirect'
        if os.name == 'nt':
            subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', str(alias), str(self.folder)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        else:
            alias.symlink_to(self.folder, target_is_directory=True)
        with self.assertRaises(UnsafeFile):
            version(alias / self.path.name)
        with self.assertRaises(UnsafeFile):
            snapshot(self.path, alias / 'copy.png', self.expected)
        self.assertFalse((self.folder / 'copy.png').exists())

    def test_renamed_source_during_hash(self):
        original = guard._stream
        old = self.root / 'renamed.png'
        def rename(fd, *args):
            digest = original(fd, *args)
            self.path.rename(old)
            self.path.write_bytes(b'changed')
            return digest
        with patch.object(guard, '_stream', side_effect=rename), self.assertRaises(UnsafeFile):
            self.publish()
        self.assertEqual(self.path.read_bytes(), b'changed')
        self.assertEqual(old.read_bytes(), self.raw)
        self.assertTrue(self.candidate.exists())

    @unittest.skipUnless(os.name == 'nt', 'Windows mandatory sharing')
    def test_writer_blocked_during_full_read(self):
        original = guard._stream
        def check(fd, *args):
            with self.assertRaises(PermissionError):
                self.path.open('r+b')
            with self.assertRaises(PermissionError):
                self.folder.rename(self.root / 'moved')
            return original(fd, *args)
        with patch.object(guard, '_stream', side_effect=check):
            self.assertEqual(snapshot(self.path, self.dest, self.expected), self.digest)
            self.publish()

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux directory pinning')
    def test_parent_swap_during_hash(self):
        original = guard._stream
        def swap(fd, *args):
            digest = original(fd, *args)
            self.folder.rename(self.root / 'old')
            self.folder.mkdir()
            self.path.write_bytes(b'not ours')
            return digest
        with patch.object(guard, '_stream', side_effect=swap), self.assertRaises(UnsafeFile):
            self.publish()
        self.assertEqual(self.path.read_bytes(), b'not ours')
        self.assertEqual((self.root / 'old' / self.path.name).read_bytes(), self.raw)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux lease')
    def test_breaking_lease_aborts_publish(self):
        original = guard._stream
        def try_write(fd, *args):
            with self.assertRaises(BlockingIOError):
                os.open(self.path, os.O_WRONLY | os.O_NONBLOCK)
            return original(fd, *args)
        with patch.object(guard, '_stream', side_effect=try_write), self.assertRaises(UnsafeFile):
            self.publish()
        self.assertEqual(self.path.read_bytes(), self.raw)
