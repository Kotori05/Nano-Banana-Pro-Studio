import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from plugins.png_plugin import watchdog as w
from plugins.png_plugin.watchdog import psutil


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / '原图 image.png'
        self.source.write_bytes(b'original')
        self.output = self.root / 'output.png'
        self.now = 0.0
        self.ends = 10000
        self.messages = []
        self.cancel = threading.Event()
        self.child = Mock(pid=123, returncode=None)
        self.child.poll.side_effect = lambda: 0 if self.now >= self.ends else None
        self.process = Mock()
        self.process.cpu_times.return_value = Mock(user=0, system=0)
        self.process.io_counters.return_value = Mock(read_bytes=0, write_bytes=0, read_count=0, write_count=0)
        self.process.memory_info.side_effect = lambda: Mock(rss=100 if self.now == 5 else 20, peak_wset=50)

    def advance(self, seconds):
        self.now += seconds

    def run_fake(self, memory=None, notify=None, **kwargs):
        def launch(*args, **options):
            self.output.write_bytes(b'candidate')
            return self.child
        with patch.object(w.subprocess, 'Popen', side_effect=launch) as popen, \
                patch.object(w.psutil, 'Process', return_value=self.process), \
                patch.object(w, 'available_gib', side_effect=memory or (lambda: 8)), \
                patch.object(w.time, 'monotonic', side_effect=lambda: self.now), \
                patch.object(self.cancel, 'wait', side_effect=self.advance):
            self.popen = popen
            return w.run_trial('oxipng', self.source, self.output, 2, cancel=self.cancel,
                               notify=notify or self.messages.append, **kwargs)

    def test_sample_peak_and_command(self):
        self.ends = 10.5
        self.assertEqual(self.run_fake(), 100)
        args, options = self.popen.call_args
        self.assertEqual(args[0], ['oxipng', '-o', '2', '--nx', '-i', 'keep', '-t', '1',
                                  '--force', '--out', str(self.output), '--', str(self.source)])
        self.assertTrue(all(options[stream] == subprocess.DEVNULL for stream in ('stdin','stdout','stderr')))
        self.child.terminate.assert_not_called()
        self.assertEqual(self.output.read_bytes(), b'candidate')
        self.assertFalse(w._live)

    def test_stall_warning_then_stop_cleanup_and_kill_escalation(self):
        self.child.wait.side_effect = [subprocess.TimeoutExpired('test', 2), 1]
        with self.assertRaises(w.Stalled):
            self.run_fake()
        self.assertEqual(self.now, 300)
        self.assertEqual(len(self.messages), 1)
        self.assertIn('120', self.messages[0])
        self.child.terminate.assert_called_once()
        self.child.kill.assert_called_once()
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source.read_bytes(), b'original')
        self.assertFalse(w._live)

    def test_progress_keeps_baseline_alive_past_1800(self):
        self.ends = 1806
        self.process.cpu_times.side_effect = lambda: Mock(user=self.now if self.now <= 900 else 900, system=0)
        self.process.io_counters.side_effect = lambda: Mock(read_bytes=max(self.now-900, 0), write_bytes=0, read_count=0, write_count=0)
        self.run_fake()
        self.assertEqual(len(self.messages), 1)
        self.assertIn('1800', self.messages[0])
        self.child.terminate.assert_not_called()

    def test_memory_pause_excludes_idle_and_extra_budget(self):
        self.ends = 410
        self.assertEqual(self.run_fake(memory=lambda: 1 if 5 <= self.now < 405 else 8, budget=9), 100)
        self.assertEqual(len(self.messages), 2)
        self.child.terminate.assert_not_called()
        self.child.suspend.assert_not_called()

    def test_small_budget_and_wall_limit(self):
        with self.assertRaises(w.BudgetExceeded):
            self.run_fake(budget=1.5)
        self.assertEqual(self.now, 1.5)
        self.now = 0
        with self.assertRaises(w.BudgetExceeded):
            self.run_fake(memory=lambda: 1, hard_limit=7.25)
        self.assertEqual(self.now, 7.25)
        self.assertFalse(self.output.exists())

    def test_no_start_with_existing_output_or_empty_budget(self):
        with self.assertRaises(w.BudgetExceeded):
            self.run_fake(budget=0)
        self.popen.assert_not_called()
        self.output.write_bytes(b'untouched')
        with self.assertRaises(w.TrialError):
            self.run_fake()
        self.popen.assert_not_called()
        self.assertEqual(self.output.read_bytes(), b'untouched')

    def test_cancel_before_and_during_trial(self):
        self.cancel.set()
        with self.assertRaises(w.Cancelled):
            self.run_fake()
        self.popen.assert_not_called()
        self.cancel.clear()
        def advance(seconds):
            self.now += seconds
            self.cancel.set()
        self.advance = advance
        with self.assertRaises(w.Cancelled):
            self.run_fake()
        self.child.terminate.assert_called_once()
        self.assertFalse(self.output.exists())

    def test_callback_exception_cleans_up(self):
        with self.assertRaisesRegex(RuntimeError, 'bad callback'):
            self.run_fake(notify=Mock(side_effect=RuntimeError('bad callback')))
        self.child.terminate.assert_called_once()
        self.assertFalse(self.output.exists())

    def test_missing_counters_do_not_trigger_false_stalls(self):
        self.ends = 345
        self.process.io_counters.side_effect = psutil.AccessDenied(123)
        self.assertEqual(self.run_fake(), 100)
        self.assertFalse(self.messages)

    def test_owner_shutdown_terminates_child(self):
        with patch.object(w.threading, 'main_thread', return_value=Mock(is_alive=Mock(return_value=False))):
            with self.assertRaises(w.Cancelled):
                self.run_fake()
        self.child.terminate.assert_called_once()
        self.assertFalse(self.output.exists())
        self.assertFalse(w._live)

    def test_explicit_hard_limit_terminates_even_with_cpu_activity(self):
        self.process.cpu_times.side_effect = lambda: Mock(user=self.now, system=0)
        with self.assertRaises(w.BudgetExceeded):
            self.run_fake(hard_limit=1810)
        self.assertEqual(self.now, 1810)
        self.child.terminate.assert_called_once()
        self.assertFalse(self.output.exists())

    def test_exit_error_discards_partial(self):
        self.child.poll.side_effect = lambda: 3
        with self.assertRaisesRegex(w.TrialError, 'code 3'):
            self.run_fake()
        self.assertFalse(self.output.exists())

    def test_real_engine(self):
        exe = os.environ.get('OXIPNG_BIN') or shutil.which('oxipng')
        if not exe:
            candidate = Path(__file__).resolve().parents[1] / 'tools' / ('oxipng.exe' if os.name == 'nt' else 'oxipng')
            if not candidate.is_file():
                self.skipTest('OxiPNG not available')
            exe = str(candidate)
        self.assertGreater(w.available_gib(), 0)
        self.assertIn('oxipng', w.engine_version(exe).lower())
        self.assertEqual(w.engine_version(str(self.root / 'absent')), 'unknown')
        Image.new('RGBA', (50, 50), (10, 20, 30, 0)).save(self.source)
        original = self.source.read_bytes()
        peak = w.run_trial(exe, self.source, self.output, 2, cancel=self.cancel, notify=self.messages.append)
        self.assertGreaterEqual(peak, 0)
        self.assertEqual(self.source.read_bytes(), original)
        with Image.open(self.output) as image:
            self.assertEqual(image.getpixel((0, 0)), (10, 20, 30, 0))


if __name__ == '__main__':
    unittest.main()
