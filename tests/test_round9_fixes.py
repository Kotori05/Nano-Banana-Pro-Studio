"""Console output must remain attributable when tasks interleave."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
import json
import os
import threading
import unittest
from unittest.mock import patch

from nbp.diagnostics import event, image_reporter, operation_trace


class ConsoleTests(unittest.TestCase):
    def test_interleaved_tasks(self):
        barrier = threading.Barrier(2)
        def run(task):
            with operation_trace('Google', 'nb3', 'private-token', task_id=task, mode='batch'):
                event('SEND', batch_size=2, config={'prompt': 'private prompt'})
                barrier.wait(timeout=4)
                event('TASK_ID', remote_id='batches/' + task)
            with operation_trace('Google', 'nb3', 'private-token', task_id=task, mode='batch',
                                 first=False, attempt=2):
                event('POLL_START')
                event('RECV', stats={'requestCount': '2', 'successfulRequestCount': '1'})
                event('POLL', status='running', remote_status='running', next_delay_s=60)
                image_reporter(task + '.png', 'nb3')(resolution='8192x8192', original_mib=102.065)
                event('POLL_ERROR', error='private-token\nnetwork timeout', next_delay_s=60)
                event('POLL', status='completed', image_count=2)

        buf = StringIO()
        ids = ['a5093356aa', '5c395e56bb']
        with patch.dict(os.environ, BANANA_TASK_LOG='compact'), redirect_stdout(buf), ThreadPoolExecutor(2) as pool:
            list(pool.map(run, ids))
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), 12)
        self.assertNotIn('private', buf.getvalue())
        for task in ids:
            own = [line for line in lines if '#' + task[:8] in line]
            self.assertEqual(len(own), 6)
            self.assertIn('batches/' + task, own[1])
            self.assertIn('成功 1/2', own[2])
            self.assertIn('60s', own[2])
            self.assertIn(task + '.png', own[3])
            self.assertIn('network timeout', own[4])
            self.assertIn('完成 · 2 张', own[5])

    def test_verbose_trace_keeps_fields_and_redacts(self):
        buf = StringIO()
        with patch.dict(os.environ, BANANA_TASK_LOG='json'), redirect_stdout(buf), \
                operation_trace('OpenAI', 'model', 'private-token', task_id='1234567890', mode='background'):
            event('RECV', state='running', data='private binary', message='private-token')
        self.assertNotIn('private', buf.getvalue())
        data = json.loads(buf.getvalue().split(' ', 4)[4])
        self.assertEqual((data['task_id'], data['state']), ('12345678', 'running'))

    def test_broken_console_is_nonfatal(self):
        with patch('builtins.print', side_effect=OSError()), operation_trace('Google', 'm', task_id='abcd'):
            event('POLL', status='completed')

    def test_remote_id_printed_before_storage_failure(self):
        from nbp.task_runtime import TaskRuntime
        from unittest.mock import Mock
        store = Mock()
        store.get.side_effect = OSError('offline simulated disk failure')
        buf = StringIO()
        with redirect_stdout(buf), self.assertRaises(OSError), operation_trace('Google', 'm', task_id='abc', mode='batch'):
            TaskRuntime(store)._attach('abc', 'batches/recovery', {'done': False})
        self.assertIn('batches/recovery', buf.getvalue())
