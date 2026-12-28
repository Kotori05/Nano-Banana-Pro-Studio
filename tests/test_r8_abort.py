import threading
import time
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import httpx
import requests

from nbp.generation import GenerationService, _gemini_generate_request
from nbp.openai_images import OpenAIConnectError
from nbp.params import GenerationParams
from nbp.queue_service import QueueService


class QueueAbortTests(unittest.TestCase):
    def setUp(self):
        self.service = GenerationService()
        self.queue = QueueService(self.service)
        params = GenerationParams(prompt="first", model_name="gpt-image-2", image_size="1K")
        self.queue.submit_group("first", [], 2, "Parameters Only", params, {}, "", "dummy",
                                prompts=["first", "second"])
        self.group_id = self.queue.group_choices()[0]
        self.clock = Mock(wraps=time)
        self.clock.sleep.return_value = None
        self.send = Mock(return_value=("ok", []))
        for p in (patch("nbp.queue_service.time", self.clock), patch("nbp.queue_service.save_last_params"),
                  patch("nbp.queue_service.log_queue_group_to_md"), patch("nbp.generation.call_openai_images", self.send)):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.queue.wait_for_idle)
        self.addCleanup(self.queue.abort)

    def abort_in_backoff(self, attempt):
        waiting = threading.Event()
        self.send.side_effect = [OpenAIConnectError("connect")] * attempt + [("unexpected", [])]

        def sleep(seconds):
            if self.send.call_count == attempt:
                waiting.set()
                time.sleep(seconds)

        self.clock.sleep.side_effect = sleep
        self.queue.start_group(self.group_id)
        self.assertTrue(waiting.wait(2))
        self.queue.abort()
        self.assertTrue(self.queue.wait_for_idle(2))
        group = self.queue.get_group(self.group_id)
        self.assertEqual(self.send.call_count, attempt)
        self.assertEqual(group["status"], "canceled")
        self.assertTrue(group["abort_requested"])
        self.assertEqual([item["status"] for item in group["items"]], ["skipped", "skipped"])
        self.assertNotIn("在途", group["error_msg"])

    def test_abort_first_backoff(self):
        self.abort_in_backoff(1)

    def test_abort_second_backoff(self):
        self.abort_in_backoff(2)

    def test_abort_between_submit_and_worker_entry(self):
        def abort_at_entry():
            self.queue.abort()
            return nullcontext()

        with patch("nbp.queue_service.suppress_last_params", side_effect=abort_at_entry), \
                patch.object(self.service, "generate") as generate:
            self.queue.start_group(self.group_id)
            self.assertTrue(self.queue.wait_for_idle(2))
            generate.assert_not_called()
        self.assertEqual(self.queue.get_group(self.group_id)["status"], "canceled")

    def test_abort_during_gemini_tls_retry(self):
        send = Mock(side_effect=httpx.ConnectError("EOF occurred in violation of protocol"))
        with patch.object(self.service, "generate", side_effect=lambda *a, **kw: _gemini_generate_request(send)), \
                patch("nbp.generation.time.sleep", side_effect=lambda _: self.queue.abort()):
            self.queue.start_group(self.group_id)
            self.assertTrue(self.queue.wait_for_idle(2))
        send.assert_called_once()
        self.assertEqual(self.queue.get_group(self.group_id)["status"], "canceled")

    def test_skip_item_in_backoff_does_not_skip_next(self):
        self.send.side_effect = [OpenAIConnectError("connect"), ("ok", [])]
        self.clock.sleep.side_effect = lambda _: self.queue.skip_item() if self.clock.sleep.call_count == 1 else None
        self.queue.start_group(self.group_id)
        self.assertTrue(self.queue.wait_for_idle(2))
        self.assertEqual([call.args[1].prompt for call in self.send.call_args_list], ["first", "second"])
        self.assertEqual(self.queue.get_group(self.group_id)["status"], "partial")

    def test_skip_group_in_backoff(self):
        self.send.side_effect = OpenAIConnectError("connect")
        self.clock.sleep.side_effect = lambda _: self.queue.skip_group() if self.clock.sleep.call_count == 1 else None
        self.queue.start_group(self.group_id)
        self.assertTrue(self.queue.wait_for_idle(2))
        self.send.assert_called_once()
        self.assertEqual(self.queue.get_group(self.group_id)["status"], "skipped")

    def test_abort_waiting_for_permit_never_dispatches_after_release(self):
        semaphore = self.service._semaphore
        semaphore.acquire()
        waiting = threading.Event()
        acquire = semaphore.acquire

        def blocked(**kwargs):
            waiting.set()
            return acquire(**kwargs)

        try:
            with patch.object(semaphore, "acquire", side_effect=blocked):
                self.queue.start_group(self.group_id)
                self.assertTrue(waiting.wait(2))
                self.queue.abort()
                self.assertTrue(self.queue.wait_for_idle(2))
                deadline = time.monotonic() + 2
                while self.service._waiting and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual((self.service._waiting, self.service._active), (0, 0))
        finally:
            semaphore.release()
        self.send.assert_not_called()
        self.assertNotIn("在途", self.queue.get_group(self.group_id)["error_msg"])

    def test_abort_in_flight_warns_and_stops_later_items(self):
        started, release, finished = threading.Event(), threading.Event(), threading.Event()

        def send(*args):
            started.set()
            release.wait(5)
            finished.set()
            return "late", []

        self.send.side_effect = send
        self.queue.start_group(self.group_id)
        try:
            self.assertTrue(started.wait(2))
            self.queue.abort()
            self.assertTrue(self.queue.wait_for_idle(2))
            self.assertIn("计费", self.queue.get_group(self.group_id)["error_msg"])
        finally:
            release.set()
        self.assertTrue(finished.wait(2))
        self.send.assert_called_once()
        self.assertEqual(self.queue.get_group(self.group_id)["status"], "canceled")

    def test_only_connect_error_retries(self):
        self.send.side_effect = [OpenAIConnectError("connect"), ("ok", []), requests.ReadTimeout("read")]
        self.queue.start_group(self.group_id)
        self.assertTrue(self.queue.wait_for_idle(2))
        self.assertEqual([call.args[1].prompt for call in self.send.call_args_list], ["first", "first", "second"])
        self.assertEqual(self.queue.get_group(self.group_id)["items"][1]["error"], "read")
