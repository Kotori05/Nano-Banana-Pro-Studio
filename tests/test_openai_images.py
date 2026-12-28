from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from PIL import Image

from nbp.config import ASPECT_RATIO_OPTIONS, OPENAI_IMAGE_MODELS, load_openai_api_key_from_file
from nbp.costing import cost_from_usage, get_ledger, reset_ledger
from nbp.generation import GenerationService
from nbp.openai_images import call_openai_images, is_openai_image_model, openai_image_size
from nbp.params import GenerationParams, load_last_params
from nbp.png_metadata import read_png_parameters
from nbp.queue_service import QueueService


class OpenAIImagesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        original_cwd = Path.cwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, original_cwd)
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "", "GOOGLE_CLOUD_API_KEY": "google-key"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.params = GenerationParams(prompt="A blue bird", model_name="gpt-image-2", image_size="2K")
        buffer = io.BytesIO()
        Image.new("RGB", (32, 32), "blue").save(buffer, format="PNG")
        self.encoded_image = base64.b64encode(buffer.getvalue()).decode("ascii")
        self.post = patch("nbp.openai_images.requests.post")
        self.mock_post = self.post.start()
        self.addCleanup(self.post.stop)
        self.mock_post.return_value = self.response({"data": [{"b64_json": self.encoded_image}]})

    @staticmethod
    def response(body, status=200):
        return Mock(status_code=status, ok=status < 400, json=Mock(return_value=body))

    def test_console_reports_openai_success_and_failure_without_credentials(self):
        from contextlib import redirect_stdout

        self.params.model_name = 'gpt-image-2.6-sunburst'
        with redirect_stdout(io.StringIO()) as output:
            call_openai_images('test-key', self.params, [], [])
            self.mock_post.return_value = self.response({'error': {'message': 'invalid test-key'}}, 401)
            with self.assertRaises(RuntimeError):
                call_openai_images('test-key', self.params, [], [])
        log = output.getvalue()
        for value in ('[SEND]', '[RECV]', '[ERROR]', '401', '2048x1152', 'gpt-image-2.6-sunburst'):
            self.assertIn(value, log)
        self.assertNotIn('test-key', log)
        self.assertNotIn(self.encoded_image, log)

    def test_generation_for_each_official_model_and_metadata(self):
        for model in OPENAI_IMAGE_MODELS:
            with self.subTest(model=model):
                self.params.model_name = model
                text, paths = call_openai_images("  openai-key  ", self.params, [], [])
                args, kwargs = self.mock_post.call_args
                self.assertEqual(args[0], "https://api.openai.com/v1/images/generations")
                self.assertEqual(kwargs["headers"]["Authorization"], "Bearer openai-key")
                self.assertEqual(kwargs["json"]["model"], model)
                self.assertEqual(kwargs["json"]["size"], "2048x1152")
                self.assertEqual(set(kwargs["json"]), {"model", "prompt", "size", "n", "output_format", "quality", "background"})
                saved, raw = read_png_parameters(paths[0])
                self.assertEqual(saved.model_name, model)
                self.assertEqual(saved.extra["openai_size"], "2048x1152")
                self.assertIn(model, text)
                self.assertNotIn("openai-key", raw)
                self.assertNotIn("openai-key", Path("last_params.json").read_text())
                self.assertEqual(load_last_params().model_name, model)

    def test_references_use_multipart_edits_and_include_history(self):
        Image.new("RGB", (24, 24), "red").save("input.bmp")
        Image.new("RGB", (24, 24), "blue").save("previous.png")
        history = [{"role": "user", "text": "Draw a bird", "images": ["input.bmp"]},
                   {"role": "model", "text": "Done", "images": ["previous.png"]}]
        self.params.system_instruction = "Keep the style"
        call_openai_images("key", self.params, history, ["input.bmp"])
        args, kwargs = self.mock_post.call_args
        self.assertTrue(args[0].endswith("/images/edits"))
        self.assertNotIn("json", kwargs)
        self.assertEqual(len(kwargs["files"]), 2)
        for name, (filename, data, mime) in kwargs["files"]:
            self.assertEqual(name, "image[]")
            self.assertEqual(mime, "image/png")
            self.assertEqual(Image.open(io.BytesIO(data)).format, "PNG")
        for text in ("Keep the style", "User: Draw a bird", "Assistant: Done", "A blue bird"):
            self.assertIn(text, kwargs["data"]["prompt"])

    def test_environment_key_and_explicit_override(self):
        os.environ["OPENAI_API_KEY"] = "env-key"
        call_openai_images("", self.params, [], [])
        self.assertEqual(self.mock_post.call_args.kwargs["headers"]["Authorization"], "Bearer env-key")
        call_openai_images("override-key", self.params, [], [])
        self.assertEqual(self.mock_post.call_args.kwargs["headers"]["Authorization"], "Bearer override-key")

    def test_missing_key_never_uses_google_credentials(self):
        with self.assertRaisesRegex(RuntimeError, "OpenAI API Key"):
            call_openai_images(" ", self.params, [], [])
        self.mock_post.assert_not_called()

    def test_all_ui_sizes_satisfy_api_limits(self):
        for aspect in ASPECT_RATIO_OPTIONS + ["1:3", "3:1"]:
            for size in ("1K", "2K", "4K"):
                ratio = aspect.split()[0]
                a, b = map(int, ratio.split(":"))
                if max(a, b) / min(a, b) > 3:
                    with self.assertRaises(ValueError):
                        openai_image_size(aspect, size)
                    continue
                with self.subTest(aspect=aspect, size=size):
                    width, height = map(int, openai_image_size(aspect, size).split("x"))
                    self.assertEqual(width % 16, 0)
                    self.assertEqual(height % 16, 0)
                    self.assertLessEqual(max(width, height), 3840)
                    self.assertLessEqual(max(width, height) / min(width, height), 3)
                    self.assertTrue(655360 <= width * height <= 8294400)
                    self.assertAlmostEqual(width / height, a / b, delta=0.12)
        self.assertEqual(openai_image_size("16:9", "4K"), "3840x2160")
        self.assertEqual(openai_image_size("1:1", "4K"), "2880x2880")
        self.assertEqual(openai_image_size("9:16", "4K"), "2160x3840")

    def test_bad_inputs_fail_before_network_request(self):
        for refs, prompt, aspect in [(["missing.png"], "bird", "16:9"),
                                     ([str(i) for i in range(17)], "bird", "16:9"),
                                     ([], "x" * 32001, "16:9"), ([], "bird", "8:1")]:
            with self.subTest(aspect=aspect, refs=len(refs), prompt_length=len(prompt)):
                self.params.prompt, self.params.aspect_ratio = prompt, aspect
                with self.assertRaises(ValueError):
                    call_openai_images("key", self.params, [], refs)
        self.mock_post.assert_not_called()

    def test_error_messages_are_useful_and_redact_credentials(self):
        for status in (401, 403, 429, 500, 503):
            self.mock_post.return_value = self.response({"error": {"message": "Invalid secret-key"}}, status)
            with self.assertRaises(RuntimeError) as raised:
                call_openai_images("secret-key", self.params, [], [])
            self.assertIn(f"HTTP {status}", str(raised.exception))
            self.assertNotIn("secret-key", str(raised.exception))
        # Parameters are saved BEFORE dispatch, so a failed request is still
        # recoverable. The API key must never enter this file.
        self.assertEqual(load_last_params().prompt, "A blue bird")
        self.assertNotIn("secret-key", Path("last_params.json").read_text(encoding="utf-8"))

    def test_empty_and_invalid_image_responses_fail(self):
        for body in ({"data": []}, {"data": [{}]}, {"data": [{"b64_json": "!not base64"}]},
                     {"data": [{"b64_json": base64.b64encode(b"not an image").decode()}]}, []):
            with self.subTest(body=body):
                self.mock_post.return_value = self.response(body)
                with self.assertRaises(RuntimeError):
                    call_openai_images("key", self.params, [], [])
        self.assertEqual(load_last_params().model_name, "gpt-image-2")

    def test_non_json_and_network_failures(self):
        self.mock_post.return_value.json.side_effect = ValueError("not JSON")
        with self.assertRaisesRegex(RuntimeError, "响应中断"):
            call_openai_images("key", self.params, [], [])
        for error, expected in [(requests.Timeout(), "未自动重试"), (requests.ConnectionError(), "未自动重试")]:
            self.mock_post.side_effect = error
            with self.assertRaisesRegex(RuntimeError, expected):
                call_openai_images("key", self.params, [], [])

    def test_disable_png_parameters(self):
        self.params.save_png_parameters = False
        _, paths = call_openai_images("key", self.params, [], [])
        with self.assertRaisesRegex(ValueError, "不包含生成参数"):
            read_png_parameters(paths[0])

    def test_service_routes_providers_and_releases_semaphore_after_error(self):
        service = GenerationService()
        with patch("nbp.generation.call_openai_images", side_effect=RuntimeError("failed")) as openai, \
                patch("nbp.generation.call_gemini_vertex", return_value=("gemini", [])) as gemini:
            with self.assertRaises(RuntimeError):
                service.generate("google", self.params, openai_api_key="openai")
            openai.assert_called_once_with("openai", self.params, [], [])
            gemini.assert_not_called()
            self.assertEqual(service._active, 0)
            self.params.model_name = "gemini-3-pro-image-preview"
            self.assertEqual(service.generate("google", self.params, openai_api_key="openai"), ("gemini", []))
            gemini.assert_called_once_with("google", self.params, [], [])

    def test_queue_retains_key_per_group_without_exporting_it(self):
        service = GenerationService()
        queue = QueueService(service)
        for key in ("first-key", "second-key"):
            queue.submit_group("bird", [], 1, "Parameters Only", self.params, {}, "google", openai_api_key=key)
        with patch.object(service, "generate", return_value=("ok", [])) as generate:
            for group, key in zip(queue._groups, ("first-key", "second-key")):
                queue._run_item(group, group["items"][0])
                self.assertEqual(generate.call_args.kwargs, {"openai_api_key": key})
                self.assertEqual(group["items"][0]["status"], "completed")
                self.assertNotIn(key, json.dumps(group["base_params"].public_dict()))

    def test_file_credentials_and_environment_precedence(self):
        Path("OPENAI_API_KEY.txt").write_text("\ufeff file-key\n", encoding="utf-8")
        load_openai_api_key_from_file()
        self.assertEqual(os.environ["OPENAI_API_KEY"], "file-key")
        os.environ["OPENAI_API_KEY"] = "env-key"
        load_openai_api_key_from_file()
        self.assertEqual(os.environ["OPENAI_API_KEY"], "env-key")

    def test_snapshots_route_to_openai(self):
        for model in OPENAI_IMAGE_MODELS:
            self.assertTrue(is_openai_image_model(model))
            self.assertTrue(is_openai_image_model(model + "-2026-09-08"))
        self.assertFalse(is_openai_image_model("gemini-3-pro-image-preview"))

    def test_gpt_image_options_and_strict_21_9_pixels(self):
        self.assertEqual(openai_image_size("16:9", "4K"), "3840x2160")
        self.assertEqual(openai_image_size("21:9", "4K"), "3808x1632")
        self.params.extra.update(openai_quality="high", openai_format="webp", openai_compression=80,
                                 openai_background="transparent", openai_n=2)
        self.mock_post.return_value = self.response({"data": [{"b64_json": self.encoded_image}] * 2})
        call_openai_images("key", self.params, [], [])
        payload = self.mock_post.call_args.kwargs["json"]
        self.assertEqual(payload["quality"], "high")
        self.assertEqual(payload["output_format"], "webp")
        self.assertEqual(payload["output_compression"], 80)
        self.assertEqual(payload["background"], "transparent")
        self.assertEqual(payload["n"], 2)
        self.params.extra["openai_background"] = "transparent"
        self.params.extra["openai_format"] = "jpeg"
        with self.assertRaisesRegex(ValueError, "透明背景"):
            call_openai_images("key", self.params, [], [])

    def test_direct_images_usage_settles_same_ledger_entry(self):
        reset_ledger()
        usage = {"output_tokens": 1000, "usage_metadata": {"output_tokens": 1000}}
        self.mock_post.return_value = self.response({"data": [{"b64_json": self.encoded_image}], "usage": usage})
        call_openai_images("key", self.params, [], [])
        charges = get_ledger().snapshot()
        self.assertEqual(len(charges), 1)
        self.assertFalse(charges[0].estimate)
        expected = cost_from_usage("OpenAI", self.params.model_name, "standard", usage, image_count=1)
        self.assertIsNotNone(expected)
        self.assertAlmostEqual(charges[0].amount_usd, expected[0])

    def test_openai_timeout_in_queue_is_unknown_and_posted_only_once(self):
        reset_ledger()
        self.mock_post.side_effect = requests.ReadTimeout("")
        service = GenerationService(max_concurrency=1)
        queue = QueueService(service)
        queue.submit_group("A bird", [], 1, "仅参数变化", self.params, {}, "google", openai_api_key="key")
        group_id = queue.group_choices()[0]
        queue.resume_group(group_id)
        deadline = time.monotonic() + 4
        group = queue.get_group(group_id)
        while time.monotonic() < deadline and group["status"] not in {"completed", "failed"}:
            time.sleep(0.03)
            group = queue.get_group(group_id)
        self.assertEqual(group["items"][0]["status"], "failed")
        self.assertIn("未自动重试", group["items"][0]["error"])
        self.assertEqual(self.mock_post.call_count, 1)
        self.assertEqual(len(get_ledger().snapshot()), 1)

    def test_queue_never_retries_http_errors_timeout_text_or_interrupted_response(self):
        ref = Path("target.png")
        Image.new("RGB", (32, 32), (10, 20, 30)).save(ref)
        def run_case(label, *, status=None, interrupted=False, bad_json_message=None, edit=False):
            self.mock_post.reset_mock()
            self.mock_post.side_effect = None
            if bad_json_message is not None:
                response = self.response({"error": {"message": bad_json_message}}, status or 400)
                self.mock_post.return_value = response
            elif interrupted:
                self.mock_post.return_value = self.response({}, 200)
                self.mock_post.return_value.json.side_effect = ValueError("connection lost")
            else:
                self.mock_post.return_value = self.response({"error": {"message": bad_json_message or "timeout"}}, status)
            params = GenerationParams(prompt="A bird", model_name="gpt-image-2.6-flare",
                                      image_size="1K", aspect_ratio="1:1")
            queue = QueueService(GenerationService(max_concurrency=1))
            queue.submit_group("A bird", [str(ref)] if edit else [], 1, "仅参数变化",
                               params, {}, "google", openai_api_key="key")
            queue.resume_group(queue.group_choices()[0])
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and queue.snapshot()[0]["status"] != "failed":
                time.sleep(0.02)
            group = queue.snapshot()[0]
            self.assertEqual(group["status"], "failed", label)
            self.assertEqual(self.mock_post.call_count, 1, label)
            return group
        for status in (429, 500, 503):
            with self.subTest(status=status):
                run_case(f"generation HTTP {status}", status=status)
                run_case(f"edit HTTP {status}", status=status, edit=True)
        with self.subTest("4xx text mentions timeout"):
            run_case("4xx timeout text", status=400, bad_json_message="request timed out")
        with self.subTest("interrupted 200 response"):
            run_case("interrupted JSON", interrupted=True)

    def test_queue_connect_timeout_retries_finite_times_only(self):
        def run():
            self.mock_post.reset_mock()
            self.mock_post.side_effect = requests.ConnectTimeout()
            self.mock_post.return_value = None
            params = GenerationParams(prompt="A bird", model_name="gpt-image-2.6-flare",
                                      image_size="1K", aspect_ratio="1:1")
            queue = QueueService(GenerationService(max_concurrency=1))
            queue.submit_group("A bird", [], 1, "仅参数变化", params, {}, "google", openai_api_key="key")
            queue.resume_group(queue.group_choices()[0])
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline and queue.snapshot()[0]["status"] != "failed":
                time.sleep(0.02)
            return queue.snapshot()[0]
        with patch("nbp.queue_service.time.sleep"):
            group = run()
        self.assertEqual(group["status"], "failed")
        self.assertEqual(self.mock_post.call_count, 3)
        self.assertIn("连接建立超时", group["items"][0]["error"])


if __name__ == "__main__":
    unittest.main()
