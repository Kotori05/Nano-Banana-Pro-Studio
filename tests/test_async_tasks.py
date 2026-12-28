from __future__ import annotations

import asyncio
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

import httpx
from PIL import Image

from nbp.costing import CostLedger, cost_from_usage, estimate_cost, reset_ledger
from nbp.generation import call_gemini_vertex
from nbp.params import GenerationParams, load_last_params
from nbp.task_runtime import TaskInputError, TaskRuntime
from nbp.task_store import TaskStore


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 18), (18, 77, 111)).save(buffer, "PNG")
    return buffer.getvalue()


PNG = png_bytes()
PNG64 = base64.b64encode(PNG).decode()
KEY = "sk-test-never-persist-this-credential"


class RoutingTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict] = []

    async def handle_async_request(self, request):
        body = await request.aread()
        record = {"method": request.method, "url": str(request.url), "body": body,
                  "headers": dict(request.headers)}
        self.calls.append(record)
        result = self.handler(record)
        if isinstance(result, BaseException):
            raise result
        return result


def response(status=200, body=None, *, json_body=False, content=None):
    if json_body:
        return httpx.Response(status, json=body)
    return httpx.Response(status, content=content if content is not None else
                          (json.dumps(body).encode() if body is not None else b""))


class AsyncRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old_cwd = Path.cwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, self.old_cwd)
        self.store = TaskStore(Path(self.temp.name) / "state" / "tasks.sqlite3")
        self.runtime = TaskRuntime(self.store)
        self.addCleanup(self.runtime.close)
        reset_ledger()

    def run_with_transport(self, transport, action):
        original = httpx.AsyncClient
        def client(*args, **kwargs):
            kwargs["transport"] = transport
            return original(*args, **kwargs)
        with patch("nbp.task_runtime.httpx.AsyncClient", side_effect=client):
            action()
            self.runtime.wait_for_idle(4)

    def test_google_background_submit_poll_save_and_cost(self):
        payload = {
            "id": "interactions/abc", "status": "in_progress", "model": "gemini-nano-banana-3",
            "steps": [],
        }
        completed = {
            "id": "interactions/abc", "status": "completed", "model": "gemini-nano-banana-3",
            "steps": [{"type": "model_output", "content": [
                {"type": "text", "text": "A painted bird."},
                {"type": "image", "mime_type": "image/png", "data": PNG64},
            ]}],
            "usage": {"total_input_tokens": 120, "output_tokens_details": {"image_tokens": 1120}},
        }
        state = {"gets": 0, "params_seen_before_send": None}
        def handler(call):
            if call["method"] == "POST":
                self.assertIn("background", json.loads(call["body"]))
                self.assertIs(json.loads(call["body"])["background"], True)
                self.assertIs(json.loads(call["body"])["store"], True)
                self.assertIsNotNone(load_last_params().prompt)  # saved before network
                state["params_seen_before_send"] = load_last_params().prompt
                return response(200, payload, json_body=True)
            state["gets"] += 1
            return response(200, completed, json_body=True)
        transport = RoutingTransport(handler)
        params = GenerationParams(prompt="A painted bird", model_name="gemini-nano-banana-3", image_size="1K")
        params.extra["user_images"] = []
        def action():
            job = self.runtime.submit("background", params, google_key=KEY, openai_key="")
            self.assertEqual(job["status"], "creating")
            self.assertNotIn(KEY, repr(job))
        self.run_with_transport(transport, action)
        job = self.store.list()[0]
        self.assertEqual(job["status"], "completed", job.get("error"))
        self.assertEqual(job["remote_id"], "interactions/abc")
        self.assertEqual(len(job["result_json"]), 1)
        self.assertTrue(Path(job["result_json"][0]).is_file())
        self.assertEqual(job["model"], "gemini-nano-banana-3")
        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(transport.calls[0]["method"], "POST")
        # Hard-coded official standard basic output rate: $0.0336 for one 1K image.
        self.assertAlmostEqual(job["estimate_usd"], .0336)
        self.assertEqual(state["params_seen_before_send"], "A painted bird")
        self.assertEqual(load_last_params().extra["request_mode"], "background")
        self.assertNotIn(KEY, json.dumps(job, ensure_ascii=False, default=str))
        self.assertEqual(load_last_params().prompt, "A painted bird")
        self.assertTrue(self.store.path.is_file())
        # Real usage explicitly reports image tokens -> ledger is settled.
        self.assertAlmostEqual(job["actual_usd"], (1120 * 30 + 120 * 1.5) / 1e6)
        self.assertIn("usage", self.runtime.store.list()[0]["cost_basis"])

    def test_openai_background_uses_responses_tool_not_images_background(self):
        created = {"id": "resp_test", "status": "queued", "output": []}
        completed = {"id": "resp_test", "status": "completed", "output": [
            {"type": "image_generation_call", "id": "img_1", "status": "completed", "result": PNG64,
             "output_format": "png"},
        ], "usage": {"output_tokens": 824}}
        def handler(call):
            if call["method"] == "POST":
                body = json.loads(call["body"])
                self.assertIs(body["background"], True)
                self.assertEqual(body["tools"][0]["type"], "image_generation")
                self.assertEqual(body["tools"][0]["model"], "gpt-image-2.6-sunburst")
                self.assertEqual(body["tools"][0]["quality"], "auto")
                self.assertEqual(body["model"], "gpt-6.3-astra")
                self.assertEqual(call["headers"]["authorization"], "Bearer " + KEY)
                return response(200, created, json_body=True)
            self.assertEqual(call["method"], "GET")
            self.assertTrue(call["url"].endswith("/responses/resp_test"))
            return response(200, completed, json_body=True)
        transport = RoutingTransport(handler)
        params = GenerationParams(prompt="A tiny blue bird", model_name="gpt-image-2.6-sunburst", image_size="1K")
        def action():
            self.runtime.submit("background", params, openai_key=KEY)
        self.run_with_transport(transport, action)
        job = self.store.list()[0]
        self.assertEqual(job["status"], "completed", job.get("error"))
        self.assertEqual(len(job["result_json"]), 1)
        with Image.open(job["result_json"][0]) as saved:
            self.assertEqual((saved.size, saved.mode), ((20, 18), "RGB"))
        self.assertTrue(Path(job["result_json"][0]).read_bytes().startswith(b"\x89PNG"))
        # Responses usage aggregates the mainline model and tool; no fabricated
        # "actual" image-only dollar amount is claimed from total output tokens.
        self.assertIsNone(job["actual_usd"])
        self.assertIn("未与主线模型", job["cost_basis"])
        self.assertEqual(len(transport.calls), 2)
        self.assertNotIn("/images/", transport.calls[0]["url"])
        self.assertEqual(load_last_params().prompt, "A tiny blue bird")
        self.assertNotIn(KEY, json.dumps(job, ensure_ascii=False, default=str))

    def test_google_batch_inline_matches_metadata_and_downloads_all(self):
        calls = []
        def handler(call):
            calls.append(call)
            if call["method"] == "POST":
                body = json.loads(call["body"])
                requests = body["batch"]["input_config"]["requests"]["requests"]
                self.assertEqual(len(requests), 2)
                self.assertEqual(requests[0]["metadata"]["key"], "0")
                req = requests[0]["request"]
                self.assertEqual(req["generationConfig"]["imageConfig"]["imageSize"], "2K")
                self.assertEqual(req["generationConfig"]["responseFormat"]["image"]["mimeType"], "IMAGE_PNG")
                self.assertEqual(req["contents"][0]["parts"][0]["text"], "First")
                return response(200, {"name": "batches/abc", "state": "JOB_STATE_PENDING"}, json_body=True)
            self.assertTrue(call["url"].endswith("/batches/abc"))
            return response(200, {"name": "batches/abc", "state": "JOB_STATE_SUCCEEDED",
                                  "dest": {"inlinedResponses": [
                                      {"metadata": {"key": "0"}, "response": {"candidates": [{"content": {"parts": [
                                          {"inlineData": {"mimeType": "image/png", "data": PNG64}}]}}]}},
                                      {"metadata": {"key": "1"}, "response": {"candidates": [{"content": {"parts": [
                                          {"inlineData": {"mimeType": "image/png", "data": PNG64}}]}}]}},
                                  ]}}, json_body=True)
        transport = RoutingTransport(handler)
        params = GenerationParams(prompt="placeholder", model_name="gemini-nano-banana-3", image_size="2K")
        def action():
            self.runtime.submit("batch", params, prompts=["First", "Second"], google_key=KEY)
        self.run_with_transport(transport, action)
        job = self.store.list()[0]
        self.assertEqual(job["status"], "completed", job.get("error"))
        self.assertEqual(job["remote_id"], "batches/abc")
        self.assertEqual(len(job["result_json"]), 2)
        self.assertAlmostEqual(job["estimate_usd"], .0252 * 2)  # Batch image output is half price.
        self.assertEqual(job["request_json"]["items"][1]["params"]["prompt"], "Second")
        self.assertEqual(load_last_params().extra["batch_prompts"], ["First", "Second"])
        # No body secret leakage in the persisted request.
        self.assertNotIn(KEY, json.dumps(job, ensure_ascii=False, default=str))

    def test_google_batch_in_progress_updates_remote_status_before_completion(self):
        gets = {"count": 0}
        def handler(call):
            if call["method"] == "POST":
                return response(200, {"name": "batches/abc", "state": "JOB_STATE_PENDING"}, json_body=True)
            gets["count"] += 1
            if gets["count"] == 1:
                return response(200, {"name": "batches/abc", "state": "in_progress"}, json_body=True)
            return response(200, {"name": "batches/abc", "state": "JOB_STATE_SUCCEEDED",
                                  "dest": {"inlinedResponses": [
                                      {"metadata": {"key": "0"}, "response": {"candidates": [{"content": {"parts": [
                                          {"inlineData": {"mimeType": "image/png", "data": PNG64}}]}}]}},
                                  ]}}, json_body=True)
        transport = RoutingTransport(handler)
        params = GenerationParams(prompt="placeholder", model_name="gemini-nano-banana-3", image_size="2K")
        original = httpx.AsyncClient
        def client(*args, **kwargs):
            kwargs["transport"] = transport
            return original(*args, **kwargs)
        observed = None
        with patch("nbp.task_runtime.httpx.AsyncClient", side_effect=client), \
                patch("nbp.task_runtime.poll_delay", return_value=0.35):
            self.runtime.submit("batch", params, prompts=["First"], google_key=KEY)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                job = self.store.list()[0]
                if job["status"] == "completed":
                    break
                if job["remote_status"].lower() == "in_progress":
                    observed = job["remote_status"]
                time.sleep(0.02)
            self.runtime.wait_for_idle(3)
        self.assertEqual(observed, "in_progress", "the poll must expose Google's running state, not keep the create-time queued value")
        self.assertIn(self.store.list()[0]["remote_status"], {"completed", "succeeded"})

    def test_openai_batch_custom_id_match_and_usage_cost(self):
        def handler(call):
            if call["url"].endswith("/files"):
                self.assertEqual(call["method"], "POST")
                self.assertIn(b'purpose', call["body"])
                return response(200, {"id": "file-in"}, json_body=True)
            if call["url"].endswith("/batches"):
                self.assertEqual(call["method"], "POST")
                return response(200, {"id": "batch_1", "status": "validating"}, json_body=True)
            if "/batches/batch_1" in call["url"]:
                return response(200, {"id": "batch_1", "status": "completed", "output_file_id": "file-out"}, json_body=True)
            if call["url"].endswith("/files/file-out/content"):
                self.assertEqual(call["method"], "GET")
                lines = []
                # Deliberately reverse order to prove mapping via custom_id.
                for cid in ("studio-1", "studio-0"):
                    lines.append(json.dumps({"custom_id": cid, "response": {
                        "status_code": 200, "body": {"data": [{"b64_json": PNG64}], "usage": {"output_tokens": 824}},
                    }}))
                return response(200, content=("\n".join(lines) + "\n").encode())
            self.fail(f"unexpected call {call['method']} {call['url']}")
        transport = RoutingTransport(handler)
        params = GenerationParams(prompt="placeholder", model_name="gpt-image-2.6-flare", image_size="1K")
        def action():
            self.runtime.submit("batch", params, prompts=["First", "Second"], openai_key=KEY)
        self.run_with_transport(transport, action)
        job = self.store.list()[0]
        self.assertEqual(job["status"], "completed", job.get("error"))
        self.assertEqual(len(job["result_json"]), 2)
        self.assertEqual(job["remote_id"], "batch_1")
        self.assertEqual(job["estimate_usd"], None)
        self.assertAlmostEqual(job["actual_usd"], 824 * 15 / 1e6 * 2)
        upload = next(call for call in transport.calls if call["url"].endswith("/files"))
        self.assertIn(b"First", upload["body"])
        self.assertIn(b"Second", upload["body"])
        self.assertIn(b"/v1/images/generations", upload["body"])
        self.assertNotIn(KEY, json.dumps(job, ensure_ascii=False, default=str))

    def test_ambiguous_submit_is_never_reposted(self):
        def handler(call):
            return response(503, {"error": {"message": "temporary"}}, json_body=True)
        transport = RoutingTransport(handler)
        params = GenerationParams(prompt="Ambiguous", model_name="gemini-nano-banana-3")
        self.run_with_transport(transport, lambda: self.runtime.submit("background", params, google_key=KEY))
        job = self.store.list()[0]
        self.assertEqual(job["status"], "unknown", job)
        self.assertIsNone(job["remote_id"])
        self.assertIn("未自动重发", job["error"])
        self.assertEqual(len(transport.calls), 1)
        self.assertIn("提交返回", job["error"])
        self.assertNotIn(KEY, json.dumps(job, ensure_ascii=False, default=str))

    def test_restart_notice_confirm_polls_known_but_quarantines_unknown(self):
        known = self.store.create("Google", "background", "gemini-nano-banana-3", {"items": [], "references": []},
                                  remote_id="interactions/known", status="submitted")
        unknown = self.store.create("Google", "background", "gemini-nano-banana-3", {"items": [], "references": []},
                                    status="creating")
        # Fresh runtime and store emulate an application restart.
        runtime2 = TaskRuntime(TaskStore(self.store.path))
        self.addCleanup(runtime2.close)
        self.assertIn("2 个未完成", runtime2.startup_text())
        transport = RoutingTransport(lambda call: response(200, {"id": "interactions/known", "status": "completed",
                                                                  "steps": []}) if call["method"] == "GET"
                                     else response(500, {"error": "should not resubmit"}))
        def action():
            message = runtime2.resume_pending(google_key=KEY)
            self.assertIn("恢复 1 个", message)
        original = httpx.AsyncClient
        with patch("nbp.task_runtime.httpx.AsyncClient",
                   side_effect=lambda *a, **k: original(*a, transport=transport, **k)):
            action()
            runtime2.wait_for_idle(4)
        self.assertTrue(all(call["method"] == "GET" for call in transport.calls))
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(self.store.get(unknown["id"])["status"], "unknown")
        self.assertIn("未自动重发", self.store.get(unknown["id"])["error"])
        self.assertEqual(self.store.get(known["id"])["status"], "incomplete")
        self.assertFalse(self.store.get(known["id"])["remote_id"] is None)

    def test_host_model_environment_and_blank_upscale_prompt(self):
        params = GenerationParams(prompt="x", model_name="gpt-image-2", image_size="1K")
        with patch.object(self.runtime, "_thread_main"), \
                patch.dict(os.environ, {"BANANA_OPENAI_HOST_MODEL": "gpt-test-host"}):
            job = self.runtime.submit("background", params, openai_key=KEY)
        self.assertEqual(self.store.get(job["id"])["request_json"]["host_model"], "gpt-test-host")
        ref = Path("ref.png"); ref.write_bytes(PNG)
        upscale = GenerationParams(prompt="", model_name="gemini-nano-banana-3", image_size="2K",
                                   nano_banana_task="UPSCALE")
        # Blank prompts are valid for immediate UPSCALE, but the background
        # adapter cannot represent this operation and must never dispatch it.
        with patch.object(self.runtime, "_start") as start:
            with self.assertRaisesRegex(TaskInputError, 'UPSCALE'):
                self.runtime.submit("background", upscale, references=[str(ref)], google_key=KEY)
            start.assert_not_called()
        self.assertEqual(len(self.store.list()), 1)
        with self.assertRaisesRegex(Exception, "Prompt"):
            self.runtime.submit("background", GenerationParams(prompt="", model_name="gemini-nano-banana-3",
                                                               nano_banana_task="UPSCALE"), google_key=KEY)

    def test_openai_background_and_batch_use_quality_and_reject_untlsupported_options(self):
        params = GenerationParams(prompt="Bird", model_name="gpt-image-2.6-flare", image_size="2K",
                                  aspect_ratio="16:9")
        params.extra.update(openai_quality="high", openai_format="png", openai_background="auto",
                            openai_n=1, openai_compression="")
        with patch.object(self.runtime, "_thread_main"):
            background = self.runtime.submit("background", params, openai_key=KEY)
            batch = self.runtime.submit("batch", params, prompts=["First", "Second"], openai_key=KEY)
        tool = self.store.get(background["id"])["request_json"]["openai_body"]["tools"][0]
        self.assertEqual(tool["quality"], "high")
        self.assertEqual(tool["output_format"], "png")
        self.assertNotIn("openai_format", json.dumps(tool))
        lines = [json.loads(line) for line in self.store.get(batch["id"])["request_json"]["jsonl"].splitlines()]
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertEqual(line["url"], "/v1/images/generations")
            self.assertEqual(line["body"]["quality"], "high")
            self.assertEqual(line["body"]["output_format"], "png")
            self.assertEqual(line["body"]["n"], 1)
        bad = GenerationParams.from_dict(params.public_dict())
        bad.extra.update(openai_format="webp", openai_compression=80, openai_background="transparent", openai_n=3)
        before = len(self.store.list())
        with self.assertRaisesRegex(Exception, "仅支持 PNG"):
            self.runtime.submit("background", bad, openai_key=KEY)
        with self.assertRaisesRegex(Exception, "仅支持 PNG"):
            self.runtime.submit("batch", bad, prompts=["First"], openai_key=KEY)
        self.assertEqual(len(self.store.list()), before)

    def test_stop_intent_survives_late_attach_and_late_completion(self):
        request = {"items": [], "references": [], "mode": "background", "provider": "Google"}
        job = self.store.create("Google", "background", "gemini-nano-banana-3", request)
        stopped, _ = self.runtime.stop_local(job["id"])
        self.assertEqual(stopped["status"], "cancelled")
        self.assertEqual(stopped["stop_requested"], 1)
        self.runtime._attach(job["id"], "batches/late-id", {"status": "in_progress"})
        late = self.store.get(job["id"])
        self.assertEqual(late["status"], "cancelled")
        self.assertEqual(late["stop_requested"], 1)
        self.assertEqual(late["remote_id"], "batches/late-id")
        self.store.finish(job["id"], "completed", result=[])
        self.assertEqual(self.store.get(job["id"])["status"], "cancelled")
        # Explicit resume polls the known ID only; no new create is issued.
        with patch.object(self.runtime, "_thread_main"):
            self.runtime.resume_stopped(job["id"], google_key=KEY)
        resumed = self.store.get(job["id"])
        self.assertEqual((resumed["status"], resumed["stop_requested"]), ("submitted", 0))
        running = self.store.create("Google", "background", "gemini-nano-banana-3", request,
                                    status="running", remote_id="interactions/running")
        self.runtime.stop_local(running["id"])
        self.store.finish(running["id"], "completed", result=[])
        self.assertEqual(self.store.get(running["id"])["status"], "cancelled")

    def test_manual_query_import_only_gets_remote_id(self):
        transport = RoutingTransport(lambda call: response(200, {
            "id": "resp_manual", "status": "completed",
            "output": [{"type": "image_generation_call", "result": PNG64, "output_format": "png"}],
        }))
        def action():
            job = self.runtime.query("OpenAI", "background", "resp_manual", openai_key=KEY)
            self.assertEqual(job["source"], "manual")
            self.assertEqual(job["remote_id"], "resp_manual")
        self.run_with_transport(transport, action)
        job = self.store.list()[0]
        self.assertEqual(job["status"], "completed", job.get("error"))
        self.assertEqual(transport.calls[0]["method"], "GET")
        self.assertTrue(transport.calls[0]["url"].endswith("/responses/resp_manual"))
        self.assertEqual(len(job["result_json"]), 1)
        self.assertEqual(job["model"], "gpt-image-2.6-sunburst")
        self.assertNotIn(KEY, json.dumps(job, ensure_ascii=False, default=str))

    def test_local_validation_happens_before_job_or_charge(self):
        before = len(self.store.list())
        count = len(reset_ledger().snapshot())
        with self.assertRaises(ValueError):
            self.runtime.submit("background", GenerationParams(prompt="x", model_name="gemini-3.1-flash-image"),
                                google_key=KEY)
        self.assertEqual(len(self.store.list()), before)
        self.assertEqual(len(reset_ledger().snapshot()), count)
        with self.assertRaises(ValueError):
            self.runtime.submit("batch", GenerationParams(prompt="x", model_name="gpt-image-2.6-flare"),
                                references=["present.png"], openai_key=KEY)
        self.assertFalse(Path("present.png").exists())


class CostingTests(unittest.TestCase):
    def test_documented_google_standard_batch_and_defaults(self):
        for mode, price in [("standard", .0336), ("batch", .0168), ("background", .0336)]:
            e = estimate_cost("Google", "gemini-nano-banana-3", mode, "1K")
            self.assertAlmostEqual(e.amount_usd, price)
            self.assertIn("USD", e.display)
        self.assertAlmostEqual(estimate_cost("Google", "gemini-nano-banana-3", "standard", "8K").amount_usd, .3402)
        self.assertAlmostEqual(estimate_cost("Google", "gemini-3.1-flash-image", "standard", "1K").amount_usd, .067)
        self.assertAlmostEqual(estimate_cost("Google", "gemini-3-pro-image", "standard", "4K").amount_usd, .24)
        self.assertIsNone(estimate_cost("Google", "gemini-3-pro-image-preview", "standard", "1K").amount_usd)
        self.assertEqual(estimate_cost("Google", "gemini-nano-banana-3", "standard", "1K").amount_usd, estimate_cost("Google", "gemini-nano-banana-3", "background", "1K").amount_usd)
        e = estimate_cost("OpenAI", "gpt-image-2.6-sunburst", "batch", "1K")
        self.assertIsNone(e.amount_usd)
        self.assertIn("$15/M", e.display)  # image output, not the 30% background discount
        e = estimate_cost("OpenAI", "gpt-image-2.6-sunburst", "background", "1K")
        self.assertIn("$30/M", e.display)
        self.assertNotIn("$21", e.display)

    def test_usage_formula_and_process_scoped_ledger(self):
        cost, basis = cost_from_usage("Google", "gemini-nano-banana-3", "standard",
                                       {"total_input_tokens": 120, "output_tokens_details": {"image_tokens": 1120}})
        self.assertAlmostEqual(cost, (1120 * 30 + 120 * 1.5) / 1e6)
        self.assertIn("1120", basis)
        self.assertIsNone(cost_from_usage("Google", "gemini-nano-banana-3", "standard", {"total_tokens": 999}))
        self.assertAlmostEqual(cost_from_usage("OpenAI", "gpt-image-2.6-flare", "batch",
                                                {"output_tokens": 824})[0], 824 * 15 / 1e6)
        ledger = CostLedger()
        a = ledger.charge(provider="Google", model="gemini-nano-banana-3", mode="standard", amount=.0336)
        b = ledger.charge(provider="Google", model="gemini-nano-banana-3", mode="standard", amount=.0336)
        self.assertAlmostEqual(ledger.total_usd(), .0672)
        ledger.settle(a, .0357, "usage estimate")
        self.assertAlmostEqual(ledger.total_usd(), .0357 + .0336)
        self.assertIn("2 次", ledger.summary())
        self.assertIn("余额不可查询", ledger.summary())
        self.assertIn("非云端账单", ledger.summary())


class SaveBeforeDispatchTests(unittest.TestCase):
    def test_gemini_save_is_visible_inside_network_call_and_after_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            old = Path.cwd()
            os.chdir(temp)
            try:
                seen = {}
                client = MagicMock()
                client.vertexai = False
                def fail(**kwargs):
                    path = Path("last_params.json")
                    seen["exists_in_network"] = path.exists()
                    seen["prompt"] = json.loads(path.read_text(encoding="utf-8"))["prompt"]
                    raise RuntimeError("simulated failed generation")
                client.models.generate_content.side_effect = fail
                params = GenerationParams(prompt="must survive failure", model_name="gemini-3.1-flash-image")
                with patch("nbp.generation.create_client", return_value=client):
                    with self.assertRaises(RuntimeError):
                        call_gemini_vertex("not-persisted", params, [], [])
                self.assertEqual(seen, {"exists_in_network": True, "prompt": "must survive failure"})
                self.assertEqual(load_last_params().prompt, "must survive failure")
                self.assertEqual(json.loads(Path("last_params.json").read_text(encoding="utf-8"))["saving_phase"],
                                 "dispatching")
                self.assertNotIn("not-persisted", Path("last_params.json").read_text(encoding="utf-8"))
                self.assertEqual(list(Path(".").glob("last_params.json.*")), [])
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
