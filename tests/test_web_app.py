from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import httpx
from PIL import Image

from nbp.params import GenerationParams
from nbp.web_app import WebStudio, create_web_app


def png_file(path: Path) -> None:
    Image.new("RGB", (16, 12), (23, 77, 100)).save(path, "PNG")


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old = Path.cwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, self.old)
        self.env = patch.dict(os.environ, {"BANANA_STUDIO_STATE_DIR": str(Path(self.temp.name) / "state"),
                                           "OPENAI_API_KEY": "", "GOOGLE_CLOUD_API_KEY": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.studio = WebStudio()
        self.addCleanup(self.studio.close)
        self.addCleanup(self.studio.queue.wait_for_idle, 5)
        self.app = create_web_app(self.studio)
        self.client = TestClient(self.app)

    def test_no_build_assets_and_confirmed_defaults(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        for path in ("/assets/js/app.js", "/assets/js/useStudio.js", "/assets/js/api.js",
                     "/assets/css/app.css", "/assets/vendor/vue.esm-browser.prod.js"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
            self.assertGreater(len(response.content), 100, path)
        boot = self.client.get("/api/bootstrap").json()
        d = boot["defaults"]
        self.assertEqual((d["model_name"], d["image_size"], d["nano_banana_task"],
                          d["nano_banana_background"], d["nano_banana_thinking"]),
                         ("gemini-nano-banana-3", "8K", "GENERATE", "AUTO", "MINIMAL"))
        self.assertTrue(d["aspect_ratio"].startswith("16:9"))
        self.assertTrue(all("gpt-image-2.6" in item["value"] for item in boot["models"] if "2.6" in item["value"]))
        self.assertEqual(self.client.get("/api/health").json()["build_step"], False)
        html = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn("FastAPI", html)
        self.assertNotIn("task_host_model", html)
        self.assertNotIn("OpenAI 主线模型（仅 Background）", html)
        self.assertIn("本次预期计价", html)
        self.assertNotIn("global_cost_display", html)
        self.assertIn("携带历史消息（默认关闭）", html)
        self.assertIn('v-model="state.includeHistory"', html)
        self.assertIn("单提示词 · 多次重复抽卡", html)
        self.assertIn("多提示词任务包（每行一条，各一次）", html)
        # Vertical navigation is before the main workspace, and parameters are
        # inside the composer immediately above its prompt.
        self.assertLess(html.index('class="sidebar"'), html.index('class="composer"'))
        self.assertLess(html.index('class="composer-title'), html.index('prompt-input autogrow'))
        self.assertEqual(html.count("提交所选任务组为 Batch"), 1)
        self.assertNotIn("Prompt（Batch：每行一份独立请求）", html)
        js = (Path(__file__).resolve().parents[1] / "web" / "js" / "useStudio.js").read_text(encoding="utf-8")
        self.assertIn("include_history: state.includeHistory", js)
        self.assertIn("queue_mode: \"repeat\", count: 1", js)
        self.assertIn('自动（根据参考图）', js)
        self.assertIn('aspectLabel(state.params, a)', html)

    def test_upload_png_read_and_sessions(self):
        path = Path(self.temp.name) / "in.png"
        png_file(path)
        with path.open("rb") as handle:
            uploaded = self.client.post("/api/uploads", files={"files": ("in.png", handle, "image/png")}).json()
        ref = uploaded["files"][0]
        self.assertTrue((Path(self.temp.name) / ref["path"]).is_file())
        self.assertEqual(self.client.get(ref["url"]).status_code, 200)
        self.assertEqual(self.client.post("/api/png/read", json={"path": ref["path"]}).status_code, 400)
        junk = Path(self.temp.name) / "uploads" / "not.png"
        junk.write_text("not png", encoding="utf-8")
        self.assertEqual(self.client.post("/api/png/read", json={"path": "uploads/not.png"}).status_code, 400)
        self.assertEqual(self.client.get("/api/asset?path=../secret").status_code, 400)
        session = self.client.post("/api/sessions").json()
        self.assertIn("# Chat Log", session["markdown"])
        self.assertEqual(self.client.get(session["download"]).text, session["markdown"])
        self.assertEqual(self.client.get("/api/sessions/bad..id").status_code, 400)

    def test_direct_generation_is_history_off_by_default_and_logs_md(self):
        session = self.client.post("/api/sessions").json()
        output = Path(self.temp.name) / "outputs" / "reply.png"
        png_file(output)
        calls: list[dict] = []

        def fake_generate(api_key, params, history_messages, user_images, openai_api_key="", **kwargs):
            calls.append({"history": list(history_messages), "params": params})
            return "A response", ["outputs/reply.png"]

        with patch.object(self.studio.generation, "generate", side_effect=fake_generate):
            body = {"session_id": session["id"], "prompt": "one", "images": [],
                    "params": {"model_name": "gemini-3.1-flash-image", "image_size": "1K"}}
            first = self.client.post("/api/generate", json=body)
            second = self.client.post("/api/generate", json={**body, "prompt": "two"})
            third = self.client.post("/api/generate", json={**body, "prompt": "three", "include_history": True})
            self.assertEqual((first.status_code, second.status_code, third.status_code), (200, 200, 200))
        self.assertEqual(calls[0]["history"], [])
        self.assertEqual(calls[1]["history"], [], "UI default must not send prior turns")
        self.assertTrue(calls[2]["history"], "explicit checkbox must opt in to history")
        saved = self.client.get(f"/api/sessions/{session['id']}").json()
        self.assertEqual([m["text"] for m in saved["messages"] if m["role"] == "assistant"], ["A response"] * 3)
        self.assertIn("one", saved["markdown"])
        self.assertIn("three", saved["markdown"])
        self.assertEqual(saved["messages"][-1]["images"], ["outputs/reply.png"])
        self.assertEqual(self.client.get("/api/asset?path=outputs/reply.png").status_code, 200)

    def test_nb3_immediate_is_submitted_as_same_price_background_only_without_history(self):
        session = self.client.post("/api/sessions").json()
        job = {"id": "job00001", "status": "creating", "mode": "background"}
        with patch.object(self.studio.runtime, "submit", return_value=job) as submit:
            response = self.client.post("/api/generate", json={
                "session_id": session["id"], "prompt": "instant", "images": [],
                "params": {"model_name": "gemini-nano-banana-3", "image_size": "8K"},
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["kind"], "job")
        self.assertEqual(submit.call_args.args[0], "background")
        self.assertEqual(self.client.post("/api/estimate", json={"model": "gemini-nano-banana-3", "mode": "background", "size": "8K"}).json()["amount_usd"],
                         self.client.post("/api/estimate", json={"model": "gemini-nano-banana-3", "mode": "standard", "size": "8K"}).json()["amount_usd"])
        pending = response.json()["session"]["messages"][-1]
        self.assertTrue(pending["pending"])
        # With history opt-in it is not sent through the losing-history background adapter.
        with patch.object(self.studio.runtime, "submit") as submit, patch.object(
                self.studio.generation, "generate", return_value=("direct", [])):
            response = self.client.post("/api/generate", json={
                "session_id": session["id"], "prompt": "with history", "images": [], "include_history": True,
                "params": {"model_name": "gemini-nano-banana-3", "image_size": "8K"},
            })
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["kind"], "reply")
            submit.assert_not_called()

    def test_saved_queue_group_is_only_batch_source_and_locks_for_single_run(self):
        payload = {"prompt": "A white whale", "count": 2, "strategy": "仅参数变化",
                   "model": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K",
                   "nano_banana_task": "GENERATE", "nano_banana_background": "AUTO", "nano_banana_thinking": "MINIMAL",
                   "params": {"model_name": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K",
                              "nano_banana_thinking": "MINIMAL"}}
        saved = self.client.post("/api/queue/groups", json=payload)
        self.assertEqual(saved.status_code, 200, saved.text)
        data = saved.json()
        self.assertEqual(len(data["groups"]), 1)
        group = data["groups"][0]
        self.assertEqual(group["total"], 2)
        self.assertEqual(group["status"], "pending")
        # saving a group does not create a remote task or start execution
        self.assertEqual(self.studio.runtime.store.list(), [])
        fake = {"id": "jobfakebatch", "status": "creating", "mode": "batch", "remote_id": None}
        with patch.object(self.studio.runtime, "submit", return_value=fake) as submit:
            response = self.client.post(f"/api/queue/{group['id']}/batch", json={})
        self.assertEqual(response.status_code, 200, response.text)
        prepared = submit.call_args.kwargs["prepared_params"]
        self.assertEqual(len(prepared), 2)
        self.assertTrue(all(isinstance(p, GenerationParams) and p.model_name == "gemini-nano-banana-3" for p in prepared))
        self.assertEqual(submit.call_args.args[0], "batch")
        self.assertEqual(self.client.get("/api/queue").json()["groups"][0]["status"], "batch_submitted")
        # Second Batch request and ordinary execution cannot resubmit this group.
        self.assertEqual(self.client.post(f"/api/queue/{group['id']}/batch", json={}).status_code, 409)
        self.assertIsNone(self.studio.queue._next_group())
        # Results are linked back to the same group after terminal status.
        out = Path(self.temp.name) / "outputs" / "batch.png"
        png_file(out)
        job = self.studio.runtime.store.create("Google", "batch", "gemini-nano-banana-3", {"items": []},
                                                job_id="jobfakebatch")
        self.studio.runtime.store.finish(job["id"], "completed", result=["outputs/batch.png"])
        queue = self.client.get("/api/queue").json()
        linked = queue["groups"][0]
        self.assertEqual((linked["status"], linked["result_count"], linked["done"]), ("completed", 1, 2))
        self.assertEqual(linked["images"][0]["path"], "outputs/batch.png")
        self.assertIn("gallery", queue)

    def test_repeat_draw_default_one_keeps_multiline_as_one_prompt_and_explicit_prompt_pack_is_distinct(self):
        base = {"model": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K",
                "params": {"model_name": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K"}}
        multiline = "第一行角色的尾巴\n第二行角色左袖的红圈\n第三行最终排版"
        saved = self.client.post("/api/queue/groups", json={
            **base, "queue_mode": "repeat", "prompt": multiline, "strategy": "仅参数变化",
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        group = saved.json()["groups"][0]
        self.assertEqual(group["total"], 1)  # omitted count -> default 1, never number of lines
        service_group = self.studio.queue.get_group(group["id"])
        self.assertEqual(len(service_group["items"]), 1)
        self.assertEqual(service_group["items"][0]["params"].prompt, multiline)
        # Explicit multi-prompt package: one line each, exactly once, no suffix.
        saved = self.client.post("/api/queue/groups", json={
            **base, "queue_mode": "prompts", "prompts": "Prompt A\nPrompt B\nPrompt C", "count": 7,
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        group = saved.json()["groups"][1]
        self.assertEqual(group["total"], 3)
        self.assertEqual(group["queue_mode"], "prompts")
        service_group = self.studio.queue.get_group(group["id"])
        self.assertEqual([item["params"].prompt for item in service_group["items"]], ["Prompt A", "Prompt B", "Prompt C"])

    def test_non_additive_batch_endpoint_removed_and_async_errors_are_not_blank(self):
        self.assertIn(self.client.post("/api/tasks/batch", json={}).status_code, (404, 405))
        from nbp.task_runtime import exception_detail, poll_delay
        self.assertEqual(poll_delay("background"), 15.0)
        self.assertEqual(poll_delay("batch"), 60.0)
        import httpx
        self.assertIn("ReadTimeout", exception_detail(httpx.ReadTimeout("")))
        self.assertIn("超时", exception_detail(httpx.ReadTimeout("")))

    def test_background_uses_selected_model_and_rejects_conflict_or_missing_model(self):
        fake = {"id": "jobmodel", "status": "creating", "mode": "background",
                "provider": "OpenAI", "model": "gpt-image-2.6-flare"}
        with patch.object(self.studio.runtime, "submit", return_value=fake) as submit:
            response = self.client.post("/api/tasks/background", json={
                "params": {"model": "gpt-image-2.6-flare", "prompt": "Bird", "image_size": "1K",
                           "aspect_ratio": "1:1"},
                "prompt": "Bird",
            })
        self.assertEqual(response.status_code, 200, response.text)
        sent = submit.call_args.args[1]
        self.assertEqual(sent.model_name, "gpt-image-2.6-flare")
        for params in (
            {"model": "gpt-image-2.6-flare", "model_name": "gemini-nano-banana-3", "prompt": "Bird"},
            {"prompt": "Bird"}, {"model": "not-a-real-image-model", "prompt": "Bird"},
        ):
            with self.subTest(params=params):
                bad = self.client.post("/api/tasks/background", json={"params": params, "prompt": "Bird"})
                self.assertEqual(bad.status_code, 422, bad.text)
        self.assertEqual(self.studio.runtime.store.list(), [])

    def test_saving_groups_does_not_choose_and_resume_sends_only_selected_group(self):
        payload = {"model": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K", "strategy": "仅参数变化",
                   "params": {"model_name": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K"}}
        a = self.client.post("/api/queue/groups", json={**payload, "prompt": "Group A prompt"}).json()
        b = self.client.post("/api/queue/groups", json={**payload, "prompt": "Group B prompt"}).json()
        self.assertNotIn("selected", a)
        self.assertNotIn("selected", b)
        group_a = a["groups"][0]["id"]
        group_b = b["groups"][1]["id"]
        prompts_seen = []
        def fake_generate(api_key, params, history, images, **kwargs):
            prompts_seen.append(params.prompt)
            return "done", []
        with patch.object(self.studio.generation, "generate", side_effect=fake_generate):
            response = self.client.post(f"/api/queue/{group_a}/action", json={
                "action": "resume", "concurrency": 1, "google_key": "temporary-google-key"})
            self.assertEqual(response.status_code, 200, response.text)
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                groups = self.client.get("/api/queue").json()["groups"]
                if next(g for g in groups if g["id"] == group_a)["status"] == "completed":
                    break
                time.sleep(0.03)
        groups = self.client.get("/api/queue").json()["groups"]
        self.assertEqual(next(g for g in groups if g["id"] == group_a)["status"], "completed")
        self.assertEqual(next(g for g in groups if g["id"] == group_b)["status"], "pending")
        self.assertEqual(prompts_seen, ["Group A prompt"])
        # Unknown/ordinal selection must never resolve to another group.
        bad = self.client.post("/api/queue/1/action", json={"action": "resume"})
        self.assertEqual(bad.status_code, 409)
        self.assertNotIn("Group B prompt", prompts_seen)

    def test_prompt_pack_has_per_item_arrays_and_line_numbered_validation(self):
        base = {"model": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K",
                "params": {"model_name": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K"}}
        saved = self.client.post("/api/queue/groups", json={
            **base, "queue_mode": "prompts", "prompts": "First prompt\nSecond prompt",
            "param_arrays": {"image_size": "2K,4K", "aspect_ratio": "16:9,1:1",
                             "nano_banana_thinking": "MINIMAL,HIGH"},
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        group = saved.json()["groups"][0]
        self.assertEqual([(x["image_size"], x["thinking"]) for x in group["item_details"]],
                         [("2K", "MINIMAL"), ("4K", "HIGH")])
        stored = self.studio.queue.get_group(group["id"])
        self.assertEqual([x["params"].prompt for x in stored["items"]], ["First prompt", "Second prompt"])
        self.assertEqual([x["params"].aspect_ratio.split()[0] for x in stored["items"]], ["16:9", "1:1"])
        mismatch = self.client.post("/api/queue/groups", json={
            **base, "queue_mode": "prompts", "prompts": "One\nTwo\nThree",
            "param_arrays": {"image_size": "2K,4K"},
        })
        self.assertEqual(mismatch.status_code, 400)
        self.assertIn("不一致", mismatch.json()["detail"])
        bad_row = self.client.post("/api/queue/groups", json={
            **base, "queue_mode": "prompts", "prompts": "One\nTwo",
            "param_arrays": {"image_size": "2K,99K"},
        })
        self.assertEqual(bad_row.status_code, 400)
        self.assertIn("第 2 项", bad_row.json()["detail"])

    def test_queue_persistence_restores_groups_without_keys(self):
        payload = {"model": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K", "strategy": "仅参数变化",
                   "prompt": "Persist me",
                   "params": {"model_name": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K"}}
        saved = self.client.post("/api/queue/groups", json={**payload, "google_key": "temporary-secret-key"})
        gid = saved.json()["groups"][0]["id"]
        stringified = json.dumps(self.studio.runtime.store.get_workspace_value("queue_groups"), ensure_ascii=False)
        self.assertNotIn("temporary-secret-key", stringified)
        self.studio.close()
        restored = WebStudio()
        self.addCleanup(restored.close)
        self.addCleanup(restored.queue.wait_for_idle, 5)
        group = restored.queue.get_group(gid)
        self.assertIsNotNone(group)
        self.assertEqual(group["items"][0]["params"].prompt, "Persist me")
        self.assertEqual((group["api_key"], group["openai_api_key"]), ("", ""))

    def test_sse_snapshot_contains_state_and_no_secrets(self):
        route = next(route for route in self.app.routes if getattr(route, "path", "") == "/api/events")
        class Req:
            async def is_disconnected(self):
                return False
        async def first_chunk():
            response = await route.endpoint(Req())
            iterator = response.body_iterator
            chunk = await anext(iterator)
            await iterator.aclose()
            return chunk
        chunk = asyncio.run(first_chunk())
        self.assertIn("event: snapshot", chunk)
        data = json.loads(chunk.split("data: ", 1)[1].strip())
        self.assertIn("tasks", data)
        self.assertIn("queue", data)
        self.assertNotIn("sk-live-secret", chunk)

    def test_web_direct_timeout_has_actionable_error_and_is_not_resent(self):
        with patch("nbp.web_app.call_openai_direct_async", side_effect=httpx.ReadTimeout("")) as call:
            response = self.client.post("/api/generate", json={
                "prompt": "A timed request", "images": [], "request_mode": "auto",
                "params": {"model_name": "gpt-image-2.6-flare", "image_size": "1K", "aspect_ratio": "16:9"},
            })
        self.assertEqual(response.status_code, 500)
        detail = response.json()["detail"]
        self.assertIn("ReadTimeout", detail)
        self.assertIn("可能已计费", detail)
        self.assertIn("未自动重试", detail)
        self.assertEqual(call.call_count, 1)
        with patch("nbp.web_app.call_openai_direct_async", side_effect=httpx.ReadError("eof")) as call2:
            response2 = self.client.post("/api/generate", json={
                "prompt": "An interrupted request", "images": [], "request_mode": "auto",
                "params": {"model_name": "gpt-image-2.6-flare", "image_size": "1K", "aspect_ratio": "16:9"},
            })
        self.assertEqual(response2.status_code, 500)
        self.assertIn("ReadError", response2.json()["detail"])
        self.assertIn("可能已计费", response2.json()["detail"])
        self.assertEqual(call2.call_count, 1)

    def test_unknown_openai_price_is_pending_not_zero_and_item_shows_request_pixels(self):
        payload = {"queue_mode": "repeat", "prompt": "A white whale", "count": 1,
                   "strategy": "仅参数变化", "model": "gpt-image-2.6-flare",
                   "params": {"model_name": "gpt-image-2.6-flare", "aspect_ratio": "16:9",
                              "image_size": "4K", "openai_quality": "high", "openai_format": "png",
                              "openai_background": "auto", "openai_n": 1}}
        saved = self.client.post("/api/queue/groups", json=payload)
        self.assertEqual(saved.status_code, 200, saved.text)
        group = saved.json()["groups"][0]
        self.assertIsNone(group["estimate_usd"])
        self.assertIsNone(group["standard_estimate_usd"])
        detail = group["item_details"][0]
        self.assertEqual(detail["model"], "gpt-image-2.6-flare")
        self.assertEqual(detail["pixels"], "3840x2160")
        self.assertEqual((detail["quality"], detail["format"], detail["n"]), ("high", "png", 1))
        self.assertIsNone(detail["estimate_usd"])
        self.assertIsNone(detail["standard_estimate_usd"])
        self.assertNotIn("$0.0000", detail["estimate_display"])
        self.assertEqual(detail["billing_mode"], "Batch")
        self.assertIsNone(detail["thinking"])
        self.assertIsNone(detail["task"])
        # Google priced group distinguishes Standard (ordinary queue) and Batch totals.
        g_saved = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Priced", "count": 2, "strategy": "仅参数变化",
            "model": "gemini-nano-banana-3",
            "params": {"model_name": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "4K"},
        }).json()["groups"][-1]
        self.assertAlmostEqual(g_saved["standard_estimate_usd"], 0.113 * 2)
        self.assertAlmostEqual(g_saved["estimate_usd"], 0.0567 * 2)
        self.assertEqual(g_saved["item_details"][0]["pixels"], "4K (16:9) · 参考 5440x3060")
        est = self.client.post("/api/estimate", json={"model": "gpt-image-2.6-flare", "size": "4K",
                                                       "mode": "batch", "quality": "high"}).json()
        self.assertIsNone(est["amount_usd"])
        self.assertIn("quality=high", est["display"])

    def test_incompatible_openai_options_rejected_before_group_or_task(self):
        params = {"model_name": "gpt-image-2.6-flare", "aspect_ratio": "16:9", "image_size": "4K",
                  "openai_quality": "high", "openai_format": "webp", "openai_compression": 80,
                  "openai_background": "transparent", "openai_n": 3}
        saved = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Bird", "count": 1, "model": "gpt-image-2.6-flare",
            "params": params,
        })
        self.assertEqual(saved.status_code, 400)
        self.assertIn("仅支持 PNG", saved.json()["detail"])
        self.assertEqual(self.client.get("/api/queue").json()["groups"], [])
        # Wrong mode options never create a task or reach a paid endpoint.
        with patch.object(self.studio.runtime, "_thread_main"):
            background = self.client.post("/api/tasks/background", json={
                "prompt": "Bird", "params": params, "images": [], "openai_key": "fake-key",
            })
        self.assertEqual(background.status_code, 400)
        self.assertIn("仅支持 PNG", background.json()["detail"])
        self.assertEqual(self.studio.runtime.store.list(), [])

    def test_queue_writes_terminal_state_without_sse_or_extra_get(self):
        out = Path(self.temp.name) / "outputs" / "queue-finished.png"
        png_file(out)
        saved = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Persist terminal", "count": 1, "strategy": "仅参数变化",
            "model": "gemini-nano-banana-3",
            "params": {"model_name": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K"},
        })
        gid = saved.json()["groups"][0]["id"]
        with patch.object(self.studio.generation, "generate", return_value=("done", [str(out)])):
            start = self.client.post(f"/api/queue/{gid}/action", json={
                "action": "resume", "concurrency": 1, "google_key": "fake-google-key"})
            self.assertEqual(start.status_code, 200, start.text)
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                if self.studio.queue.get_group(gid)["status"] == "completed":
                    break
                time.sleep(0.02)
        finished = self.studio.queue.get_group(gid)
        self.assertEqual(finished["status"], "completed", (finished.get("error_msg"), finished["items"][0].get("error")))
        self.studio.close()
        restored = WebStudio()
        self.addCleanup(restored.close)
        self.addCleanup(restored.queue.wait_for_idle, 5)
        group = restored.queue.get_group(gid)
        self.assertEqual(group["status"], "completed")
        self.assertEqual((group["done_count"], group["result_count"], group["total_count"]), (1, 1, 1))
        self.assertEqual(group["items"][0]["images"], [str(out)])

    def test_concurrency_full_rejects_b_without_stealing_or_executing_c(self):
        payload = {"queue_mode": "repeat", "count": 1, "strategy": "仅参数变化",
                   "model": "gemini-nano-banana-3",
                   "params": {"model_name": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K"}}
        ids = []
        for name in ("A", "B", "C"):
            res = self.client.post("/api/queue/groups", json={**payload, "prompt": f"Queue {name}"}).json()
            ids.append(res["groups"][-1]["id"])
        started, release = threading.Event(), threading.Event()
        seen = []
        def fake_generate(api_key, params, history, images, **kwargs):
            seen.append(params.prompt)
            if "A" in params.prompt:
                started.set(); release.wait(5)
            return "done", []
        self.studio.queue.set_concurrency(1)
        with patch.object(self.studio.generation, "generate", side_effect=fake_generate):
            first = self.client.post(f"/api/queue/{ids[0]}/action", json={
                "action": "resume", "concurrency": 1, "google_key": "fake-key"})
            self.assertEqual(first.status_code, 200, first.text)
            self.assertTrue(started.wait(2))
            busy = self.client.post(f"/api/queue/{ids[1]}/action", json={
                "action": "resume", "concurrency": 1, "google_key": "fake-key"})
            self.assertEqual(busy.status_code, 409)
            self.assertIn("并发已满", busy.json()["detail"])
            self.assertEqual(self.studio.queue.get_group(ids[1])["status"], "pending")
            try:
                release.set()
                deadline = time.monotonic() + 4
                while time.monotonic() < deadline and self.studio.queue.get_group(ids[0])["status"] != "completed":
                    time.sleep(0.02)
            finally:
                release.set()
        self.assertEqual(seen, ["Queue A"])
        # Once A finishes, retrying B runs B once while C still never executes.
        with patch.object(self.studio.generation, "generate", side_effect=fake_generate):
            retry_b = self.client.post(f"/api/queue/{ids[1]}/action", json={
                "action": "resume", "concurrency": 1, "google_key": "fake-key"})
            self.assertEqual(retry_b.status_code, 200, retry_b.text)
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline and self.studio.queue.get_group(ids[1])["status"] != "completed":
                time.sleep(0.02)
        self.assertEqual(seen, ["Queue A", "Queue B"])
        self.assertEqual(self.studio.queue.get_group(ids[2])["status"], "pending")

    def test_restored_group_requires_current_credentials_and_never_stores_them(self):
        payload = {"queue_mode": "repeat", "prompt": "Restored draft", "count": 1, "strategy": "仅参数变化",
                   "model": "gemini-nano-banana-3",
                   "params": {"model_name": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K"}}
        gid = self.client.post("/api/queue/groups", json=payload).json()["groups"][0]["id"]
        self.studio.close()
        restored = WebStudio(); self.addCleanup(restored.close)
        self.addCleanup(restored.queue.wait_for_idle, 5)
        client = TestClient(create_web_app(restored))
        self.assertEqual(restored.queue.get_group(gid)["api_key"], "")
        with patch.object(restored.generation, "generate", return_value=("done", [])) as generate:
            missing = client.post(f"/api/queue/{gid}/action", json={"action": "resume"})
            self.assertEqual(missing.status_code, 409)
            self.assertIn("API Key", missing.json()["detail"])
            generate.assert_not_called()
            self.assertEqual(restored.queue.get_group(gid)["status"], "pending")
            with patch.object(restored.generation, "generate", return_value=("done", [])) as generate:
                started = client.post(f"/api/queue/{gid}/action", json={
                    "action": "resume", "google_key": "fresh-current-key"})
                self.assertEqual(started.status_code, 200, started.text)
                deadline = time.monotonic() + 4
                while time.monotonic() < deadline and restored.queue.get_group(gid)["status"] != "completed":
                    time.sleep(0.02)
                self.assertEqual(generate.call_args.args[0], "fresh-current-key")
        persisted = json.dumps(restored.runtime.store.get_workspace_value("queue_groups"), ensure_ascii=False)
        self.assertNotIn("fresh-current-key", persisted)

    def test_all_models_validate_explicit_arrays_before_normalization(self):
        for model in ("gemini-nano-banana-3", "gemini-3.1-flash-image",
                      "gemini-3.1-flash-lite-image", "gpt-image-2.6-flare"):
            with self.subTest(model=model):
                first_size = "1K" if model == "gemini-3.1-flash-lite-image" else "2K"
                params = {"model_name": model, "aspect_ratio": "16:9", "image_size": first_size}
                if model.startswith("gpt-"):
                    params.update(openai_quality="auto", openai_format="png")
                before = len(self.client.get("/api/queue").json()["groups"])
                bad = self.client.post("/api/queue/groups", json={
                    "queue_mode": "prompts", "prompts": "One\nTwo", "param_arrays": {"image_size": f"{first_size},BAD"},
                    "images": [], "params": params,
                })
                self.assertEqual(bad.status_code, 400, bad.text)
                self.assertIn("第 2 项", bad.json()["detail"])
                self.assertIn("image_size", bad.json()["detail"])
                self.assertEqual(len(self.client.get("/api/queue").json()["groups"]), before)
        empty = self.client.post("/api/queue/groups", json={
            "queue_mode": "prompts", "prompts": "One\nTwo\nThree",
            "param_arrays": {"image_size": "2K,,4K"},
            "params": {"model_name": "gemini-nano-banana-3", "aspect_ratio": "16:9", "image_size": "2K"},
        })
        self.assertEqual(empty.status_code, 400)
        self.assertIn("第 2 项为空", empty.json()["detail"])
        shared = self.client.post("/api/queue/groups", json={
            "queue_mode": "prompts", "prompts": "One\nTwo", "param_arrays": {"image_size": "2K"},
            "params": {"model_name": "gpt-image-2.6-flare", "aspect_ratio": "16:9", "image_size": "2K"},
        })
        self.assertEqual(shared.status_code, 200, shared.text)
        self.assertEqual([x["image_size"] for x in shared.json()["groups"][-1]["item_details"]], ["2K", "2K"])

    def test_mask_target_membership_upload_source_dimensions_and_alpha(self):
        folder = Path(self.temp.name) / "uploads"; folder.mkdir(exist_ok=True)
        target_path = folder / "target.png"
        Image.new("RGB", (64, 48), (20, 40, 60)).save(target_path)
        mask_path = folder / "mask.png"
        Image.new("RGBA", (64, 48), (255, 255, 255, 255)).save(mask_path)
        opaque = self.client.post("/api/generate", json={
            "prompt": "edit", "images": ["uploads/target.png"], "request_mode": "auto",
            "params": {"model_name": "gpt-image-2.6-flare", "aspect_ratio": "16:9", "image_size": "1K",
                       "openai_mask_path": "uploads/mask.png", "openai_mask_target": "uploads/target.png"},
        })
        self.assertEqual(opaque.status_code, 400)
        self.assertIn("透明通道", opaque.json()["detail"])
        Image.new("RGBA", (64, 48), (255, 255, 255, 0)).save(mask_path)
        Image.new("RGBA", (32, 24), (255, 255, 255, 0)).save(folder / "small-mask.png")
        small = self.client.post("/api/generate", json={
            "prompt": "edit", "images": ["uploads/target.png"], "request_mode": "auto",
            "params": {"model_name": "gpt-image-2.6-flare", "aspect_ratio": "16:9", "image_size": "1K",
                       "openai_mask_path": "uploads/small-mask.png", "openai_mask_target": "uploads/target.png"},
        })
        self.assertEqual(small.status_code, 400)
        self.assertIn("尺寸", small.json()["detail"])
        no_target = self.client.post("/api/generate", json={
            "prompt": "edit", "images": ["uploads/target.png"], "request_mode": "auto",
            "params": {"model_name": "gpt-image-2.6-flare", "aspect_ratio": "16:9", "image_size": "1K",
                       "openai_mask_path": "uploads/mask.png"},
        })
        self.assertEqual(no_target.status_code, 400)
        self.assertIn("作用对象", no_target.json()["detail"])
        self.assertEqual(self.client.post("/api/generate", json={
            "prompt": "edit", "images": ["uploads/target.png"], "request_mode": "auto",
            "params": {"model_name": "gpt-image-2.6-flare", "aspect_ratio": "16:9", "image_size": "1K",
                       "openai_mask_path": "uploads/mask.png", "openai_mask_target": "uploads/small-mask.png"},
        }).status_code, 400)
        with patch("nbp.web_app.call_openai_direct_async", return_value=("edited", [])) as send:
            ok = self.client.post("/api/generate", json={
                "prompt": "edit", "images": ["uploads/target.png"], "request_mode": "auto",
                "session_id": self.client.post("/api/sessions").json()["id"],
                "params": {"model_name": "gpt-image-2.6-flare", "aspect_ratio": "16:9", "image_size": "1K",
                           "openai_mask_path": "uploads/mask.png", "openai_mask_target": "uploads/target.png"},
            })
        self.assertEqual(ok.status_code, 200, ok.text)
        sent_params = send.call_args.args[1]
        self.assertTrue(sent_params.extra["openai_mask_target"].endswith("uploads\\target.png") or
                        sent_params.extra["openai_mask_target"].endswith("uploads/target.png"))
        self.assertEqual(send.call_args.args[3], [str(target_path)])


if __name__ == "__main__":
    unittest.main()
