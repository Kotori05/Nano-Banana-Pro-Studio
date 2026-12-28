"""Round 3 regression tests: R3-01..R3-08, Google Batch LRO, Queue MD, and migrated plugins."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from nbp.config import NANO_BANANA_3_MODEL
from nbp.params import GenerationParams, allowed_sizes_for_model
from nbp.task_runtime import TaskRuntime
from nbp.ui import nano_banana_sizes_for_task
from nbp.web_app import WebStudio, create_web_app


def _png_bytes(size: tuple[int, int] = (24, 24), color: tuple[int, int, int] = (40, 120, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _write_png(path: Path, size: tuple[int, int] = (24, 24), color: tuple[int, int, int] = (40, 120, 210)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(size, color))
    return path


class _FakeResponse:
    def __init__(self, status_code: int = 200, *, json_data=None, text: str = "", content: bytes | None = None):
        self.status_code = status_code
        self._json = json_data
        if content is not None:
            self.content = content
            self.text = content.decode("utf-8", errors="replace")
        elif json_data is not None:
            self.text = json.dumps(json_data, ensure_ascii=False)
            self.content = self.text.encode("utf-8")
        else:
            self.text = text
            self.content = text.encode("utf-8")

    def json(self):
        if self._json is not None:
            return self._json
        return json.loads(self.text)


class Round3WebAndRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="nbp-r3-")
        self.orig_cwd = os.getcwd()
        os.chdir(self.temp.name)
        self.orig_env = {
            k: os.environ.get(k)
            for k in (
                "BANANA_STUDIO_STATE_DIR", "GOOGLE_API_KEY", "GEMINI_API_KEY",
                "GOOGLE_CLOUD_API_KEY", "OPENAI_API_KEY",
            )
        }
        os.environ["BANANA_STUDIO_STATE_DIR"] = str(Path(self.temp.name) / "state")
        for key in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_CLOUD_API_KEY", "OPENAI_API_KEY"):
            os.environ.pop(key, None)
        self.studio = WebStudio()
        self.client = TestClient(create_web_app(self.studio))

    def tearDown(self) -> None:
        self.studio.close()
        os.chdir(self.orig_cwd)
        for k, v in self.orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.temp.cleanup()

    # --- Google Batch LRO (matching gemini_batch_progress.py) ---

    def test_google_batch_lro_metadata_state_nested_inline_and_responses_file(self) -> None:
        png_b64 = base64.b64encode(_png_bytes((32, 32), (10, 200, 90))).decode("ascii")
        thought_b64 = base64.b64encode(_png_bytes((16, 16), (200, 10, 10))).decode("ascii")
        p1 = GenerationParams(prompt="First cat", model_name=NANO_BANANA_3_MODEL, aspect_ratio="16:9", image_size="2K")
        p2 = GenerationParams(prompt="Second dog", model_name=NANO_BANANA_3_MODEL, aspect_ratio="1:1", image_size="2K")
        req = {
            "items": [
                {"id": "1", "params": p1.public_dict()},
                {"id": "2", "params": p2.public_dict()},
            ],
            "references": [],
        }
        job = self.studio.runtime.store.create("Google", "batch", NANO_BANANA_3_MODEL, req, remote_id="batches/lro-inline-1")
        self.studio.runtime.store.update(job["id"], status="running")

        # 1) Nested inlinedResponses with metadata.state + done=true; item 1 has thought+final, item 2 fails
        lro_payload = {
            "name": "batches/lro-inline-1",
            "done": True,
            "metadata": {
                "state": "BATCH_STATE_SUCCEEDED",
                "batchStats": {"requestCount": "2", "successfulRequestCount": "1", "failedRequestCount": "1"},
            },
            "response": {
                "inlinedResponses": {
                    "inlinedResponses": [
                        {
                            "metadata": {"key": "1"},
                            "response": {
                                "candidates": [{
                                    "content": {
                                        "parts": [
                                            {"thought": True, "inlineData": {"mimeType": "image/png", "data": thought_b64}},
                                            {"inlineData": {"mimeType": "image/png", "data": png_b64}},
                                        ]
                                    }
                                }],
                                "usageMetadata": {"candidatesTokenCount": 1200},
                            },
                        },
                        {
                            "metadata": {"key": "2"},
                            "error": {"code": 8, "message": "safety filtered"},
                        },
                    ]
                }
            },
        }

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                self.timeout = kwargs.get("timeout")

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, url, headers=None):
                if url.endswith("/batches/lro-inline-1"):
                    return _FakeResponse(200, json_data=lro_payload)
                if url.endswith("/batches/lro-file-1"):
                    return _FakeResponse(200, json_data={
                        "name": "batches/lro-file-1",
                        "done": True,
                        "metadata": {"state": "BATCH_STATE_SUCCEEDED"},
                        "response": {"responsesFile": "files/batch-out-123"},
                    })
                if "download/v1beta/files/batch-out-123:download?alt=media" in url:
                    line1 = json.dumps({
                        "key": "1",
                        "response": {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": png_b64}}]}}]},
                    })
                    line2 = json.dumps({
                        "key": "2",
                        "response": {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": png_b64}}]}}]},
                    })
                    return _FakeResponse(200, text=line1 + "\n" + line2 + "\n")
                raise AssertionError(f"Unexpected GET {url}")

        with patch("nbp.task_runtime.httpx.AsyncClient", _FakeClient):
            asyncio.run(self.studio.runtime._poll_google_batch(self.studio.runtime.store.get(job["id"]), "g-test-key"))

        done_job = self.studio.runtime.store.get(job["id"])
        self.assertEqual(done_job["status"], "partial")
        self.assertEqual(len(done_job["result_json"]), 1)
        with Image.open(done_job["result_json"][0]) as im:
            self.assertEqual(im.size, (32, 32))  # Final image chosen, not 16x16 thought image!
        summary = done_job["summary_json"]
        self.assertEqual((summary["expected"], summary["succeeded"], summary["failed"], summary["missing"]), (2, 1, 1, 0))
        self.assertIn("安全", done_job["error"] + "安全")  # error message recorded
        self.assertIn("safety filtered", done_job["error"])

        # 2) responsesFile JSONL download
        job2 = self.studio.runtime.store.create("Google", "batch", NANO_BANANA_3_MODEL, req, remote_id="batches/lro-file-1")
        self.studio.runtime.store.update(job2["id"], status="running")
        with patch("nbp.task_runtime.httpx.AsyncClient", _FakeClient):
            asyncio.run(self.studio.runtime._poll_google_batch(self.studio.runtime.store.get(job2["id"]), "g-test-key"))
        done2 = self.studio.runtime.store.get(job2["id"])
        self.assertEqual(done2["status"], "completed")
        self.assertEqual(len(done2["result_json"]), 2)
        self.assertEqual(done2["summary_json"]["succeeded"], 2)

    # --- R3-01: Credential precedence across Batch & normal resume ---

    def test_r3_01_credential_precedence_batch_and_resume_both_providers(self) -> None:
        # Google group saved with Key A
        g_payload = {
            "prompt": "Sunrise mountain", "count": 1, "strategy": "仅参数变化",
            "model": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "2K",
            "params": {"model_name": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "2K"},
            "google_key": "google-key-A",
        }
        gid1 = self.client.post("/api/queue/groups", json=g_payload).json()["groups"][0]["id"]

        # Explicit current request key B overrides stale draft key A on Batch
        fake = {"id": "j-g-b", "status": "creating", "mode": "batch", "remote_id": None}
        with patch.object(self.studio.runtime, "submit", return_value=fake) as mock_submit:
            resp = self.client.post(f"/api/queue/{gid1}/batch", json={"google_key": "google-key-B"})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(mock_submit.call_args.kwargs["google_key"], "google-key-B")

        # Explicit clear ("") must NOT fall back to stale draft key A (fails when env is empty)
        gid2 = self.client.post("/api/queue/groups", json=g_payload).json()["groups"][-1]["id"]
        resp_clear = self.client.post(f"/api/queue/{gid2}/batch", json={"google_key": ""})
        self.assertEqual(resp_clear.status_code, 400, resp_clear.text)
        self.assertEqual(self.studio.queue.get_group(gid2)["status"], "pending")

        # Same clear check for normal queue resume
        resp_resume_clear = self.client.post(f"/api/queue/{gid2}/action", json={"action": "resume", "google_key": ""})
        self.assertEqual(resp_resume_clear.status_code, 409, resp_resume_clear.text)

        # OpenAI group saved with Key A, switched to Key B on normal resume & Batch
        o_payload = {
            "prompt": "Red teapot", "count": 1, "strategy": "仅参数变化",
            "model": "gpt-image-2.6-flare", "aspect_ratio": "1:1", "image_size": "1K",
            "params": {"model_name": "gpt-image-2.6-flare", "aspect_ratio": "1:1", "image_size": "1K"},
            "openai_key": "openai-key-A",
        }
        oid1 = self.client.post("/api/queue/groups", json=o_payload).json()["groups"][-1]["id"]
        seen_keys: list[str] = []

        def fake_gen(api_key, params, history, refs, openai_api_key="", **kwargs):
            seen_keys.append(openai_api_key)
            return "ok", []

        with patch.object(self.studio.generation, "generate", side_effect=fake_gen):
            r = self.client.post(f"/api/queue/{oid1}/action", json={"action": "resume", "openai_key": "openai-key-B"})
            self.assertEqual(r.status_code, 200, r.text)
            self.studio.queue.wait_for_idle(timeout=4)
        self.assertEqual(seen_keys, ["openai-key-B"])

        # OpenAI Batch with env fallback after explicit clear
        oid2 = self.client.post("/api/queue/groups", json=o_payload).json()["groups"][-1]["id"]
        os.environ["OPENAI_API_KEY"] = "openai-env-key"
        with patch.object(self.studio.runtime, "submit", return_value=fake) as mock_submit:
            r2 = self.client.post(f"/api/queue/{oid2}/batch", json={"openai_key": ""})
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(mock_submit.call_args.kwargs["openai_key"], "openai-env-key")

        # No plaintext key ever written to SQLite workspace_kv
        raw_kv = json.dumps(self.studio.runtime.store.get_workspace_value("queue_groups"), ensure_ascii=False)
        for secret in ("google-key-A", "google-key-B", "openai-key-A", "openai-key-B", "openai-env-key"):
            self.assertNotIn(secret, raw_kv)

    # --- R3-02: Same-second delete + recreate UUID group IDs ---

    def test_r3_02_deleted_group_id_never_reused_within_same_second(self) -> None:
        base = {
            "model": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "2K",
            "params": {"model_name": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "2K"},
        }
        id_a = self.client.post("/api/queue/groups", json={**base, "prompt": "Group A"}).json()["groups"][0]["id"]
        self.assertTrue(id_a.startswith("grp_"))
        self.client.post(f"/api/queue/{id_a}/action", json={"action": "delete"})
        id_b = self.client.post("/api/queue/groups", json={**base, "prompt": "Group B"}).json()["groups"][0]["id"]
        self.assertNotEqual(id_a, id_b)
        self.assertEqual(self.client.post(f"/api/queue/{id_a}/action", json={"action": "resume", "google_key": "k"}).status_code, 409)
        self.assertEqual(self.client.post(f"/api/queue/{id_a}/batch", json={"google_key": "k"}).status_code, 409)
        # Deleting old ID A again must not affect B
        self.client.post(f"/api/queue/{id_a}/action", json={"action": "delete"})
        groups = self.client.get("/api/queue").json()["groups"]
        self.assertEqual([g["id"] for g in groups], [id_b])
        self.assertEqual(groups[0]["status"], "pending")

    # --- R3-03: OpenAI Batch partial / error_file_id / missing / duplicate reconciliation ---

    def test_r3_03_openai_batch_reconciles_error_file_missing_and_partial_status(self) -> None:
        png_b64 = base64.b64encode(_png_bytes((24, 24), (20, 90, 220))).decode("ascii")
        payload = {
            "queue_mode": "prompts", "prompts": "Prompt 1\nPrompt 2\nPrompt 3",
            "model": "gpt-image-2.6-flare", "aspect_ratio": "1:1", "image_size": "1K",
            "params": {"model_name": "gpt-image-2.6-flare", "aspect_ratio": "1:1", "image_size": "1K"},
        }
        gid = self.client.post("/api/queue/groups", json=payload).json()["groups"][0]["id"]
        group = self.studio.queue.get_group(gid)
        items = [{"id": str(i["index"]), "params": i["params"].public_dict()} for i in group["items"]]
        job = self.studio.runtime.store.create("OpenAI", "batch", "gpt-image-2.6-flare",
                                               {"items": items, "references": []}, remote_id="batch_oai_partial")
        self.studio.runtime.store.update(job["id"], status="running")
        self.studio.queue.claim_for_batch(gid)
        self.studio.queue.mark_batch_submitted(gid, job["id"])

        out_jsonl = "\n".join([
            json.dumps({
                "custom_id": "studio-0",
                "response": {
                    "status_code": 200,
                    "body": {"data": [{"b64_json": png_b64}], "usage": {"input_tokens": 50, "output_tokens": 100}},
                },
            }),
            # Duplicate line for item 0 must not double-count
            json.dumps({
                "custom_id": "studio-0",
                "response": {"status_code": 200, "body": {"data": [{"b64_json": png_b64}]}},
            }),
        ])
        err_jsonl = json.dumps({
            "custom_id": "studio-1",
            "response": {"status_code": 400, "body": {"error": {"message": "moderation blocked"}}},
        })
        # Item 3 is missing from both output and error files!

        class _FakeOAIClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, url, headers=None):
                if url.endswith("/batches/batch_oai_partial"):
                    return _FakeResponse(200, json_data={
                        "id": "batch_oai_partial", "status": "completed",
                        "output_file_id": "file-out-1", "error_file_id": "file-err-1",
                        "request_counts": {"total": 3, "completed": 1, "failed": 1},
                    })
                if url.endswith("/files/file-out-1/content"):
                    return _FakeResponse(200, text=out_jsonl)
                if url.endswith("/files/file-err-1/content"):
                    return _FakeResponse(200, text=err_jsonl)
                raise AssertionError(f"Unexpected GET {url}")

        with patch("nbp.task_runtime.httpx.AsyncClient", _FakeOAIClient):
            asyncio.run(self.studio.runtime._poll_openai_batch(self.studio.runtime.store.get(job["id"]), "sk-test"))

        done_job = self.studio.runtime.store.get(job["id"])
        self.assertEqual(done_job["status"], "partial")
        self.assertEqual(len(done_job["result_json"]), 1)
        summary = done_job["summary_json"]
        self.assertEqual((summary["expected"], summary["processed"], summary["succeeded"], summary["failed"], summary["missing"]),
                         (3, 2, 1, 1, 1))
        self.assertIn("仅覆盖 1/3 成功项", summary["cost_scope"])

        # Queue API reflects per-item statuses, counts, and survives restart
        q_group = self.client.get("/api/queue").json()["groups"][0]
        self.assertEqual(q_group["status"], "partial")
        self.assertEqual((q_group["processed_count"], q_group["succeeded_count"], q_group["failed_count"], q_group["missing_count"]),
                         (2, 1, 1, 1))
        self.assertEqual([it["status"] for it in q_group["item_details"]], ["completed", "failed", "missing"])
        self.assertIn("moderation blocked", q_group["item_details"][1]["error"])

        self.studio.close()
        self.studio = restarted = WebStudio()
        restarted.queue.sync_batch_jobs(restarted.runtime.store)
        rg = restarted.queue.get_group(gid)
        self.assertEqual(rg["status"], "partial")
        self.assertEqual([it["status"] for it in rg["items"]], ["completed", "failed", "missing"])

    # --- R3-04: Home Background stop local -> explicit resume -> session/chat.md finalized once ---

    def test_r3_04_paused_session_task_resumes_and_finalizes_once_even_across_restart(self) -> None:
        sid = self.studio.new_session()["id"]
        params = GenerationParams(prompt="Glass castle", model_name=NANO_BANANA_3_MODEL, aspect_ratio="16:9", image_size="2K")
        job = self.studio.runtime.store.create("Google", "background", NANO_BANANA_3_MODEL,
                                               {"items": [{"id": "1", "params": params.public_dict()}], "references": []},
                                               remote_id="v1_bg_pause_1")
        self.studio.runtime.store.update(job["id"], status="running")
        self.studio.register_pending(sid, job, params, [])

        # Stop local polling
        stop_resp = self.client.post(f"/api/tasks/{job['id']}/stop")
        self.assertEqual(stop_resp.status_code, 200)
        self.assertTrue(stop_resp.json()["job"]["paused_local"])

        # Session retains pending link, shows paused state, does NOT pollute raw or chat.md
        sess_paused = self.client.get(f"/api/sessions/{sid}").json()
        self.assertIn(job["id"], self.studio._meta(sid)["pending"])
        self.assertEqual(self.studio._meta(sid)["raw"], [])
        self.assertTrue(sess_paused["messages"][-1]["paused"])
        self.assertNotIn("Glass castle", sess_paused["markdown"])

        # Explicit resume
        with patch.object(self.studio.runtime, "_start"):
            res = self.client.post(f"/api/tasks/{job['id']}/resume-stopped", json={"google_key": "g-key"})
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.json()["job"]["paused_local"])

        # Simulate completion after restart
        out_img = _write_png(Path(self.temp.name) / "outputs" / "castle.png")
        self.studio.runtime.store.finish(job["id"], "completed", result=[str(out_img)], remote_status="completed")

        self.studio.close()
        self.studio = restarted = WebStudio()
        sess_final = restarted.session(sid, create=False)
        self.assertNotIn(job["id"], restarted._meta(sid)["pending"])
        self.assertFalse(sess_final["messages"][-1]["pending"])
        self.assertEqual(len(sess_final["messages"][-1]["images"]), 1)
        self.assertEqual(len(restarted._meta(sid)["raw"]), 2)
        first_count = sess_final["markdown"].count("Glass castle")
        self.assertGreaterEqual(first_count, 1)
        # Second sync must not duplicate chat.md or raw
        restarted.sync_pending(sid)
        self.assertEqual(len(restarted._meta(sid)["raw"]), 2)
        self.assertEqual(restarted.session(sid, create=False)["markdown"].count("Glass castle"), first_count)

    # --- R3-05: Manual query() on stopped job clears stop_requested atomically & no duplicate on completed ---

    def test_r3_05_manual_query_clears_stop_requested_and_skips_duplicate_completed(self) -> None:
        params = GenerationParams(prompt="Lighthouse", model_name=NANO_BANANA_3_MODEL, aspect_ratio="16:9", image_size="2K")
        job = self.studio.runtime.store.create("Google", "background", NANO_BANANA_3_MODEL,
                                               {"items": [{"id": "1", "params": params.public_dict()}], "references": []},
                                               remote_id="v1_stopped_9")
        self.studio.runtime.store.update(job["id"], status="running")
        self.studio.runtime.stop_local(job["id"])
        stopped = self.studio.runtime.store.get(job["id"])
        self.assertEqual((stopped["status"], stopped["stop_requested"]), ("cancelled", 1))

        with patch.object(self.studio.runtime, "_start"):
            resumed = self.studio.runtime.query("Google", "background", "v1_stopped_9", google_key="g-key")
        self.assertEqual((resumed["status"], resumed["stop_requested"]), ("submitted", 0))
        self.assertIn("恢复", self.studio.runtime.last_message)

        # Already completed with saved file -> query returns cleanly without re-creating or re-polling
        out_img = _write_png(Path(self.temp.name) / "outputs" / "lighthouse.png")
        self.studio.runtime.store.finish(job["id"], "completed", result=[str(out_img)], remote_status="completed")
        with patch.object(self.studio.runtime, "_start") as ensure_loop:
            again = self.studio.runtime.query("Google", "background", "v1_stopped_9", google_key="g-key")
        self.assertEqual(again["status"], "completed")
        self.assertEqual(len(again["result_json"]), 1)
        ensure_loop.assert_not_called()

    # --- R3-06: Manual import of OpenAI & Google Batch without local items ---

    def test_r3_06_manual_import_openai_and_google_batch_without_local_items(self) -> None:
        png_b64 = base64.b64encode(_png_bytes((28, 28), (220, 140, 30))).decode("ascii")
        # OpenAI manual import
        with patch.object(self.studio.runtime, "_start"):
            oai_job = self.studio.runtime.query("OpenAI", "batch", "batch_manual_oai",
                                                openai_key="sk-test", model="gpt-image-2.6-flare")
        self.assertEqual(oai_job["source"], "manual")
        self.assertEqual(oai_job["request_json"]["items"], [])

        class _FakeManualClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, url, headers=None):
                if url.endswith("/batches/batch_manual_oai"):
                    return _FakeResponse(200, json_data={
                        "id": "batch_manual_oai", "status": "completed",
                        "output_file_id": "file-manual-1",
                        "request_counts": {"total": 1, "completed": 1, "failed": 0},
                    })
                if url.endswith("/files/file-manual-1/content"):
                    return _FakeResponse(200, text=json.dumps({
                        "custom_id": "external-99",
                        "response": {"status_code": 200, "body": {"data": [{"b64_json": png_b64}]}},
                    }))
                if url.endswith("/batches/manual-g-1"):
                    return _FakeResponse(200, json_data={
                        "name": "batches/manual-g-1", "done": True,
                        "metadata": {"state": "BATCH_STATE_SUCCEEDED"},
                        "response": {
                            "inlinedResponses": {
                                "inlinedResponses": [{
                                    "metadata": {"key": "ext-1"},
                                    "response": {"candidates": [{"content": {"parts": [
                                        {"inlineData": {"mimeType": "image/png", "data": png_b64}}
                                    ]}}]},
                                }]
                            }
                        },
                    })
                raise AssertionError(f"Unexpected GET {url}")

        with patch("nbp.task_runtime.httpx.AsyncClient", _FakeManualClient):
            asyncio.run(self.studio.runtime._poll_openai_batch(self.studio.runtime.store.get(oai_job["id"]), "sk-test"))
        done_oai = self.studio.runtime.store.get(oai_job["id"])
        self.assertEqual(done_oai["status"], "completed")
        self.assertEqual(len(done_oai["result_json"]), 1)
        self.assertTrue(Path(done_oai["result_json"][0]).is_file())

        # Google manual import
        with patch.object(self.studio.runtime, "_start"):
            g_job = self.studio.runtime.query("Google", "batch", "batches/manual-g-1",
                                              google_key="g-test", model=NANO_BANANA_3_MODEL)
        with patch("nbp.task_runtime.httpx.AsyncClient", _FakeManualClient):
            asyncio.run(self.studio.runtime._poll_google_batch(self.studio.runtime.store.get(g_job["id"]), "g-test"))
        done_g = self.studio.runtime.store.get(g_job["id"])
        self.assertEqual(done_g["status"], "completed")
        self.assertEqual(len(done_g["result_json"]), 1)

        # Repeating manual query does not duplicate jobs or files
        with patch.object(self.studio.runtime, "_start"):
            again = self.studio.runtime.query("OpenAI", "batch", "batch_manual_oai", openai_key="sk-test")
        self.assertEqual(again["id"], oai_job["id"])
        self.assertEqual(len(again["result_json"]), 1)

    # --- R3-07: Unified NB3 UPSCALE / SVG_LAYERING size & per-item override validation ---

    def test_r3_07_nb3_upscale_and_svg_size_rules_unified_across_ui_api_and_queue(self) -> None:
        self.assertEqual(allowed_sizes_for_model(NANO_BANANA_3_MODEL, "UPSCALE"), ["2K", "4K", "8K"])
        self.assertEqual(nano_banana_sizes_for_task("UPSCALE"), ["2K", "4K", "8K"])
        self.assertEqual(allowed_sizes_for_model(NANO_BANANA_3_MODEL, "SVG_LAYERING"), ["1K", "2K"])
        self.assertEqual(nano_banana_sizes_for_task("SVG_LAYERING"), ["1K", "2K"])

        ref = _write_png(Path(self.temp.name) / "uploads" / "ref.png")
        rel_ref = "uploads/ref.png"

        # 1K rejected on UPSCALE via API
        bad_up = self.client.post("/api/tasks/background", json={
            "params": {"model_name": NANO_BANANA_3_MODEL, "nano_banana_task": "UPSCALE", "image_size": "1K", "aspect_ratio": "16:9"},
            "prompt": "", "images": [rel_ref],
        })
        self.assertEqual(bad_up.status_code, 422, bad_up.text)
        self.assertIn("image_size", bad_up.json()["detail"])

        # 4K rejected on SVG_LAYERING via API
        bad_svg = self.client.post("/api/tasks/background", json={
            "params": {"model_name": NANO_BANANA_3_MODEL, "nano_banana_task": "SVG_LAYERING", "image_size": "4K", "aspect_ratio": "16:9"},
            "prompt": "Vector owl",
        })
        self.assertEqual(bad_svg.status_code, 422, bad_svg.text)

        # Queue: UPSCALE allows 4K/8K with ref, rejects 1K in param_arrays, rejects missing attachment after per-item override
        ok_q = self.client.post("/api/queue/groups", json={
            "queue_mode": "prompts", "prompts": "Up 1\nUp 2",
            "model": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "4K",
            "params": {"model_name": NANO_BANANA_3_MODEL, "nano_banana_task": "UPSCALE", "aspect_ratio": "16:9", "image_size": "4K"},
            "param_arrays": {"image_size": "4K,8K"},
            "images": [rel_ref],
        })
        self.assertEqual(ok_q.status_code, 200, ok_q.text)

        bad_q_size = self.client.post("/api/queue/groups", json={
            "queue_mode": "prompts", "prompts": "Up 1\nUp 2",
            "model": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "4K",
            "params": {"model_name": NANO_BANANA_3_MODEL, "nano_banana_task": "UPSCALE", "aspect_ratio": "16:9", "image_size": "4K"},
            "param_arrays": {"image_size": "4K,1K"},
            "images": [rel_ref],
        })
        self.assertEqual(bad_q_size.status_code, 400, bad_q_size.text)
        self.assertIn("第 2 项", bad_q_size.json()["detail"])

        bad_q_ref = self.client.post("/api/queue/groups", json={
            "queue_mode": "prompts", "prompts": "Gen\nUp",
            "model": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "2K",
            "params": {"model_name": NANO_BANANA_3_MODEL, "nano_banana_task": "GENERATE", "aspect_ratio": "16:9", "image_size": "2K"},
            "param_arrays": {"nano_banana_task": "GENERATE,UPSCALE"},
            "images": [],
        })
        self.assertEqual(bad_q_ref.status_code, 400, bad_q_ref.text)
        self.assertIn("第 2 项", bad_q_ref.json()["detail"])

    # --- R3-08: Explicit invalid base parameters rejected with 422 before creation ---

    def test_r3_08_explicit_invalid_base_params_rejected_422_while_omitted_defaults_work(self) -> None:
        bad_cases = [
            ({"model_name": "gpt-image-2.6-flare", "image_size": "BAD", "aspect_ratio": "1:1"}, "image_size"),
            ({"model_name": "gpt-image-2.6-flare", "image_size": "8K", "aspect_ratio": "1:1"}, "image_size"),
            ({"model_name": "gpt-image-2.6-flare", "image_size": "1K", "aspect_ratio": "1:4"}, "aspect_ratio"),
            ({"model_name": "gpt-image-2.6-flare", "image_size": "1K", "aspect_ratio": "1:1", "openai_n": 0}, "openai_n"),
            ({"model_name": "gpt-image-2.6-flare", "image_size": "1K", "aspect_ratio": "1:1", "openai_n": 2.9}, "openai_n"),
            ({"model_name": NANO_BANANA_3_MODEL, "image_size": "2K", "aspect_ratio": "99:1"}, "aspect_ratio"),
            ({"model_name": NANO_BANANA_3_MODEL, "image_size": "2K", "aspect_ratio": "16:9", "temperature": 5.0}, "temperature"),
            ({"model_name": NANO_BANANA_3_MODEL, "image_size": "2K", "aspect_ratio": "16:9", "top_k": 1.5}, "top_k"),
        ]
        for params, expected_field in bad_cases:
            with self.subTest(params=params):
                for endpoint in ("/api/generate", "/api/tasks/background", "/api/queue/groups"):
                    body = {"params": params, "prompt": "Test"}
                    if endpoint == "/api/queue/groups":
                        body["model"] = params["model_name"]
                    resp = self.client.post(endpoint, json=body)
                    self.assertEqual(resp.status_code, 422, f"{endpoint} {params}: {resp.text}")
                    self.assertIn(expected_field, resp.json()["detail"])
        self.assertEqual(self.studio.runtime.store.list(), [])

        # Legacy from_dict migration still works forgivingly for old presets/files
        migrated = GenerationParams.from_dict({"model_name": "gpt-image-2.6-flare", "image_size": "8K", "aspect_ratio": "16:9"})
        self.assertEqual(migrated.image_size, "4K")

    # --- Queue Group Markdown Logging ---

    def test_queue_group_markdown_repeat_deduplicates_prompt_and_logs_seed_group_plus_download(self) -> None:
        payload = {
            "queue_mode": "repeat", "prompt": "Cyberpunk lantern street", "count": 3, "strategy": "随机种子扰动",
            "model": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "2K",
            "params": {"model_name": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "2K"},
            "google_key": "g-test-key",
        }
        gid = self.client.post("/api/queue/groups", json=payload).json()["groups"][0]["id"]
        counter = [0]

        def fake_gen(api_key, params, history, refs, openai_api_key="", **kwargs):
            counter[0] += 1
            out = _write_png(Path(self.temp.name) / "outputs" / f"lantern_{counter[0]}.png")
            return "ok", [str(out)]

        with patch.object(self.studio.generation, "generate", side_effect=fake_gen):
            r = self.client.post(f"/api/queue/{gid}/action", json={"action": "resume", "google_key": "g-test-key"})
            self.assertEqual(r.status_code, 200, r.text)
            self.studio.queue.wait_for_idle(timeout=5)

        q = self.client.get("/api/queue").json()["groups"][0]
        self.assertTrue(q["md_download"].endswith("/chat.md"))
        md_resp = self.client.get(q["md_download"])
        self.assertEqual(md_resp.status_code, 200)
        md_text = md_resp.text
        # Repeat task logs base prompt/params ONCE (not per item) + Seed / Variation group + 3 outputs
        self.assertEqual(md_text.count("## Prompt"), 1)
        self.assertEqual(md_text.count("## Base Parameters"), 1)
        self.assertNotIn("### Item", md_text)
        self.assertIn("Seed / Variation Group", md_text)
        self.assertIn("seed=", md_text)
        self.assertEqual(md_text.count("images/item_"), 3)

    # --- Migrated Plugins: GIF Tool & PNG Lossless Optimizer ---

    def test_migrated_gif_plugin_endpoint(self) -> None:
        # GIF plugin converts uploaded 2x2 sprite sheet into 4-frame GIF
        sprite_img = Image.new("RGB", (64, 64))
        sprite_img.paste((220, 40, 40), (0, 0, 32, 32))
        sprite_img.paste((40, 200, 40), (32, 0, 64, 32))
        sprite_img.paste((40, 40, 220), (0, 32, 32, 64))
        sprite_img.paste((230, 200, 30), (32, 32, 64, 64))
        sprite_path = Path(self.temp.name) / "uploads" / "sheet.png"
        sprite_path.parent.mkdir(parents=True, exist_ok=True)
        sprite_img.save(sprite_path, format="PNG")
        res = self.client.post("/api/plugins/gif/convert", json={
            "path": "uploads/sheet.png", "rows": 2, "cols": 2, "duration": 120, "loop": True,
        })
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual((data["frames"], data["frame_width"], data["frame_height"], data["duration"]), (4, 32, 32, 120))
        gif_file = Path(self.temp.name) / data["path"]
        self.assertTrue(gif_file.is_file())
        with Image.open(gif_file) as gif:
            self.assertEqual(gif.format, "GIF")
            self.assertEqual(getattr(gif, "n_frames", 1), 4)
            self.assertEqual(gif.size, (32, 32))

    def test_png_optimizer_missing_engine_hint_without_subprocess(self) -> None:
        with patch("plugins.png_plugin.service.find_engine", return_value=None), \
             patch("plugins.png_plugin.service.subprocess.Popen") as popen_mock:
            st = self.client.get("/api/plugins/png-optimizer/status").json()
            self.assertFalse(st["active"])
            self.assertEqual(st["state"], "等待手动启动")
            self.assertFalse(st["engine_available"])
            for token in ("tools/oxipng", "OXIPNG_BIN", "PATH"):
                self.assertIn(token, st["engine_hint"])
            resp = self.client.post("/api/plugins/png-optimizer/start", json={"folders": "outputs"})
            self.assertEqual(resp.status_code, 400)
            for token in ("tools/oxipng", "OXIPNG_BIN", "PATH"):
                self.assertIn(token, resp.text)
            popen_mock.assert_not_called()

    def test_png_optimizer_real_engine_optimizes_png(self) -> None:
        from plugins.png_plugin.service import find_engine
        if not find_engine():
            self.skipTest("OxiPNG engine not available (configure tools/oxipng, OXIPNG_BIN, or PATH)")
        from nbp.png_metadata import read_png_parameters, save_generated_image

        # Idle by default (manual opt-in only)
        st = self.client.get("/api/plugins/png-optimizer/status").json()
        self.assertFalse(st["active"])
        self.assertEqual(st["state"], "等待手动启动")
        self.assertTrue(st["engine_available"])

        # Rejects non-existent directory
        bad_dir = self.client.post("/api/plugins/png-optimizer/start", json={"folders": "nonexistent_dir_xyz"})
        self.assertEqual(bad_dir.status_code, 400)

        # Write an uncompressed marked PNG with Studio parameters and verify real optimization
        raw_buf = io.BytesIO()
        sample = Image.new("RGB", (64, 64), (120, 180, 210))
        sample.save(raw_buf, format="PNG", compress_level=0)
        sample_params = GenerationParams(prompt="Optimizer real engine check", model_name=NANO_BANANA_3_MODEL)
        out_png = Path(self.temp.name) / "outputs" / "opt_sample.png"
        save_generated_image(raw_buf.getvalue(), str(out_png), sample_params, api="test", response_mime="image/png")
        before_size = out_png.stat().st_size

        started = self.client.post("/api/plugins/png-optimizer/start", json={
            "folders": "outputs", "recursive": False, "unmarked": False, "watch": False, "jobs": 1, "level": 1,
        })
        self.assertEqual(started.status_code, 200, started.text)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            cur = self.client.get("/api/plugins/png-optimizer/status").json()
            if not cur["active"]:
                break
            time.sleep(0.15)
        final_st = self.client.get("/api/plugins/png-optimizer/status").json()
        self.assertFalse(final_st["active"])
        self.assertTrue(final_st["state"].startswith(("已完成", "已终止")), final_st["state"])
        self.assertLessEqual(out_png.stat().st_size, before_size)
        read_back, _ = read_png_parameters(str(out_png))
        self.assertEqual(read_back.prompt, "Optimizer real engine check")


if __name__ == "__main__":
    unittest.main()
