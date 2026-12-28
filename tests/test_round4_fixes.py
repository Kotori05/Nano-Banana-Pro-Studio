from __future__ import annotations

import asyncio
import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from nbp.config import ASPECT_RATIO_OPTIONS, NANO_BANANA_3_MODEL
from nbp.params import GenerationParams, save_last_params
from nbp.web_app import WebStudio, create_web_app


def _png_bytes(color=(30, 140, 210), size=(24, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _write_png(path: Path, color=(30, 140, 210), size=(24, 24)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(color, size))
    return path


class _FakeHttpResponse:
    def __init__(self, status_code: int = 200, *, json_data=None, content: bytes = b"") -> None:
        self.status_code = status_code
        self._json = json_data
        self.content = content
        self.text = content.decode("utf-8", errors="replace") if content else json.dumps(json_data or {})

    def json(self):
        return self._json


class Round4FixesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old_cwd = Path.cwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, self.old_cwd)
        self.env_patch = patch.dict(
            os.environ,
            {
                "BANANA_STUDIO_STATE_DIR": str(Path(self.temp.name) / "state"),
                "GOOGLE_CLOUD_API_KEY": "",
                "GEMINI_API_KEY": "",
                "GOOGLE_API_KEY": "",
                "OPENAI_API_KEY": "",
            },
            clear=False,
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.studio = WebStudio()
        self.addCleanup(self.studio.close)
        self.client = TestClient(create_web_app(self.studio))

    # --- User Feedback 1 & 2: Startup banner clears on resume + immediate console poll logs ---

    def test_startup_banner_clears_after_resume_and_logs_console_status(self) -> None:
        job = self.studio.runtime.store.create(
            "Google", "batch", NANO_BANANA_3_MODEL,
            {"items": [{"id": "0", "params": {"prompt": "test", "model_name": NANO_BANANA_3_MODEL}}], "references": []},
            remote_id="batches/resume-check-1",
        )
        self.studio.runtime.store.update(job["id"], status="running", remote_status="queued")

        boot = self.client.get("/api/bootstrap").json()
        self.assertIn("启动发现 1 个未完成任务", boot["startup"])
        # No double ⚠ prefix in API banner (HTML already renders one ⚠ icon).
        self.assertFalse(boot["startup"].startswith("⚠"))

        polled = threading.Event()

        async def fake_poll(self_rt, j, key):
            self_rt.store.update(j["id"], remote_status="running")
            polled.set()

        buf = io.StringIO()
        with patch.object(type(self.studio.runtime), "_poll_once", fake_poll), \
             patch("nbp.task_runtime.poll_delay", return_value=30.0), \
             redirect_stdout(buf):
            res = self.client.post("/api/tasks/resume", json={"google_key": "gk-resume-secret"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["startup"], "")
            self.assertTrue(polled.wait(timeout=3.0))
            time.sleep(0.05)

        # Banner stays cleared while the confirmed job is still actively polling.
        self.assertEqual(self.client.get("/api/bootstrap").json()["startup"], "")
        self.assertEqual(self.client.get("/api/tasks").json()["startup"], "")
        out = buf.getvalue()
        self.assertIn("[RESUME]", out)
        self.assertIn("[POLL_START]", out)
        self.assertIn("[POLL]", out)
        self.assertNotIn("gk-resume-secret", out)

        # Missing key re-enables confirmation banner and emits wait-key log instead of silent drop.
        job2 = self.studio.runtime.store.create(
            "OpenAI", "batch", "gpt-image-2.6-sunburst",
            {"items": [{"id": "0", "params": {"prompt": "test", "model_name": "gpt-image-2.6-sunburst"}}], "references": []},
            remote_id="batch_no_key_1",
        )
        self.studio.runtime.store.update(job2["id"], status="running")
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            self.studio.runtime.resume_pending(google_key="", openai_key="")
            self.studio.runtime.wait_for_idle(timeout=2.0)
        self.assertIn("[POLL_WAIT_KEY]", buf2.getvalue())
        self.assertIn("启动发现 1 个未完成任务", self.studio.runtime.startup_banner())

    # --- User Feedback 3: Read last params option + auto-load UI ---

    def test_last_params_api_and_ui_controls_present(self) -> None:
        self.assertFalse(self.client.get("/api/last_params").json()["exists"])
        p = GenerationParams(
            prompt="Moonlit fox", model_name="gpt-image-2.6-sunburst",
            aspect_ratio="16:9", image_size="2K",
        )
        p.extra.update(openai_quality="high", openai_format="webp", openai_compression=85, openai_n=2)
        save_last_params(p)
        data = self.client.get("/api/last_params").json()
        self.assertTrue(data["exists"])
        self.assertEqual(data["params"]["prompt"], "Moonlit fox")
        self.assertEqual(data["params"]["image_size"], "2K")
        self.assertEqual(data["params"]["extra"]["openai_quality"], "high")
        html = self.client.get("/").text
        self.assertIn("启动自动读取上次参数", html)
        self.assertIn("loadLastParamsToQueue", html)
        self.assertIn("loadLastParamsToTask", html)
        self.assertGreaterEqual(html.count("读取上次参数"), 4)

    # --- R4-01: Rejected start requests have zero side effects ---

    def test_r4_01_rejected_start_never_mutates_running_credentials_or_concurrency(self) -> None:
        r = self.client.post("/api/queue/groups", json={
            "queue_mode": "prompts",
            "prompts": "First item\nSecond item",
            "params": {"model_name": "gpt-image-2.6-sunburst", "aspect_ratio": "1:1", "image_size": "1K"},
            "openai_key": "sk-key-A",
        })
        self.assertEqual(r.status_code, 200, r.text)
        gid_a = r.json()["groups"][0]["id"]

        # Create a second pending group with its own key to check concurrency-full & empty-key rejections.
        r2 = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Pending B", "count": 1,
            "params": {"model_name": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "2K"},
            "google_key": "gk-orig-B",
        })
        self.assertEqual(r2.status_code, 200, r2.text)
        gid_b = [g["id"] for g in r2.json()["groups"] if g["id"] != gid_a][0]

        first_entered = threading.Event()
        release_first = threading.Event()
        seen_calls: list[tuple[str, str, str]] = []

        def fake_generate(api_key, params, history, refs, openai_api_key="", **kwargs):
            seen_calls.append((params.prompt, api_key, openai_api_key))
            if params.prompt == "First item":
                first_entered.set()
                release_first.wait(timeout=5.0)
            out = _write_png(Path(self.temp.name) / "outputs" / f"r401_{len(seen_calls)}.png")
            return "ok", [str(out)]

        with patch.object(self.studio.generation, "generate", side_effect=fake_generate):
            start_a = self.client.post(f"/api/queue/{gid_a}/action", json={
                "action": "resume", "openai_key": "sk-key-A", "concurrency": 1,
            })
            self.assertEqual(start_a.status_code, 200, start_a.text)
            self.assertTrue(first_entered.wait(timeout=3.0))

            # Duplicate start with key B and concurrency 3 -> 409, zero side effects!
            dup = self.client.post(f"/api/queue/{gid_a}/action", json={
                "action": "resume", "openai_key": "sk-key-B", "concurrency": 3,
            })
            self.assertEqual(dup.status_code, 409)
            self.assertEqual(self.studio.generation.max_concurrency, 1)

            # Concurrency full on group B with new key -> 409, does NOT overwrite group B draft key!
            busy = self.client.post(f"/api/queue/{gid_b}/action", json={
                "action": "resume", "google_key": "gk-should-not-stick", "concurrency": 1,
            })
            self.assertEqual(busy.status_code, 409)
            self.assertEqual(self.studio.queue.get_group(gid_b)["api_key"], "gk-orig-B")
            self.assertEqual(self.studio.generation.max_concurrency, 1)

            # Explicit clear with higher concurrency -> 409 (missing key), must NOT raise concurrency or wipe draft key!
            empty_key = self.client.post(f"/api/queue/{gid_b}/action", json={
                "action": "resume", "google_key": "", "concurrency": 4,
            })
            self.assertEqual(empty_key.status_code, 409)
            self.assertEqual(self.studio.queue.get_group(gid_b)["api_key"], "gk-orig-B")
            self.assertEqual(self.studio.generation.max_concurrency, 1)

            # Failed batch submission (explicit empty key) must also keep group B draft key intact.
            bad_batch = self.client.post(f"/api/queue/{gid_b}/batch", json={"google_key": ""})
            self.assertEqual(bad_batch.status_code, 400)
            self.assertEqual(self.studio.queue.get_group(gid_b)["api_key"], "gk-orig-B")
            self.assertEqual(self.studio.queue.get_group(gid_b)["status"], "pending")

            # Release item 1 and wait for group A to finish.
            release_first.set()
            self.assertTrue(self.studio.queue.wait_for_idle(timeout=5.0))

        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[0], ("First item", "", "sk-key-A"))
        self.assertEqual(seen_calls[1], ("Second item", "", "sk-key-A"))
        self.assertEqual(self.studio.queue.get_group(gid_b)["status"], "pending")

        # Keys must never be persisted into SQLite.
        db_bytes = self.studio.runtime.store.path.read_bytes()
        for secret in (b"sk-key-A", b"sk-key-B", b"gk-orig-B", b"gk-should-not-stick"):
            self.assertNotIn(secret, db_bytes)

    # --- R4-02: Google manual import reconciles batchStats against unique results ---

    def test_r4_02_google_manual_import_missing_items_inline_and_file_with_duplicates(self) -> None:
        img_b64 = base64.b64encode(_png_bytes((200, 90, 40))).decode("ascii")
        valid_entry = {
            "key": "0",
            "response": {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": img_b64}}]}}]},
        }

        # Case 1: Inline with batchStats=2, only 1 unique key (plus a duplicate of key "0").
        j_inline = self.studio.runtime.store.create(
            "Google", "batch", NANO_BANANA_3_MODEL,
            {"version": 1, "items": [], "references": [], "manual": True},
            remote_id="batches/manual-inline-miss", source="manual",
        )
        inline_lro = {
            "name": "batches/manual-inline-miss",
            "done": True,
            "metadata": {
                "state": "BATCH_STATE_SUCCEEDED",
                "batchStats": {"requestCount": "2", "successfulRequestCount": "2"},
            },
            "response": {"inlinedResponses": {"inlinedResponses": [valid_entry, valid_entry]}},
        }
        self.studio.runtime._finalize_google_batch(j_inline, inline_lro)
        saved_inline = self.studio.runtime.store.get(j_inline["id"])
        self.assertEqual(saved_inline["status"], "partial")
        self.assertEqual(len(saved_inline["result_json"]), 1)
        s1 = saved_inline["summary_json"]
        self.assertEqual((s1["expected"], s1["succeeded"], s1["missing"], s1["duplicates"]), (2, 1, 1, 1))

        # Case 2: responsesFile with batchStats=2, only 1 unique key (plus duplicate line).
        j_file = self.studio.runtime.store.create(
            "Google", "batch", NANO_BANANA_3_MODEL,
            {"version": 1, "items": [], "references": [], "manual": True},
            remote_id="batches/manual-file-miss", source="manual",
        )
        file_lro = {
            "name": "batches/manual-file-miss",
            "done": True,
            "metadata": {
                "state": "BATCH_STATE_SUCCEEDED",
                "batchStats": {"requestCount": 2, "successfulRequestCount": 2},
            },
            "response": {"responsesFile": "files/batch-manual-out"},
        }
        jsonl_bytes = (json.dumps(valid_entry) + "\n" + json.dumps(valid_entry) + "\n").encode("utf-8")
        self.studio.runtime._finalize_google_batch(j_file, file_lro, file_content=jsonl_bytes)
        saved_file = self.studio.runtime.store.get(j_file["id"])
        self.assertEqual(saved_file["status"], "partial")
        self.assertEqual(len(saved_file["result_json"]), 1)
        s2 = saved_file["summary_json"]
        self.assertEqual((s2["expected"], s2["succeeded"], s2["missing"], s2["duplicates"]), (2, 1, 1, 1))

    # --- R4-03: Google LRO done=true + error overrides stale metadata.state ---

    def test_r4_03_google_done_error_overrides_stale_active_state(self) -> None:
        for stale in ("BATCH_STATE_RUNNING", "BATCH_STATE_PENDING"):
            payload = {
                "name": "batches/err-stale",
                "done": True,
                "error": {"code": 13, "message": "Internal batch failure"},
                "metadata": {"state": stale},
            }
            mapped, raw = self.studio.runtime._map_remote_status("batches/err-stale", payload)
            self.assertEqual((mapped, raw), ("failed", "failed"))

        job = self.studio.runtime.store.create(
            "Google", "batch", NANO_BANANA_3_MODEL,
            {"items": [{"id": "0", "params": {"prompt": "err", "model_name": NANO_BANANA_3_MODEL}}], "references": []},
            remote_id="batches/err-stale-poll",
        )
        self.studio.runtime.store.update(job["id"], status="running")

        calls = {"get": 0, "post": 0}

        class _MockClient:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get(self, url, headers=None):
                calls["get"] += 1
                return _FakeHttpResponse(200, json_data={
                    "name": "batches/err-stale-poll",
                    "done": True,
                    "error": {"code": 13, "message": "Backend crashed"},
                    "metadata": {"state": "BATCH_STATE_RUNNING"},
                })

            async def post(self, url, headers=None, **kw):
                calls["post"] += 1
                raise AssertionError("must never re-submit")

        with patch("nbp.task_runtime.httpx.AsyncClient", _MockClient):
            asyncio.run(self.studio.runtime._run_job(job["id"], "gk-test"))

        finished = self.studio.runtime.store.get(job["id"])
        self.assertEqual(finished["status"], "failed")
        self.assertIn("Backend crashed", finished["error"])
        self.assertEqual(calls, {"get": 1, "post": 0})

        # Normal active state with done=False stays active.
        active_mapped, active_raw = self.studio.runtime._map_remote_status(
            "batches/still-running", {"done": False, "metadata": {"state": "BATCH_STATE_RUNNING"}}
        )
        self.assertEqual((active_mapped, active_raw), ("active", "running"))

    # --- R4-04: Explicit image_size & aspect_ratio validated value == final stored value ---

    def test_r4_04_explicit_size_and_aspect_consistency_across_all_entry_points(self) -> None:
        # Valid normalized inputs keep intent (NOT falling back to 4K or 1:1).
        q1 = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Size check 1", "count": 1,
            "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1k", "aspect_ratio": " 16:9 "},
        })
        self.assertEqual(q1.status_code, 200, q1.text)
        g1 = q1.json()["groups"][0]
        self.assertEqual(g1["item_details"][0]["image_size"], "1K")
        self.assertEqual(g1["item_details"][0]["aspect_ratio"], "16:9")

        q2 = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Size check 2", "count": 1,
            "params": {
                "model_name": "gpt-image-2.6-sunburst",
                "image_size": " 2K ",
                "aspect_ratio": ASPECT_RATIO_OPTIONS[0],  # Formal UI label "16:9 横版风景 5504x3072"
            },
        })
        self.assertEqual(q2.status_code, 200, q2.text)
        g2 = q2.json()["groups"][-1]
        self.assertEqual(g2["item_details"][0]["image_size"], "2K")
        self.assertEqual(g2["item_details"][0]["aspect_ratio"], "16:9")

        # Invalid aspect_ratio ("BAD", "16:9abc") & invalid image_size ("8K") rejected with 4xx across all endpoints.
        for bad_ar in ("BAD", "16:9abc", "1:4"):
            r_gen = self.client.post("/api/generate", json={
                "prompt": "test", "params": {"model_name": "gpt-image-2.6-sunburst", "aspect_ratio": bad_ar, "image_size": "1K"},
            })
            self.assertGreaterEqual(r_gen.status_code, 400)
            self.assertLess(r_gen.status_code, 500)
            self.assertIn("aspect_ratio", r_gen.text)

            r_bg = self.client.post("/api/tasks/background", json={
                "prompt": "test", "params": {"model_name": "gpt-image-2.6-sunburst", "aspect_ratio": bad_ar, "image_size": "1K"},
            })
            self.assertGreaterEqual(r_bg.status_code, 400)
            self.assertLess(r_bg.status_code, 500)
            self.assertIn("aspect_ratio", r_bg.text)

            r_q = self.client.post("/api/queue/groups", json={
                "queue_mode": "repeat", "prompt": "test", "count": 1,
                "params": {"model_name": "gpt-image-2.6-sunburst", "aspect_ratio": bad_ar, "image_size": "1K"},
            })
            self.assertGreaterEqual(r_q.status_code, 400)
            self.assertLess(r_q.status_code, 500)
            self.assertIn("aspect_ratio", r_q.text)

            r_arr = self.client.post("/api/queue/groups", json={
                "queue_mode": "repeat", "prompt": "test", "count": 2,
                "params": {"model_name": "gpt-image-2.6-sunburst", "aspect_ratio": "16:9", "image_size": "1K"},
                "param_arrays": {"aspect_ratio": f"16:9,{bad_ar}"},
            })
            self.assertGreaterEqual(r_arr.status_code, 400)
            self.assertLess(r_arr.status_code, 500)
            self.assertIn("aspect_ratio", r_arr.text)

        # Per-item array lowercase / whitespace size keeps intent.
        q3 = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Array norm", "count": 2,
            "params": {"model_name": "gpt-image-2.6-sunburst", "aspect_ratio": "16:9", "image_size": "4K"},
            "param_arrays": {"image_size": " 1k , 2K ", "aspect_ratio": "16:9, 1:1"},
        })
        self.assertEqual(q3.status_code, 200, q3.text)
        g3 = q3.json()["groups"][-1]
        self.assertEqual([it["image_size"] for it in g3["item_details"]], ["1K", "2K"])
        self.assertEqual([it["aspect_ratio"] for it in g3["item_details"]], ["16:9", "1:1"])

    # --- R4-05 & R4-06: Direct MD download without SSE/queue poll + deduplicated gallery ---

    def test_r4_05_and_r4_06_direct_md_download_and_deduplicated_gallery(self) -> None:
        r = self.client.post("/api/queue/groups", json={
            "queue_mode": "prompts",
            "prompts": "Alpha mountain\nBeta river",
            "params": {"model_name": NANO_BANANA_3_MODEL, "aspect_ratio": "16:9", "image_size": "2K"},
            "google_key": "gk-test",
        })
        self.assertEqual(r.status_code, 200, r.text)
        gid = r.json()["groups"][0]["id"]

        with patch.object(self.studio.runtime, "_start"):
            b = self.client.post(f"/api/queue/{gid}/batch", json={"google_key": "gk-test"})
        self.assertEqual(b.status_code, 200, b.text)
        job_id = b.json()["submitted_job"]["id"]
        self.studio.runtime.store.update(job_id, remote_id="batches/r405-1")

        # Complete batch directly in store (simulating background completion with NO SSE and NO GET /api/queue).
        img1 = _write_png(Path(self.temp.name) / "outputs" / "b1.png", (10, 100, 200))
        img2 = _write_png(Path(self.temp.name) / "outputs" / "b2.png", (200, 100, 10))
        summary = {
            "expected": 2, "processed": 2, "succeeded": 2, "failed": 0, "missing": 0, "duplicates": 0,
            "image_count": 2, "manual_import": False, "cost_scope": "对账 2/2 成功（失败 0、缺失 0、图片 2 张）",
            "items": [
                {"id": "0", "status": "completed", "images": [str(img1)], "error": ""},
                {"id": "1", "status": "completed", "images": [str(img2)], "error": ""},
            ],
        }
        self.studio.runtime.store.finish(
            job_id, "completed", result=[str(img1), str(img2)], remote_status="succeeded", summary=summary
        )

        # R4-05: Direct GET /api/queue/{gid}/chat.md MUST reflect completed immediately (no prior GET /api/queue)!
        md_resp = self.client.get(f"/api/queue/{gid}/chat.md")
        self.assertEqual(md_resp.status_code, 200)
        self.assertIn("- Status: completed", md_resp.text)
        self.assertEqual(md_resp.text.count("images/item_"), 2)

        # R4-06: GET /api/queue group images == 2 AND gallery == 2 unique entries (not 4).
        q_data = self.client.get("/api/queue").json()
        self.assertEqual(len(q_data["groups"][0]["images"]), 2)
        self.assertEqual(len(q_data["gallery"]), 2)
        self.assertEqual(len({g["path"] for g in q_data["gallery"]}), 2)

        # Restart and immediately download chat.md & verify gallery stays deduplicated.
        self.studio.close()
        restarted = WebStudio()
        self.addCleanup(restarted.close)
        c2 = TestClient(create_web_app(restarted))
        md_resp2 = c2.get(f"/api/queue/{gid}/chat.md")
        self.assertEqual(md_resp2.status_code, 200)
        self.assertIn("- Status: completed", md_resp2.text)
        self.assertEqual(md_resp2.text.count("images/item_"), 2)
        q_data2 = c2.get("/api/queue").json()
        self.assertEqual(len(q_data2["gallery"]), 2)

    # --- R4-07: GIF returns actual Pillow-encoded duration & FPS ---

    def test_r4_07_gif_reports_actual_encoded_duration_and_fps(self) -> None:
        sheet = Image.new("RGB", (64, 32))
        sheet.paste((220, 40, 40), (0, 0, 32, 32))
        sheet.paste((40, 40, 220), (32, 0, 64, 32))
        src = Path(self.temp.name) / "uploads" / "two_frames.png"
        src.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(src, format="PNG")

        # 24 FPS -> requested 42 ms -> Pillow encodes 40 ms (25.0 FPS), flagged as rounded.
        r24 = self.client.post("/api/plugins/gif/convert", json={
            "path": "uploads/two_frames.png", "rows": 1, "cols": 2, "duration": 42, "loop": True,
        })
        self.assertEqual(r24.status_code, 200, r24.text)
        d24 = r24.json()
        with Image.open(Path(self.temp.name) / d24["path"]) as gif24:
            real_dur = int(gif24.info.get("duration"))
        self.assertEqual(d24["actual_duration"], real_dur)
        self.assertEqual(d24["duration"], real_dur)
        self.assertEqual(d24["requested_duration"], 42)
        self.assertEqual(d24["actual_fps"], round(1000.0 / real_dur, 2))
        self.assertTrue(d24["duration_rounded"])

        # 10 FPS -> 100 ms exact (not rounded).
        r10 = self.client.post("/api/plugins/gif/convert", json={
            "path": "uploads/two_frames.png", "rows": 1, "cols": 2, "duration": 100, "loop": True,
        })
        self.assertEqual(r10.status_code, 200, r10.text)
        d10 = r10.json()
        self.assertEqual((d10["actual_duration"], d10["actual_fps"], d10["duration_rounded"]), (100, 10.0, False))

        # Minimum interval -> 10 ms exact (100.0 FPS).
        rmin = self.client.post("/api/plugins/gif/convert", json={
            "path": "uploads/two_frames.png", "rows": 1, "cols": 2, "duration": 10, "loop": False,
        })
        self.assertEqual(rmin.status_code, 200, rmin.text)
        dmin = rmin.json()
        self.assertEqual((dmin["actual_duration"], dmin["actual_fps"], dmin["duration_rounded"]), (10, 100.0, False))


if __name__ == "__main__":
    unittest.main()
