"""Round 5 regression tests: R5-01 through R5-07 + user requests."""
from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from nbp.config import NANO_BANANA_3_MODEL
from nbp.params import (
    GenerationParams,
    load_last_params,
    parse_explicit_bool,
    save_last_params,
)
from nbp.png_metadata import save_png_with_parameters
from nbp.task_runtime import (
    google_batch_request,
    inspect_local_results,
    poll_delay,
)
from nbp.web_app import WebStudio, create_web_app

GEMINI_3_1_FLASH_IMAGE_MODEL = "gemini-3.1-flash-image-preview"


def _png_bytes(color: tuple[int, int, int] = (20, 120, 220), size: tuple[int, int] = (16, 16)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _png_b64(color: tuple[int, int, int] = (20, 120, 220)) -> str:
    return base64.b64encode(_png_bytes(color)).decode("ascii")


class Round5FixesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.old_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.old_cwd)
        self.env = patch.dict(os.environ, {
            "BANANA_STUDIO_STATE_DIR": str(self.root / "state"),
            "OPENAI_API_KEY": "",
            "GOOGLE_CLOUD_API_KEY": "",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        self.studio = WebStudio()
        self.addCleanup(self.studio.close)
        self.app = create_web_app(self.studio)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    # ---- Poll intervals (user confirmed 15s / 60s) --------------------------
    def test_poll_delay_defaults_and_env_override(self):
        self.assertEqual(poll_delay("background"), 15.0)
        self.assertEqual(poll_delay("batch"), 60.0)
        with patch.dict(os.environ, {
            "BANANA_POLL_BACKGROUND_SECONDS": "25",
            "BANANA_POLL_BATCH_SECONDS": "90",
        }):
            self.assertEqual(poll_delay("background"), 25.0)
            self.assertEqual(poll_delay("batch"), 90.0)
        with patch.dict(os.environ, {"BANANA_POLL_BACKGROUND_SECONDS": "1"}):
            self.assertEqual(poll_delay("background"), 5.0)

    # ---- User Req 1: PNG drag-drop & reference image restoration ------------
    def test_png_read_restores_references_and_reports_missing(self):
        uploads = self.root / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        ref1 = uploads / "ref_ok.png"
        ref1.write_bytes(_png_bytes((200, 40, 40)))
        missing_ref = "uploads/ref_gone.png"
        outside_ref = str(Path(self.tmp.name).parent / "outside_secret.png")

        params = GenerationParams(
            prompt="Restore refs",
            model_name=NANO_BANANA_3_MODEL,
            image_size="1536x1024",
            aspect_ratio="16:9 横版风景 5504x3072",
            extra={"user_images": ["uploads/ref_ok.png", missing_ref, outside_ref]},
        )
        out_png = uploads / "generated.png"
        save_png_with_parameters(Image.new("RGB", (16, 16), (40, 200, 40)), out_png, params, enabled=True)

        res = self.client.post("/api/png/read", json={"path": "uploads/generated.png"})
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(body["params"]["image_size"], "1536x1024")
        refs = body["references"]
        self.assertEqual(len(refs), 1)
        self.assertTrue(refs[0]["exists"])
        self.assertEqual(refs[0]["name"], "ref_ok.png")
        self.assertTrue(refs[0]["url"].startswith("/api/asset?path="))
        self.assertEqual(len(body["missing_references"]), 2)

        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        js = (Path(__file__).resolve().parent.parent / "web" / "js" / "useStudio.js").read_text(encoding="utf-8")
        self.assertIn('@drop.prevent.stop="dropPng($event)"', html)
        self.assertIn("async function dropPng", js)
        self.assertIn("state.pngReferences", js)

    # ---- User Req 2, 3, 4: Saved pending group details & rich queue status --
    def test_saved_pending_group_exposes_attachments_params_and_live_batch_status(self):
        uploads = self.root / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        (uploads / "a.png").write_bytes(_png_bytes((10, 20, 30)))
        (uploads / "b.png").write_bytes(_png_bytes((30, 20, 10)))

        res = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat",
            "prompt": "Line one\nLine two",
            "count": 1,
            "strategy": "仅参数变化",
            "params": {
                "model_name": NANO_BANANA_3_MODEL,
                "image_size": "1536x1024",
                "aspect_ratio": "16:9",
                "nano_banana_task": "GENERATE",
                "nano_banana_background": "TRANSPARENT",
                "nano_banana_thinking": "HIGH",
                "system_instruction": "Keep crisp edges",
            },
            "images": ["uploads/a.png", "uploads/b.png"],
        })
        self.assertEqual(res.status_code, 200, res.text)
        group = res.json()["groups"][0]
        self.assertEqual(group["status"], "pending")
        self.assertEqual(group["total"], 1)
        self.assertEqual(group["model"], NANO_BANANA_3_MODEL)
        self.assertEqual(group["image_size"], "1536x1024")
        self.assertEqual(group["nano_banana_background"], "TRANSPARENT")
        self.assertEqual(group["nano_banana_thinking"], "HIGH")
        self.assertEqual(group["attachment_count"], 2)
        self.assertEqual([a["name"] for a in group["attachments"]], ["a.png", "b.png"])
        self.assertEqual(group["system_instruction"], "Keep crisp edges")

        # Link a running Batch job and verify live status in API + log text
        job = self.studio.runtime.store.create(
            "Google", "batch", NANO_BANANA_3_MODEL,
            {"prompt": "Line one", "params": {"model_name": NANO_BANANA_3_MODEL},
             "items": [{"id": "0", "prompt": "Line one"}]},
            status="running", remote_id="batches/live-999", job_id="batchlive1234",
        )
        self.studio.runtime.store.update(
            job["id"], remote_status="JOB_STATE_RUNNING", poll_attempts=4, error="temporary timeout",
        )
        self.studio.queue.claim_for_batch(group["id"])
        self.studio.queue.mark_batch_submitted(group["id"], job["id"])
        qres = self.client.get("/api/queue")
        self.assertEqual(qres.status_code, 200)
        qdata = qres.json()
        g = qdata["groups"][0]
        self.assertEqual(g["batch_remote_id"], "batches/live-999")
        self.assertEqual(g["batch_remote_status"], "JOB_STATE_RUNNING")
        self.assertEqual(g["batch_job_status"], "running")
        self.assertEqual(g["batch_poll_attempts"], 4)
        self.assertIn("JOB_STATE_RUNNING", qdata["log"])
        self.assertIn("batches/live-999", qdata["log"])
        self.assertIn("已查询 4 次", qdata["log"])
        self.assertIn("附件=2", qdata["log"])

    # ---- R5-01: Queue load-last-params isolation ----------------------------
    def test_r5_01_queue_load_last_params_resets_dirty_state(self):
        js = (Path(__file__).resolve().parent.parent / "web" / "js" / "useStudio.js").read_text(encoding="utf-8")
        start = js.index("async function loadLastParamsToQueue()")
        end = js.index("async function loadLastParamsToTask()")
        block = js[start:end]
        for expected in (
            "state.queueAttachments = []",
            'target.array_image_size = ""',
            'target.array_aspect_ratio = ""',
            'target.array_nano_banana_thinking = ""',
            'target.queue_mode = "repeat"',
            "target.count = 1",
            'target.strategy = "仅参数变化"',
            'target.prompts = ""',
            'target.prompt = String(src.prompt ?? "")',
            "rawBatch.length > 1",
        ):
            self.assertIn(expected, block)

        saved = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat",
            "prompt": "First line\nSecond line\nThird line",
            "count": 1,
            "strategy": "仅参数变化",
            "params": {"model_name": NANO_BANANA_3_MODEL, "image_size": "2K", "aspect_ratio": "16:9"},
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        g = saved.json()["groups"][0]
        self.assertEqual(g["total"], 1)
        self.assertEqual(g["item_details"][0]["prompt"], "First line\nSecond line\nThird line")

    # ---- R5-02: Queue enable_search boolean parsing -------------------------
    def test_r5_02_enable_search_false_default_and_strict_parsing(self):
        js = (Path(__file__).resolve().parent.parent / "web" / "js" / "useStudio.js").read_text(encoding="utf-8")
        self.assertIn("enable_search: false", js)
        self.assertNotIn('enable_search: "0"', js)

        self.assertFalse(parse_explicit_bool("0", "enable_search"))
        self.assertFalse(parse_explicit_bool("false", "enable_search"))
        self.assertFalse(parse_explicit_bool(False, "enable_search"))
        self.assertTrue(parse_explicit_bool("1", "enable_search"))
        self.assertTrue(parse_explicit_bool("true", "enable_search"))
        with self.assertRaises(ValueError):
            parse_explicit_bool("maybe", "enable_search")

        # Queue with "0", "false", False, or omitted must NOT enable googleSearch
        for raw_val in ("0", "false", False, None):
            params = {
                "model_name": GEMINI_3_1_FLASH_IMAGE_MODEL, "image_size": "1K", "aspect_ratio": "1:1",
            }
            if raw_val is not None:
                params["enable_search"] = raw_val
            res = self.client.post("/api/queue/groups", json={
                "queue_mode": "repeat", "prompt": "Desert oasis", "count": 1, "params": params,
            })
            self.assertEqual(res.status_code, 200, res.text)
            gid = res.json()["groups"][-1]["id"]
            grp = self.studio.queue.get_group(gid)
            self.assertFalse(grp["base_params"].enable_search)
            req = google_batch_request(grp["items"][0]["params"], [])
            self.assertNotIn("tools", req["generationConfig"])

        # Explicit true enables googleSearch
        res_on = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Today weather", "count": 1,
            "params": {
                "model_name": GEMINI_3_1_FLASH_IMAGE_MODEL, "image_size": "1K", "aspect_ratio": "1:1",
                "enable_search": True,
            },
        })
        self.assertEqual(res_on.status_code, 200, res_on.text)
        grp_on = self.studio.queue.get_group(res_on.json()["groups"][-1]["id"])
        self.assertTrue(grp_on["base_params"].enable_search)
        req_on = google_batch_request(grp_on["items"][0]["params"], [])
        self.assertEqual(req_on["generationConfig"].get("tools"), [{"googleSearch": {}}])

        # Unknown string rejected with 422
        bad = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Bad bool", "count": 1,
            "params": {
                "model_name": GEMINI_3_1_FLASH_IMAGE_MODEL, "image_size": "1K", "aspect_ratio": "1:1",
                "enable_search": "definitely-not-bool",
            },
        })
        self.assertEqual(bad.status_code, 422)
        self.assertIn("enable_search", bad.text)

    # ---- R5-03: NB3 custom pixel size preserved -----------------------------
    def test_r5_03_nb3_custom_size_preserved_and_rejected_when_unsupported(self):
        params = GenerationParams(
            prompt="Custom canvas",
            model_name=NANO_BANANA_3_MODEL,
            nano_banana_task="GENERATE",
            image_size="1536×1024",
            aspect_ratio="自动（根据参考图）",
        )
        save_last_params(params)
        loaded = load_last_params()
        self.assertEqual(loaded.image_size, "1536x1024")

        # Queue accepts 1536x1024 for NB3 GENERATE
        ok = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Custom canvas", "count": 1,
            "params": {
                "model_name": NANO_BANANA_3_MODEL, "nano_banana_task": "GENERATE",
                "image_size": "1536×1024", "aspect_ratio": "16:9",
            },
        })
        self.assertEqual(ok.status_code, 200, ok.text)
        self.assertEqual(ok.json()["groups"][0]["image_size"], "1536x1024")

        # Rejected for NB3 UPSCALE, SVG_LAYERING, and OpenAI
        for bad_params in (
            {"model_name": NANO_BANANA_3_MODEL, "nano_banana_task": "UPSCALE", "image_size": "1536x1024", "aspect_ratio": "16:9"},
            {"model_name": NANO_BANANA_3_MODEL, "nano_banana_task": "SVG_LAYERING", "image_size": "1536x1024", "aspect_ratio": "16:9"},
            {"model_name": "gpt-image-2.6-sunburst", "image_size": "1536x1024", "aspect_ratio": "16:9"},
        ):
            res = self.client.post("/api/queue/groups", json={
                "queue_mode": "repeat", "prompt": "Reject custom", "count": 1, "params": bad_params,
            })
            self.assertEqual(res.status_code, 422, f"Expected 422 for {bad_params}: {res.text}")
            self.assertIn("image_size", res.text)

    # ---- R5-04: Concurrent completion writeback idempotency -----------------
    def test_r5_04_concurrent_sync_pending_writes_turn_once_without_race(self):
        sess = self.studio.new_session()
        sid = sess["id"]
        out_dir = self.root / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_img = out_dir / "conc_out.png"
        out_img.write_bytes(_png_bytes((90, 180, 90)))

        params = GenerationParams(prompt="Concurrent fox", model_name=NANO_BANANA_3_MODEL, image_size="2K")
        job = self.studio.runtime.store.create(
            "Google", "background", NANO_BANANA_3_MODEL,
            {"prompt": "Concurrent fox", "params": params.public_dict()},
            status="completed", remote_id="v1_conc_1", job_id="concjob123456",
        )
        self.studio.runtime.store.update(
            job["id"], remote_status="completed", result_json=[str(out_img)], text_output="Done concurrently",
        )
        self.studio.register_pending(sid, job, params, [])

        barrier = threading.Barrier(2)
        errors: list[Exception] = []

        def worker(use_terminal_hook: bool) -> None:
            try:
                barrier.wait(timeout=5)
                if use_terminal_hook:
                    self.studio._on_job_terminal(job["id"])
                else:
                    self.studio.sync_pending(sid)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=worker, args=(True,))
        t2 = threading.Thread(target=worker, args=(False,))
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        self.assertEqual(errors, [])
        current = self.studio.session(sid, create=False)
        self.assertEqual(len(current["messages"]), 2)
        self.assertEqual(current["messages"][1]["images"], [str(out_img)])
        self.assertEqual(current["markdown"].count("## Turn @"), 1)

        meta = json.loads((self.root / "exports" / sid / "session.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["pending"], {})
        self.assertIn(job["id"], meta["finalized_jobs"])
        self.assertEqual(len(meta["raw"]), 2)

        # Reload WebStudio from disk and re-sync: still idempotent
        self.studio.close()
        reloaded = WebStudio()
        try:
            reloaded.sync_pending(sid)
            after = reloaded.session(sid, create=False)
            self.assertEqual(len(after["messages"]), 2)
            self.assertEqual(after["markdown"].count("## Turn @"), 1)
        finally:
            reloaded.close()

    # ---- R5-05: Single corrupt image fails per-item, no duplicate good files -
    def test_r5_05_openai_and_google_batch_corrupt_item_is_partial_without_duplicate_good_files(self):
        # 1) OpenAI Batch: item 0 valid PNG, item 1 invalid base64
        oa_job = self.studio.runtime.store.create(
            "OpenAI", "batch", "gpt-image-2.6-sunburst",
            {
                "prompt": "Batch corrupt test",
                "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K"},
                "items": [
                    {"id": "0", "prompt": "Good item", "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K"}},
                    {"id": "1", "prompt": "Bad item", "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K"}},
                ],
            },
            status="running", remote_id="batch_corrupt_1", job_id="oacorrupt0001",
        )
        oa_job_id = oa_job["id"]
        oa_lines = "\n".join([
            json.dumps({"custom_id": "studio-0", "response": {"status_code": 200, "body": {"data": [{"b64_json": _png_b64((10, 200, 10))}]}}}),
            json.dumps({"custom_id": "studio-1", "response": {"status_code": 200, "body": {"data": [{"b64_json": "!!!NOT_VALID_BASE64!!!"}]}}}),
        ]).encode("utf-8")

        job = self.studio.runtime.store.get(oa_job_id)
        self.studio.runtime._finalize_openai_batch(
            job, oa_lines, {"status": "completed", "output_file_id": "file_out_1"}
        )
        after1 = self.studio.runtime.store.get(oa_job_id)
        self.assertEqual(after1["status"], "partial")
        self.assertEqual(len(after1["result_json"]), 1)
        self.assertEqual(after1["summary_json"]["succeeded"], 1)
        self.assertEqual(after1["summary_json"]["failed"], 1)
        first_path = after1["result_json"][0]
        self.assertTrue(Path(first_path).is_file())
        mtime_before = Path(first_path).stat().st_mtime_ns
        # Re-finalizing must NOT create a second copy of item 0
        self.studio.runtime._finalize_openai_batch(
            after1, oa_lines, {"status": "completed", "output_file_id": "file_out_1"}
        )
        after2 = self.studio.runtime.store.get(oa_job_id)
        self.assertEqual(after2["result_json"], [first_path])
        self.assertEqual(Path(first_path).stat().st_mtime_ns, mtime_before)
        oa_files = list((self.root / "outputs").glob(f"gpt-image-2.6-sunburst_{oa_job_id[:8]}*.png"))
        self.assertEqual(len(oa_files), 1)

        # 2) Google Batch: item 0 valid PNG, item 1 corrupt image bytes (valid base64, invalid PNG)
        gg_job = self.studio.runtime.store.create(
            "Google", "batch", NANO_BANANA_3_MODEL,
            {
                "prompt": "Google corrupt test",
                "params": {"model_name": NANO_BANANA_3_MODEL, "image_size": "2K"},
                "items": [
                    {"id": "0", "prompt": "Good google", "params": {"model_name": NANO_BANANA_3_MODEL, "image_size": "2K"}},
                    {"id": "1", "prompt": "Corrupt google", "params": {"model_name": NANO_BANANA_3_MODEL, "image_size": "2K"}},
                ],
            },
            status="running", remote_id="batches/gg-corrupt", job_id="ggcorrupt0002",
        )
        gg_job_id = gg_job["id"]
        gg_data = {
            "done": True,
            "metadata": {"state": "BATCH_STATE_SUCCEEDED"},
            "response": {
                "inlinedResponses": {
                    "inlinedResponses": [
                        {"metadata": {"key": "0"}, "response": {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": _png_b64((20, 40, 220))}}]}}]}},
                        {"metadata": {"key": "1"}, "response": {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": base64.b64encode(b"corrupt-png-bytes").decode("ascii")}}]}}]}},
                    ]
                }
            },
        }
        job_g = self.studio.runtime.store.get(gg_job_id)
        self.studio.runtime._finalize_google_batch(job_g, gg_data)
        g_after1 = self.studio.runtime.store.get(gg_job_id)
        self.assertEqual(g_after1["status"], "partial")
        self.assertEqual(len(g_after1["result_json"]), 1)
        self.assertEqual(g_after1["summary_json"]["succeeded"], 1)
        self.assertEqual(g_after1["summary_json"]["failed"], 1)
        self.studio.runtime._finalize_google_batch(g_after1, gg_data)
        g_after2 = self.studio.runtime.store.get(gg_job_id)
        self.assertEqual(g_after2["result_json"], g_after1["result_json"])
        gg_files = list((self.root / "outputs").glob(f"{NANO_BANANA_3_MODEL}_{gg_job_id[:8]}*.png"))
        self.assertEqual(len(gg_files), 1)

    # ---- R5-06: Manual query local integrity & explicit refetch_missing -----
    def test_r5_06_manual_query_detects_missing_local_files_and_refetches_only_missing(self):
        job = self.studio.runtime.store.create(
            "OpenAI", "batch", "gpt-image-2.6-sunburst",
            {
                "prompt": "Integrity test",
                "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K"},
                "items": [
                    {"id": "0", "prompt": "One", "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K"}},
                    {"id": "1", "prompt": "Two", "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K"}},
                ],
            },
            status="running", remote_id="batch_integ_1", job_id="integrity0001",
        )
        job_id = job["id"]
        oa_lines = "\n".join([
            json.dumps({"custom_id": "studio-0", "response": {"status_code": 200, "body": {"data": [{"b64_json": _png_b64((100, 10, 10))}]}}}),
            json.dumps({"custom_id": "studio-1", "response": {"status_code": 200, "body": {"data": [{"b64_json": _png_b64((10, 10, 100))}]}}}),
        ]).encode("utf-8")

        self.studio.runtime._finalize_openai_batch(
            self.studio.runtime.store.get(job_id), oa_lines,
            {"status": "completed", "output_file_id": "file_out_integ"},
        )

        completed = self.studio.runtime.store.get(job_id)
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(len(completed["result_json"]), 2)
        p0, p1 = Path(completed["result_json"][0]), Path(completed["result_json"][1])
        self.assertTrue(p0.is_file() and p1.is_file())
        p0_mtime = p0.stat().st_mtime_ns

        # 1) All intact -> query does NOT hit network or start thread
        with patch.object(self.studio.runtime, "_start") as sp:
            res = self.client.post("/api/tasks/query", json={
                "provider": "OpenAI", "mode": "batch", "remote_id": "batch_integ_1",
                "openai_key": "fake-oa-key",
            })
            self.assertEqual(res.status_code, 200)
            self.assertEqual(sp.call_count, 0)
            self.assertEqual(res.json()["job"]["local_missing_count"], 0)

        # 2) Delete p1 locally -> query with refetch_missing=False reports missing without downloading
        p1.unlink()
        integ = inspect_local_results(self.studio.runtime.store.get(job_id))
        self.assertEqual(integ["present_count"], 1)
        self.assertEqual(integ["missing_count"], 1)

        with patch.object(self.studio.runtime, "_start") as sp:
            res_warn = self.client.post("/api/tasks/query", json={
                "provider": "OpenAI", "mode": "batch", "remote_id": "batch_integ_1",
                "openai_key": "fake-oa-key", "refetch_missing": False,
            })
            self.assertEqual(res_warn.status_code, 200)
            self.assertEqual(sp.call_count, 0)
            self.assertIn("缺失 1", res_warn.json()["message"])
            self.assertEqual(res_warn.json()["job"]["local_missing_count"], 1)

        # 3) Explicit refetch_missing=True restores p1 while reusing intact p0 (same mtime, zero duplicates)
        def _fake_poll(jid: str, key: str) -> None:
            self.studio.runtime._finalize_openai_batch(
                self.studio.runtime.store.get(jid), oa_lines,
                {"status": "completed", "output_file_id": "file_out_integ"},
            )

        with patch.object(self.studio.runtime.store, "create") as create_mock, \
             patch.object(self.studio.runtime, "_start", side_effect=_fake_poll) as start_mock:
            res_fix = self.client.post("/api/tasks/query", json={
                "provider": "OpenAI", "mode": "batch", "remote_id": "batch_integ_1",
                "openai_key": "fake-oa-key", "refetch_missing": True,
            })
            self.assertEqual(res_fix.status_code, 200, res_fix.text)
            self.assertEqual(create_mock.call_count, 0)
            self.assertEqual(start_mock.call_count, 1)

        self.assertTrue(p0.is_file() and p1.is_file())
        self.assertEqual(p0.stat().st_mtime_ns, p0_mtime)
        all_files = list((self.root / "outputs").glob(f"gpt-image-2.6-sunburst_{job_id[:8]}*.png"))
        self.assertEqual(len(all_files), 2)

    # ---- R5-07: Empty/null sampling params return 422 instead of 500 --------
    def test_r5_07_empty_or_null_numeric_params_return_422_with_field_name(self):
        sess = self.studio.new_session()
        base_params = {"model_name": GEMINI_3_1_FLASH_IMAGE_MODEL, "image_size": "1K", "aspect_ratio": "1:1"}
        bad_cases = [
            ("temperature", None),
            ("temperature", ""),
            ("temperature", "   "),
            ("top_p", None),
            ("top_p", ""),
            ("top_k", None),
            ("top_k", ""),
            ("max_output_tokens", None),
            ("max_output_tokens", ""),
        ]
        for field, bad_val in bad_cases:
            with self.subTest(field=field, bad_val=bad_val):
                p = {**base_params, field: bad_val}
                r_gen = self.client.post("/api/generate", json={
                    "prompt": "Test", "params": p, "session_id": sess["id"],
                })
                self.assertEqual(r_gen.status_code, 422, f"/api/generate {field}={bad_val!r}: {r_gen.text}")
                self.assertIn(field, r_gen.text)

                r_bg = self.client.post("/api/tasks/background", json={
                    "prompt": "Test", "params": p,
                })
                self.assertEqual(r_bg.status_code, 422, f"/api/tasks/background {field}={bad_val!r}: {r_bg.text}")
                self.assertIn(field, r_bg.text)

                r_q = self.client.post("/api/queue/groups", json={
                    "queue_mode": "repeat", "prompt": "Test", "count": 1, "params": p,
                })
                self.assertEqual(r_q.status_code, 422, f"/api/queue/groups {field}={bad_val!r}: {r_q.text}")
                self.assertIn(field, r_q.text)

        # Omitting sampling fields still succeeds with defaults
        r_ok = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat", "prompt": "Defaults OK", "count": 1, "params": base_params,
        })
        self.assertEqual(r_ok.status_code, 200, r_ok.text)


if __name__ == "__main__":
    unittest.main()
