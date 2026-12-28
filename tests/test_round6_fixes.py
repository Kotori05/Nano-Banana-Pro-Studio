"""Round 6 regression tests: R6-01 through R6-11."""
from __future__ import annotations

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
from nbp.export import log_turn_to_md
from nbp.params import GenerationParams, load_last_params
from nbp.png_marker import read_header
from nbp.png_metadata import InvalidImageDataError, save_generated_image, save_png_with_parameters
from nbp.task_runtime import _save_images_checked
from nbp.web_app import WebStudio, create_web_app


def _png_bytes(color: tuple[int, int, int] = (30, 140, 210), size: tuple[int, int] = (24, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _truncated_png_bytes() -> bytes:
    """Valid PNG signature + valid IHDR chunk, truncated mid-IDAT (no IEND)."""
    raw = _png_bytes((200, 40, 40), (32, 32))
    # Keep signature (8) + IHDR (25) + partial IDAT header/payload, drop the rest
    return raw[:45]


def _png_b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


class Round6FixesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.old_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.old_cwd)
        self.env = patch.dict(os.environ, {
            "BANANA_STUDIO_STATE_DIR": str(self.root / "state"),
            "OPENAI_API_KEY": "",
            "GEMINI_API_KEY": "",
            "GOOGLE_API_KEY": "",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        self.studio = WebStudio()
        self.addCleanup(self.studio.close)
        self.app = create_web_app(self.studio)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    # --- R6-01: Truncated PNG does not cause infinite Batch polling + *_original reuse ---

    def test_r6_01_truncated_png_raises_invalid_image_data_not_io_error(self) -> None:
        params = GenerationParams(prompt="trunc", model_name="gpt-image-2.6-sunburst")
        with self.assertRaises(InvalidImageDataError):
            save_generated_image(
                _truncated_png_bytes(),
                self.root / "outputs" / "trunc.png",
                params,
                api="batch",
                response_mime="image/png",
            )

    def test_r6_01_truncated_png_in_openai_and_google_batch_finishes_partial_and_reuses_original(self) -> None:
        good_b64 = _png_b64(_png_bytes((10, 180, 90)))
        trunc_b64 = _png_b64(_truncated_png_bytes())

        # 1) Direct _save_images_checked with 1 good + 1 truncated -> returns 1 path + 1 error, no OSError
        params = GenerationParams(prompt="mix", model_name="gpt-image-2.6-sunburst")
        paths, errors = _save_images_checked(
            [{"data": good_b64, "mime_type": "image/png"}, {"data": trunc_b64, "mime_type": "image/png"}],
            params, "jobr601a", "batch", item_key="0",
        )
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("损坏或截断", errors[0])
        self.assertTrue(Path(paths[0]).is_file())

        # 2) *_original.png reuse: if an earlier recovery saved *_original.png, a second pass reuses it cleanly
        orig_target = Path("outputs") / "gpt-image-2.6-sunburst_jobr601b_0_01_original.png"
        orig_target.parent.mkdir(parents=True, exist_ok=True)
        orig_target.write_bytes(_png_bytes((90, 90, 220)))
        reused_paths, reused_errors = _save_images_checked(
            [{"data": good_b64, "mime_type": "image/png"}],
            params, "jobr601b", "batch", item_key="0",
        )
        self.assertEqual(reused_errors, [])
        self.assertEqual(len(reused_paths), 1)
        self.assertTrue(reused_paths[0].endswith("_original.png"))
        self.assertFalse((Path("outputs") / "gpt-image-2.6-sunburst_jobr601b_0_01.png").exists())

        # 3) Genuine disk IO OSError still propagates (is NOT swallowed as item data error)
        with patch("nbp.png_metadata._publish", side_effect=OSError("disk full")), \
             patch("nbp.png_metadata.os.link", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                _save_images_checked(
                    [{"data": good_b64, "mime_type": "image/png"}],
                    params, "jobr601io", "batch", item_key="0",
                )

        # 4) End-to-end Google Batch finalization: 1 good + 1 truncated -> partial, 1 file, idempotent re-finalize
        req = {
            "version": 1,
            "items": [
                {"id": "0", "params": GenerationParams(prompt="good", model_name=NANO_BANANA_3_MODEL).public_dict()},
                {"id": "1", "params": GenerationParams(prompt="bad", model_name=NANO_BANANA_3_MODEL).public_dict()},
            ],
            "references": [],
            "mode": "batch",
            "provider": "Google",
        }
        job = self.studio.runtime.store.create("Google", "batch", NANO_BANANA_3_MODEL, req, remote_id="batches/r6_01_g")
        payload = {
            "done": True,
            "metadata": {"state": "BATCH_STATE_SUCCEEDED", "batchStats": {"requestCount": 2}},
            "response": {
                "inlinedResponses": {
                    "inlinedResponses": [
                        {"metadata": {"key": "0"}, "response": {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": good_b64}}]}}]}},
                        {"metadata": {"key": "1"}, "response": {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": trunc_b64}}]}}]}},
                    ]
                }
            },
        }
        self.studio.runtime._finalize_google_batch(job, payload)
        finished = self.studio.runtime.store.get(job["id"])
        self.assertEqual(finished["status"], "partial")
        self.assertEqual(len(finished["result_json"]), 1)
        self.assertEqual(finished["summary_json"]["succeeded"], 1)
        self.assertEqual(finished["summary_json"]["failed"], 1)
        self.assertEqual(finished["summary_json"]["missing"], 0)
        self.assertIn("损坏或截断", finished["error"])

        # Re-finalizing after restart does not create new files
        before_files = sorted(p.name for p in (self.root / "outputs").glob(f"*{job['id'][:8]}*"))
        self.studio.runtime._finalize_google_batch(finished, payload)
        after_files = sorted(p.name for p in (self.root / "outputs").glob(f"*{job['id'][:8]}*"))
        self.assertEqual(before_files, after_files)

        # 5) End-to-end OpenAI Batch finalization: 1 good + 1 truncated -> partial, 1 file
        oa_req = {
            "version": 1,
            "items": [
                {"id": "0", "params": GenerationParams(prompt="good", model_name="gpt-image-2.6-sunburst").public_dict()},
                {"id": "1", "params": GenerationParams(prompt="bad", model_name="gpt-image-2.6-sunburst").public_dict()},
            ],
            "references": [],
            "mode": "batch",
            "provider": "OpenAI",
        }
        oa_job = self.studio.runtime.store.create("OpenAI", "batch", "gpt-image-2.6-sunburst", oa_req, remote_id="batch_r6_01_oa")
        jsonl = "\n".join([
            json.dumps({"custom_id": "studio-0", "response": {"status_code": 200, "body": {"data": [{"b64_json": good_b64}]}}}),
            json.dumps({"custom_id": "studio-1", "response": {"status_code": 200, "body": {"data": [{"b64_json": trunc_b64}]}}}),
        ]).encode("utf-8")
        self.studio.runtime._finalize_openai_batch(
            oa_job,
            jsonl,
            {"status": "completed", "request_counts": {"total": 2, "completed": 2, "failed": 0}},
            b"",
        )
        oa_fin = self.studio.runtime.store.get(oa_job["id"])
        self.assertEqual(oa_fin["status"], "partial")
        self.assertEqual(len(oa_fin["result_json"]), 1)
        self.assertEqual(oa_fin["summary_json"]["succeeded"], 1)
        self.assertEqual(oa_fin["summary_json"]["failed"], 1)

    # --- R6-02: Repeat-draw Batch preserves repeat mode in last_params.json ---

    def test_r6_02_repeat_batch_vs_prompts_batch_last_params_metadata(self) -> None:
        # 1) Save repeat-draw group with count=3 and strategy="随机种子扰动"
        res_rep = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat",
            "prompt": "A quiet forest shrine at dusk",
            "count": 3,
            "strategy": "随机种子扰动",
            "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "2K", "aspect_ratio": "16:9"},
            "param_arrays": {},
            "images": [],
        })
        self.assertEqual(res_rep.status_code, 200, res_rep.text)
        rep_id = res_rep.json()["groups"][0]["id"]

        with patch.object(self.studio.runtime, "_start"):
            sub_rep = self.client.post(f"/api/queue/{rep_id}/batch", json={"openai_key": "sk-test-r602"})
        self.assertEqual(sub_rep.status_code, 200, sub_rep.text)

        last_rep = load_last_params()
        self.assertEqual(last_rep.prompt, "A quiet forest shrine at dusk")
        self.assertEqual(last_rep.extra.get("queue_mode"), "repeat")
        self.assertEqual(last_rep.extra.get("batch_count"), 3)
        self.assertEqual(last_rep.extra.get("strategy"), "随机种子扰动")
        self.assertEqual(last_rep.extra.get("batch_prompts"), [])

        # 2) Save 3-line prompts package group and submit as Batch
        res_pkg = self.client.post("/api/queue/groups", json={
            "queue_mode": "prompts",
            "prompts": "Line one\nLine two\nLine three",
            "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K", "aspect_ratio": "1:1"},
            "param_arrays": {},
            "images": [],
        })
        self.assertEqual(res_pkg.status_code, 200, res_pkg.text)
        pkg_id = [g["id"] for g in res_pkg.json()["groups"] if g["id"] != rep_id][0]

        with patch.object(self.studio.runtime, "_start"):
            sub_pkg = self.client.post(f"/api/queue/{pkg_id}/batch", json={"openai_key": "sk-test-r602"})
        self.assertEqual(sub_pkg.status_code, 200, sub_pkg.text)

        last_pkg = load_last_params()
        self.assertEqual(last_pkg.extra.get("queue_mode"), "prompts")
        self.assertEqual(last_pkg.extra.get("batch_count"), 3)
        self.assertEqual(last_pkg.extra.get("batch_prompts"), ["Line one", "Line two", "Line three"])

    # --- R6-04: read_header retries transient PermissionError on Windows ---

    def test_r6_04_read_header_retries_windows_permission_error(self) -> None:
        png_path = self.root / "probe.png"
        params = GenerationParams(prompt="marker", model_name=NANO_BANANA_3_MODEL)
        save_generated_image(_png_bytes(), png_path, params, api="test", response_mime="image/png")

        real_open = os.open
        calls = {"n": 0}

        def flaky_open(path, flags, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise PermissionError("sharing violation")
            return real_open(path, flags, *args, **kwargs)

        with patch("nbp.png_marker.os.name", "nt"), \
             patch("nbp.png_marker.os.open", side_effect=flaky_open), \
             patch("nbp.png_marker.time.sleep"):
            state = read_header(png_path)
        self.assertEqual(state, "pending")
        self.assertEqual(calls["n"], 3)

    # --- R6-05: /api/tasks/query parses refetch_missing with strict bool ---

    def test_r6_05_tasks_query_refetch_missing_strict_bool(self) -> None:
        # Unknown string rejected with 422
        bad = self.client.post("/api/tasks/query", json={
            "provider": "OpenAI",
            "mode": "batch",
            "remote_id": "batch_strict_1",
            "refetch_missing": "maybe",
        })
        self.assertEqual(bad.status_code, 422)
        self.assertIn("refetch_missing", bad.text)

        # String "false" / "0" parsed as False (must NOT trigger refetch when a file is missing)
        out_img = self.root / "outputs" / "gone.png"
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_img.write_bytes(_png_bytes())
        job = self.studio.runtime.store.create("OpenAI", "batch", "gpt-image-2.6-sunburst",
                                               {"version": 1, "items": [], "references": []},
                                               remote_id="batch_strict_2")
        self.studio.runtime.store.finish(job["id"], "completed", result=[str(out_img)], remote_status="completed")
        out_img.unlink()

        for falsy in ("false", "0", False):
            with patch.object(self.studio.runtime, "_start") as sp:
                res = self.client.post("/api/tasks/query", json={
                    "provider": "OpenAI",
                    "mode": "batch",
                    "remote_id": "batch_strict_2",
                    "openai_key": "sk-test",
                    "refetch_missing": falsy,
                })
                self.assertEqual(res.status_code, 200, res.text)
                self.assertEqual(sp.call_count, 0, f"falsy={falsy!r} unexpectedly triggered refetch")

    # --- R6-06: _save_meta calls os.fsync + chat.md deduplicates by job_id across crash ---

    def test_r6_06_save_meta_fsync_and_crash_safe_chat_md_dedup(self) -> None:
        sid = self.client.post("/api/sessions").json()["id"]
        fsync_calls: list[int] = []
        real_fsync = os.fsync

        def spy_fsync(fd: int) -> None:
            fsync_calls.append(fd)
            real_fsync(fd)

        with patch("nbp.web_app.os.fsync", side_effect=spy_fsync):
            self.studio._save_meta(sid)
        self.assertGreaterEqual(len(fsync_calls), 1)

        # Simulate crash between log_turn_to_md and _save_meta:
        # Turn already written to chat.md with <!-- job:... -->, but session.json still has pending job.
        img_path = self.root / "outputs" / "bg_done.png"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(_png_bytes())
        params = GenerationParams(prompt="Crash test", model_name=NANO_BANANA_3_MODEL)
        job = self.studio.runtime.store.create("Google", "background", NANO_BANANA_3_MODEL,
                                               {"version": 1, "items": [{"id": "0", "params": params.public_dict()}], "references": []},
                                               remote_id="v1_crash_1")
        self.studio.register_pending(sid, job, params, [])
        self.studio.runtime.store.finish(job["id"], "completed", result=[str(img_path)], remote_status="completed")

        # Pre-write the turn as if process crashed right after log_turn_to_md before _save_meta
        session_dir = str(self.root / "exports" / sid)
        log_turn_to_md(session_dir, params.prompt, [], "Image generated.", [str(img_path)], params, job_id=job["id"])
        self.studio.sync_pending(sid)

        md_text = (Path(session_dir) / "chat.md").read_text(encoding="utf-8")
        self.assertEqual(md_text.count("## Turn @"), 1)
        self.assertEqual(md_text.count(f"<!-- job:{job['id']} -->"), 1)

    # --- R6-07: queue_payload exposes numeric batch_next_check_at ---

    def test_r6_07_queue_payload_numeric_next_check_at(self) -> None:
        res = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat",
            "prompt": "Countdown test",
            "count": 1,
            "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K", "aspect_ratio": "1:1"},
            "param_arrays": {},
            "images": [],
        })
        gid = res.json()["groups"][0]["id"]
        job = self.studio.runtime.store.create("OpenAI", "batch", "gpt-image-2.6-sunburst",
                                               {"version": 1, "items": [], "references": []},
                                               remote_id="batch_r607")
        future_ts = time.time() + 45.0
        self.studio.runtime.store.update(job["id"], status="running", remote_status="in_progress",
                                         poll_attempts=2, next_check_at=future_ts)
        self.studio.queue.mark_batch_submitted(gid, job["id"])

        q = self.client.get("/api/queue").json()["groups"][0]
        self.assertIsInstance(q["batch_next_check_at"], (int, float))
        self.assertGreater(q["batch_next_check_at"], time.time())
        self.assertEqual(q["batch_poll_attempts"], 2)

    # --- R6-11: partial fallback without semicolons, bounded finalized_jobs, png_read filename fallback ---

    def test_r6_11_partial_structured_count_bounded_finalized_and_png_ref_fallback(self) -> None:
        # 1) sync_batch_jobs partial without summary["items"] does NOT split error by ";"
        res = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat",
            "prompt": "Semicolon test",
            "count": 2,
            "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K", "aspect_ratio": "1:1"},
            "param_arrays": {},
            "images": [],
        })
        gid = res.json()["groups"][0]["id"]
        good_file = self.root / "outputs" / "partial_one.png"
        good_file.parent.mkdir(parents=True, exist_ok=True)
        good_file.write_bytes(_png_bytes())
        job = self.studio.runtime.store.create("OpenAI", "batch", "gpt-image-2.6-sunburst",
                                               {"version": 1, "items": [], "references": []},
                                               remote_id="batch_semi")
        # Error text intentionally contains 4 semicolons, while only 1 of 2 failed
        self.studio.runtime.store.finish(
            job["id"], "partial", result=[str(good_file)],
            error="item 1 failed: err A; detail B; code C; hint D",
            remote_status="completed",
        )
        self.studio.queue.mark_batch_submitted(gid, job["id"])
        self.studio.queue.sync_batch_jobs(self.studio.runtime.store)
        grp = self.studio.queue.get_group(gid)
        self.assertEqual(grp["succeeded_count"], 1)
        self.assertEqual(grp["failed_count"], 1)
        self.assertEqual(grp["done_count"], 2)

        # 2) finalized_jobs pruning keeps <= 200 historical IDs plus any still referenced
        sid = self.client.post("/api/sessions").json()["id"]
        meta = self.studio._meta(sid)
        meta["finalized_jobs"] = [f"old_{i}" for i in range(250)]
        meta["pending"]["old_5"] = {"prompt": "dup", "params": {}, "images": []}
        self.studio.sync_pending(sid)
        meta_after = self.studio._meta(sid)
        self.assertLessEqual(len(meta_after["finalized_jobs"]), 200)
        self.assertNotIn("old_5", meta_after["pending"])

        # 3) /api/png/read falls back to uploads/ filename match with matched_by_name=True
        up_file = self.root / "uploads" / "abcdef012345_hero_ref.png"
        up_file.parent.mkdir(parents=True, exist_ok=True)
        up_file.write_bytes(_png_bytes((220, 120, 30)))

        png_out = self.root / "outputs" / "portable.png"
        params = GenerationParams(
            prompt="Portable ref test",
            model_name=NANO_BANANA_3_MODEL,
            extra={"user_images": ["D:/OtherMachine/Studio/uploads/999999999999_hero_ref.png", "D:/OtherMachine/missing.png"]},
        )
        save_png_with_parameters(_png_bytes(), png_out, params)

        read_res = self.client.post("/api/png/read", json={"path": "outputs/portable.png"})
        self.assertEqual(read_res.status_code, 200, read_res.text)
        body = read_res.json()
        self.assertEqual(len(body["references"]), 1)
        self.assertTrue(body["references"][0]["matched_by_name"])
        self.assertEqual(body["references"][0]["path"], "uploads/abcdef012345_hero_ref.png")
        self.assertEqual(body["missing_references"], ["missing.png"])


if __name__ == "__main__":
    unittest.main()
