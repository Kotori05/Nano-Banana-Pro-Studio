"""Round 7 regression tests: R7-01 through R7-06."""
from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from nbp.config import NANO_BANANA_3_MODEL
from nbp.export import log_turn_to_md
from nbp.params import GenerationParams, load_last_params
from nbp.png_marker import read_header
from nbp.png_metadata import save_generated_image, save_png_with_parameters
from nbp.web_app import WebStudio, create_web_app
from plugins.png_plugin.catalog import Catalog, _eligible


def _png_bytes(color: tuple[int, int, int] = (30, 140, 210), size: tuple[int, int] = (24, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _png_b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


class Round7FixesTests(unittest.TestCase):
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

    def _wait_group_done(self, gid: str, timeout: float = 15.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            grp = self.studio.queue.get_group(gid)
            if grp and grp["status"] in {"completed", "partial", "failed", "canceled", "skipped"}:
                return grp
            time.sleep(0.05)
        raise AssertionError(f"Queue group {gid} did not finish within {timeout}s")

    # --- R7-01: Normal queue saves clean group-level last_params (no perturbed prompt) ---

    def test_r7_01_normal_queue_random_seed_style_and_prompts_last_params(self) -> None:
        img_b64 = _png_b64(_png_bytes((50, 160, 90)))

        # 1) OpenAI repeat x3 with "随机种子扰动" through real call_openai_images (mocked requests.post)
        fake_resp = MagicMock()
        fake_resp.ok = True
        fake_resp.status_code = 200
        fake_resp.json.return_value = {"data": [{"b64_json": img_b64}]}

        r1 = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat",
            "prompt": "Quiet autumn shrine",
            "count": 3,
            "strategy": "随机种子扰动",
            "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K", "aspect_ratio": "1:1"},
            "param_arrays": {},
            "images": [],
        })
        self.assertEqual(r1.status_code, 200, r1.text)
        gid1 = r1.json()["groups"][0]["id"]

        with patch("nbp.openai_images.requests.post", return_value=fake_resp):
            act1 = self.client.post(f"/api/queue/{gid1}/action", json={"action": "resume", "openai_key": "sk-test-r7"})
            self.assertEqual(act1.status_code, 200, act1.text)
            grp1 = self._wait_group_done(gid1)
        self.assertEqual(grp1["status"], "completed")

        lp1 = load_last_params()
        self.assertEqual(lp1.prompt, "Quiet autumn shrine")
        self.assertNotIn("Random Seed", lp1.prompt)
        self.assertEqual(lp1.extra.get("queue_mode"), "repeat")
        self.assertEqual(lp1.extra.get("batch_count"), 3)
        self.assertEqual(lp1.extra.get("strategy"), "随机种子扰动")
        self.assertEqual(lp1.extra.get("batch_prompts"), [])

        # 2) OpenAI repeat x3 with "风格轮换" -> no style suffix (", Watercolor", etc.)
        r2 = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat",
            "prompt": "Lantern by the river",
            "count": 3,
            "strategy": "风格轮换",
            "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K", "aspect_ratio": "1:1"},
            "param_arrays": {},
            "images": [],
        })
        self.assertEqual(r2.status_code, 200, r2.text)
        gid2 = [g["id"] for g in r2.json()["groups"] if g["id"] != gid1][0]

        with patch("nbp.openai_images.requests.post", return_value=fake_resp):
            act2 = self.client.post(f"/api/queue/{gid2}/action", json={"action": "resume", "openai_key": "sk-test-r7"})
            self.assertEqual(act2.status_code, 200, act2.text)
            grp2 = self._wait_group_done(gid2)
        self.assertEqual(grp2["status"], "completed")

        lp2 = load_last_params()
        self.assertEqual(lp2.prompt, "Lantern by the river")
        self.assertNotIn("Watercolor", lp2.prompt)
        self.assertNotIn("Oil painting", lp2.prompt)
        self.assertEqual(lp2.extra.get("queue_mode"), "repeat")
        self.assertEqual(lp2.extra.get("batch_count"), 3)
        self.assertEqual(lp2.extra.get("strategy"), "风格轮换")
        self.assertEqual(lp2.extra.get("batch_prompts"), [])

        # 3) 3-line multi-prompt package -> prompts mode with all 3 lines preserved
        r3 = self.client.post("/api/queue/groups", json={
            "queue_mode": "prompts",
            "prompts": "First scene\nSecond scene\nThird scene",
            "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K", "aspect_ratio": "1:1"},
            "param_arrays": {},
            "images": [],
        })
        self.assertEqual(r3.status_code, 200, r3.text)
        gid3 = [g["id"] for g in r3.json()["groups"] if g["id"] not in {gid1, gid2}][0]

        with patch("nbp.openai_images.requests.post", return_value=fake_resp):
            act3 = self.client.post(f"/api/queue/{gid3}/action", json={"action": "resume", "openai_key": "sk-test-r7"})
            self.assertEqual(act3.status_code, 200, act3.text)
            grp3 = self._wait_group_done(gid3)
        self.assertEqual(grp3["status"], "completed")

        lp3 = load_last_params()
        self.assertEqual(lp3.extra.get("queue_mode"), "prompts")
        self.assertEqual(lp3.extra.get("batch_count"), 3)
        self.assertEqual(lp3.extra.get("batch_prompts"), ["First scene", "Second scene", "Third scene"])

    # --- R7-02: Filename-matched refs require confirmation, list multiple candidates, verify SHA-256 ---

    def test_r7_02_png_read_requires_confirm_lists_candidates_and_verifies_hash(self) -> None:
        uploads = self.root / "uploads"
        outputs = self.root / "outputs"
        uploads.mkdir(parents=True, exist_ok=True)
        outputs.mkdir(parents=True, exist_ok=True)

        # Case A: Single unrelated file in uploads/ with same common filename image.png (no hash recorded)
        unrelated = uploads / "aaaaaaaaaaaa_image.png"
        unrelated.write_bytes(_png_bytes((200, 30, 30), (20, 20)))
        png_a = outputs / "case_a.png"
        save_png_with_parameters(
            _png_bytes(),
            png_a,
            GenerationParams(
                prompt="Case A",
                model_name=NANO_BANANA_3_MODEL,
                extra={"user_images": ["D:/OtherPC/uploads/image.png"]},
            ),
        )
        res_a = self.client.post("/api/png/read", json={"path": "outputs/case_a.png"})
        self.assertEqual(res_a.status_code, 200, res_a.text)
        refs_a = res_a.json()["references"]
        self.assertEqual(len(refs_a), 1)
        self.assertTrue(refs_a[0]["matched_by_name"])
        self.assertFalse(refs_a[0]["hash_verified"])
        self.assertTrue(refs_a[0]["requires_confirm"])
        self.assertFalse(refs_a[0]["ambiguous"])
        self.assertEqual(len(refs_a[0]["candidates"]), 1)

        # Case B: Multiple same-name candidates in uploads/ -> ambiguous=True, path="", all candidates listed
        cand2 = uploads / "bbbbbbbbbbbb_image.png"
        cand2.write_bytes(_png_bytes((30, 200, 30), (28, 28)))
        res_b = self.client.post("/api/png/read", json={"path": "outputs/case_a.png"})
        self.assertEqual(res_b.status_code, 200, res_b.text)
        refs_b = res_b.json()["references"]
        self.assertEqual(len(refs_b), 1)
        self.assertTrue(refs_b[0]["matched_by_name"])
        self.assertTrue(refs_b[0]["requires_confirm"])
        self.assertTrue(refs_b[0]["ambiguous"])
        self.assertEqual(refs_b[0]["path"], "")
        self.assertEqual(len(refs_b[0]["candidates"]), 2)
        cand_paths = {c["path"] for c in refs_b[0]["candidates"]}
        self.assertEqual(cand_paths, {"uploads/aaaaaaaaaaaa_image.png", "uploads/bbbbbbbbbbbb_image.png"})

        # Case C: PNG saved with real existing reference embeds fingerprint -> hash verifies exact match
        orig_dir = self.root / "temp_origin"
        orig_dir.mkdir(parents=True, exist_ok=True)
        orig_ref = orig_dir / "avatar.png"
        real_bytes = _png_bytes((10, 40, 250), (36, 36))
        orig_ref.write_bytes(real_bytes)
        png_c = outputs / "case_c.png"
        save_png_with_parameters(
            _png_bytes(),
            png_c,
            GenerationParams(
                prompt="Case C",
                model_name=NANO_BANANA_3_MODEL,
                extra={"user_images": [str(orig_ref)]},
            ),
        )
        # Remove original file; place one unrelated avatar.png and one byte-identical copy in uploads/
        orig_ref.unlink()
        wrong_avatar = uploads / "111111111111_avatar.png"
        wrong_avatar.write_bytes(_png_bytes((250, 250, 0), (16, 16)))
        # Case C1: only unrelated file exists -> hash_mismatch=True, requires_confirm=True
        res_c1 = self.client.post("/api/png/read", json={"path": "outputs/case_c.png"})
        self.assertEqual(res_c1.status_code, 200, res_c1.text)
        refs_c1 = res_c1.json()["references"]
        self.assertEqual(len(refs_c1), 1)
        self.assertFalse(refs_c1[0]["hash_verified"])
        self.assertTrue(refs_c1[0]["hash_mismatch"])
        self.assertTrue(refs_c1[0]["requires_confirm"])

        # Case C2: exact byte-identical copy also present -> hash_verified=True, auto-selected
        good_avatar = uploads / "222222222222_avatar.png"
        good_avatar.write_bytes(real_bytes)
        res_c2 = self.client.post("/api/png/read", json={"path": "outputs/case_c.png"})
        self.assertEqual(res_c2.status_code, 200, res_c2.text)
        refs_c2 = res_c2.json()["references"]
        self.assertEqual(len(refs_c2), 1)
        self.assertTrue(refs_c2[0]["hash_verified"])
        self.assertFalse(refs_c2[0]["hash_mismatch"])
        self.assertFalse(refs_c2[0]["requires_confirm"])
        self.assertEqual(refs_c2[0]["path"], "uploads/222222222222_avatar.png")

    # --- R7-03: read_header and catalog._eligible retry PermissionError during stream.read ---

    def test_r7_03_read_header_and_eligible_retry_stream_read_permission_error(self) -> None:
        png_path = self.root / "r7_03_probe.png"
        params = GenerationParams(prompt="marker", model_name=NANO_BANANA_3_MODEL)
        save_generated_image(_png_bytes(), png_path, params, api="test", response_mime="image/png")

        # 1) read_header retries when stream.read raises PermissionError on attempt 1
        real_fdopen = os.fdopen
        attempts = {"read_calls": 0, "open_calls": 0}

        class FlakyStream:
            def __init__(self, inner):
                self._inner = inner
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)
            def fileno(self):
                return self._inner.fileno()
            def tell(self):
                return self._inner.tell()
            def seek(self, *args, **kwargs):
                return self._inner.seek(*args, **kwargs)
            def read(self, n=-1):
                attempts["read_calls"] += 1
                if attempts["read_calls"] == 1:
                    raise PermissionError("Windows file replace race during read")
                return self._inner.read(n)

        def wrapped_fdopen(fd, mode="rb", *args, **kwargs):
            attempts["open_calls"] += 1
            return FlakyStream(real_fdopen(fd, mode, *args, **kwargs))

        with patch("nbp.png_marker.os.name", "nt"), \
             patch("nbp.png_marker.os.fdopen", side_effect=wrapped_fdopen), \
             patch("nbp.png_marker.time.sleep"):
            state = read_header(png_path)
        self.assertEqual(state, "pending")
        self.assertEqual(attempts["open_calls"], 2)

        # 2) catalog._eligible also retries when stream.read raises PermissionError on IEND check
        elig_attempts = {"read_calls": 0, "open_calls": 0}

        class FlakyTailStream(FlakyStream):
            def read(self, n=-1):
                elig_attempts["read_calls"] += 1
                if elig_attempts["read_calls"] == 1:
                    raise PermissionError("Windows tail read race")
                return self._inner.read(n)

        def wrapped_catalog_fdopen(fd, mode="rb", *args, **kwargs):
            elig_attempts["open_calls"] += 1
            return FlakyTailStream(real_fdopen(fd, mode, *args, **kwargs))

        with patch("plugins.png_plugin.catalog.read_header", return_value="pending"), \
             patch("plugins.png_plugin.catalog.os.name", "nt"), \
             patch("plugins.png_plugin.catalog.os.fdopen", side_effect=wrapped_catalog_fdopen), \
             patch("plugins.png_plugin.catalog.time.sleep"):
            ok = _eligible(png_path, unmarked=False, reoptimize=False)
        self.assertTrue(ok)
        self.assertEqual(elig_attempts["open_calls"], 2)

        # 3) Catalog.scan skips a permanently locked file without crashing
        scan_dir = self.root / "scan_root"
        scan_dir.mkdir(exist_ok=True)
        locked = scan_dir / "locked.png"
        healthy = scan_dir / "healthy.png"
        save_generated_image(_png_bytes((10, 20, 30)), locked, params, api="test", response_mime="image/png")
        save_generated_image(_png_bytes((40, 50, 60)), healthy, params, api="test", response_mime="image/png")

        real_eligible = _eligible
        def flaky_eligible(path, unmarked, reoptimize):
            if Path(path).name == "locked.png":
                raise PermissionError("permanently locked")
            return real_eligible(path, unmarked, reoptimize)

        cat = Catalog(self.root / "state" / "scan_test.sqlite3")
        self.addCleanup(cat.close)
        with patch("plugins.png_plugin.catalog._eligible", side_effect=flaky_eligible):
            added = cat.scan([scan_dir], recursive=False, unmarked=False, reoptimize=False, stable_seconds=0.0)
        self.assertEqual(added, 1)

    # --- R7-04: finalized_jobs & md_logged_jobs are genuinely capped at 200 ---

    def test_r7_04_finalized_jobs_actually_truncated_at_200_with_message_refs(self) -> None:
        sid = self.client.post("/api/sessions").json()["id"]
        img_path = self.root / "outputs" / "cap_img.png"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(_png_bytes())
        params = GenerationParams(prompt="Cap test", model_name=NANO_BANANA_3_MODEL)

        # Register and finalize 215 jobs; each job writes an assistant message carrying "job": job["id"]
        for i in range(215):
            job = self.studio.runtime.store.create(
                "Google", "background", NANO_BANANA_3_MODEL,
                {"version": 1, "items": [{"id": "0", "params": params.public_dict()}], "references": []},
                remote_id=f"v1_cap_{i}",
            )
            self.studio.register_pending(sid, job, params, [])
            self.studio.runtime.store.finish(job["id"], "completed", result=[str(img_path)], remote_status="completed")
        self.studio.sync_pending(sid)

        meta = self.studio._meta(sid)
        self.assertEqual(len(meta["pending"]), 0)
        self.assertGreaterEqual(sum(1 for m in meta["messages"] if m.get("job")), 215)
        self.assertEqual(len(meta["finalized_jobs"]), 200)
        self.assertEqual(len(meta["md_logged_jobs"]), 200)

    # --- R7-05: md_logged_jobs prevents redundant chat.md reads + bounded tail dedup ---

    def test_r7_05_md_logged_jobs_and_bounded_tail_dedup(self) -> None:
        sid = self.client.post("/api/sessions").json()["id"]
        session_dir = self.root / "exports" / sid
        md_path = session_dir / "chat.md"
        # Pad chat.md with >150 KiB of old history to verify tail check does not read whole file
        md_path.write_text("# Chat Log\n" + ("old history line\n" * 10000), encoding="utf-8")

        img_path = self.root / "outputs" / "r705.png"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(_png_bytes())
        params = GenerationParams(prompt="Tail dedup test", model_name=NANO_BANANA_3_MODEL)
        job = self.studio.runtime.store.create(
            "Google", "background", NANO_BANANA_3_MODEL,
            {"version": 1, "items": [{"id": "0", "params": params.public_dict()}], "references": []},
            remote_id="v1_r705",
        )
        self.studio.register_pending(sid, job, params, [])
        self.studio.runtime.store.finish(job["id"], "completed", result=[str(img_path)], remote_status="completed")

        # Pre-write turn (crash simulation) and sync -> tail check deduplicates and records md_logged_jobs
        log_turn_to_md(str(session_dir), params.prompt, [], "Image generated.", [str(img_path)], params, job_id=job["id"])
        self.studio.sync_pending(sid)
        meta = self.studio._meta(sid)
        self.assertIn(job["id"], meta["md_logged_jobs"])
        self.assertIn(job["id"], meta["finalized_jobs"])
        self.assertEqual(md_path.read_text(encoding="utf-8").count(f"<!-- job:{job['id']} -->"), 1)

        # Persisted session.json on disk also has md_logged_jobs
        disk_meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
        self.assertIn(job["id"], disk_meta.get("md_logged_jobs", []))

        # Re-inserting into pending when md_logged_jobs already contains job_id must not call log_turn_to_md
        meta["pending"][job["id"]] = {"prompt": params.prompt, "params": params.public_dict(), "images": []}
        meta["finalized_jobs"].remove(job["id"])
        with patch("nbp.web_app.log_turn_to_md") as spy_log:
            self.studio.sync_pending(sid)
            spy_log.assert_not_called()

    # --- R7-06: Partial batch fallback without summary counts distinct items, not images ---

    def test_r7_06_partial_fallback_counts_items_not_images(self) -> None:
        res = self.client.post("/api/queue/groups", json={
            "queue_mode": "repeat",
            "prompt": "Multi-image item partial",
            "count": 2,
            "params": {"model_name": "gpt-image-2.6-sunburst", "image_size": "1K", "aspect_ratio": "1:1"},
            "param_arrays": {},
            "images": [],
        })
        self.assertEqual(res.status_code, 200, res.text)
        gid = res.json()["groups"][0]["id"]

        job = self.studio.runtime.store.create(
            "OpenAI", "batch", "gpt-image-2.6-sunburst",
            {"version": 1, "items": [], "references": []},
            remote_id="batch_r706_multi",
        )
        # Item 0 produced 2 images; Item 1 failed with 0 images; no summary_json present
        out_dir = self.root / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        img1 = out_dir / f"gpt-image-2.6-sunburst_{job['id'][:8]}_studio-0_01.png"
        img2 = out_dir / f"gpt-image-2.6-sunburst_{job['id'][:8]}_studio-0_02.png"
        img1.write_bytes(_png_bytes((20, 80, 140)))
        img2.write_bytes(_png_bytes((140, 80, 20)))

        self.studio.runtime.store.finish(
            job["id"], "partial", result=[str(img1), str(img2)],
            error="item 1 failed", remote_status="completed",
        )
        self.studio.queue.mark_batch_submitted(gid, job["id"])
        self.studio.queue.sync_batch_jobs(self.studio.runtime.store)

        grp = self.studio.queue.get_group(gid)
        self.assertEqual(grp["status"], "partial")
        self.assertEqual(grp["result_count"], 2)
        self.assertEqual(grp["succeeded_count"], 1)
        self.assertEqual(grp["failed_count"], 1)
        self.assertEqual(grp["done_count"], 2)


if __name__ == "__main__":
    unittest.main()
