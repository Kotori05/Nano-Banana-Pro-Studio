"""FastAPI HTTP/SSE facade for the no-build Vue workbench.

Existing nbp generation, queue, PNG storage, SQLite task recovery and costing
remain authoritative; this module adds session state and transport contracts.
"""
from __future__ import annotations

import asyncio
import atexit
import base64
import copy
from contextlib import asynccontextmanager
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
import io
from typing import Any
from urllib.parse import quote
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx
from PIL import Image

from .config import (
    ASPECT_RATIO_OPTIONS, MODEL_CHOICES, NANO_BANANA_3_BACKGROUNDS, GEMINI_IMAGE_MODELS,
    NANO_BANANA_3_IMAGE_SIZES, NANO_BANANA_3_MODEL, NANO_BANANA_3_TASKS,
    NANO_BANANA_3_THINKING_LEVELS, load_openai_api_key_from_file,
)
from .costing import cost_from_usage, estimate_cost, get_ledger, record_sync_estimate
from .diagnostics import event, operation_trace
from .version import VERSION
from .google_dimensions import google_pixels
from .openai_images import OPENAI_ASPECT_RATIOS
from .config import OPENAI_IMAGE_MODELS
from .service_settings import ServiceSettings
from .custom_images import validate_custom
from .studio_lock import StudioLock
from .queue_recovery import decode_params, sanitized, validate_group
from .export import ensure_export_session_dir, log_turn_to_md
from .generation import GenerationService
from .params import (
    GenerationParams, allowed_sizes_for_model, aspect_key, is_custom_size, load_last_params,
    parse_explicit_aspect_ratio, parse_explicit_bool, parse_explicit_image_size, save_last_params,
)
from .png_metadata import read_png_parameters, save_generated_image
from .openai_images import (OpenAIAmbiguousError, _reference_files, _request_prompt, openai_image_size,
                            openai_request_options, validate_openai_mask, validate_openai_mode_options)
from .queue_service import QueueService, STATUS_LABELS
from .nano_banana_3 import background_limit, google_api_key
from .task_runtime import TaskRuntime, exception_detail, inspect_local_results
from .task_store import OperationConflict

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
ASSET_ROOTS = ("uploads", "outputs", "exports")


def _load_plugin_modules():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from plugins.gif_tool import process_sprite_sheet
    from plugins.png_plugin.service import PngOptimizerService
    return process_sprite_sheet, PngOptimizerService


def _load_local_keys() -> None:
    """Local single-user compatibility; values stay in server memory only."""
    names = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_API_KEY")
    if not any(os.environ.get(name, "").strip() for name in names):
        for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_API_KEY"):
            path = Path(name + ".txt")
            if path.is_file():
                os.environ[name] = path.read_text(encoding="utf-8").strip()
                break
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        try:
            key = load_openai_api_key_from_file()
            if key:
                os.environ["OPENAI_API_KEY"] = key
        except Exception:
            pass


def _safe_relative(value: str) -> Path:
    raw = str(value or "").strip().replace("\\", "/")
    path = Path(raw)
    if not raw or path.is_absolute() or ".." in path.parts:
        raise HTTPException(400, "非法文件路径")
    candidate = (Path.cwd() / path).resolve()
    cwd = Path.cwd().resolve()
    if not any(candidate.is_relative_to(cwd / d) for d in ASSET_ROOTS):
        raise HTTPException(400, "只能引用 uploads / outputs / exports 内的文件")
    return candidate


def _asset_url(path: str) -> str:
    try:
        rel = Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
        return "/api/asset?path=" + quote(rel, safe="")
    except (OSError, ValueError):
        return ""


def _read_session_file(session_id: str) -> bytes:
    if not re.fullmatch(r"[A-Za-z0-9_]+", session_id or ""):
        raise HTTPException(400, "非法会话 ID")
    path = (Path.cwd() / "exports" / session_id / "chat.md").resolve()
    if not path.is_relative_to(Path.cwd().resolve() / "exports") or not path.is_file():
        raise HTTPException(404, "会话 Markdown 不存在")
    return path.read_bytes()


class WebStudio:
    def __init__(self, *, port: int | None = None) -> None:
        self.root = Path.cwd()
        self._owner = StudioLock(self.root, port)
        self._closing = False
        self._closed = False
        self.queue_recovery: list[dict[str, Any]] = []
        try:
            self._initialize()
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _initialize(self) -> None:
        _load_local_keys()
        self.services = ServiceSettings()
        self.official_keys = {}
        for field, filename in [('google_key', 'GOOGLE_CLOUD_API_KEY.txt'), ('openai_key', 'OPENAI_API_KEY.txt')]:
            path = self.root / filename
            if path.is_file() and not path.is_symlink():
                self.official_keys[field] = path.read_text(encoding='utf-8-sig').strip()
        (self.root / "uploads").mkdir(exist_ok=True)
        (self.root / "exports").mkdir(exist_ok=True)
        (self.root / "outputs").mkdir(exist_ok=True)
        self.generation = GenerationService(max_concurrency=1)
        self.queue = QueueService(self.generation)
        self.runtime = TaskRuntime()
        _, png_service_cls = _load_plugin_modules()
        self.png_optimizer = png_service_cls(self.root)
        self.live: dict[str, dict[str, Any]] = {}
        self._session_locks_guard = threading.Lock()
        self._session_locks: dict[str, threading.RLock] = {}
        self._queue_blob = ""
        # Resume persisted links for SSE/session finalisation even after a reload.
        for meta_file in (self.root / "exports").glob("*/session.json"):
            try:
                self.live[meta_file.parent.name] = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        for sid in list(self.live):
            try:
                self.sync_pending(sid)
            except Exception as exc:
                print(f"[WARN] Startup sync_pending({sid}) failed: {exc}", flush=True)
        self._restore_queue()
        self.queue.on_change = self.save_queue
        self.queue.sync_batch_jobs(self.runtime.store)
        self.save_queue()
        self.runtime.on_job_terminal = self._on_job_terminal

    def _session_lock(self, session_id: str) -> threading.RLock:
        with self._session_locks_guard:
            lock = self._session_locks.get(session_id)
            if lock is None:
                lock = threading.RLock()
                self._session_locks[session_id] = lock
            return lock

    def _on_job_terminal(self, job_id: str) -> None:
        """Proactively sync linked queue groups, Markdown logs, and sessions on task completion."""
        try:
            self.queue.sync_batch_jobs(self.runtime.store)
            self.save_queue()
        except Exception as exc:
            print(f"[WARN] Failed to sync queue on job terminal {job_id[:8]}: {exc}", flush=True)
        for sid in list(self.live):
            try:
                self.sync_pending(sid)
            except Exception as exc:
                print(f"[WARN] Terminal sync_pending({sid}) failed: {exc}", flush=True)

    def close(self, timeout: float = 5.0) -> None:
        if self._closing:
            return
        self._closing = True
        atexit.unregister(self.close)
        try:
            if hasattr(self, 'png_optimizer'):
                self.png_optimizer.close()
        finally:
            workers = []
            if hasattr(self, 'runtime'):
                self.runtime.close()
                with self.runtime._lock:
                    workers.extend(self.runtime._threads.values())
            if hasattr(self, 'queue'):
                with self.queue._lock:
                    workers.extend(self.queue._runners)
            deadline = time.monotonic() + timeout
            for worker in workers:
                if worker.is_alive() and worker is not threading.current_thread():
                    worker.join(max(0, deadline - time.monotonic()))
            if any(worker.is_alive() for worker in workers):
                # A timed-out request may still finish and persist its results.
                # During interpreter teardown the OS will release handles on exit.
                if not sys.is_finalizing():
                    threading.Thread(target=self._release_after, args=(workers,), daemon=True).start()
            else:
                self._release_after([])

    def _release_after(self, workers) -> None:
        for worker in workers:
            if worker.is_alive():
                worker.join()
        self._closed = True
        self._owner.close()

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if isinstance(value, GenerationParams):
            return value.public_dict()
        if isinstance(value, dict):
            return {k: WebStudio._jsonable(v) for k, v in value.items()}
        if isinstance(value, list):
            return [WebStudio._jsonable(v) for v in value]
        return value

    def _restore_queue(self) -> None:
        saved = self.runtime.store.get_workspace_value("queue_groups", [], strict=True)
        if not isinstance(saved, list):
            saved = [saved]
        for index, raw in enumerate(saved):
            try:
                if not isinstance(raw, dict) or not isinstance(raw.get('id'), str) or not raw['id']:
                    raise ValueError('队列组缺少有效 ID')
                group = copy.deepcopy(raw)
                group["base_params"] = decode_params(group.get("base_params", {}), 'base_params')
                if not isinstance(group.get('items'), list):
                    raise ValueError('items 应为数组')
                for n, item in enumerate(group['items']):
                    if not isinstance(item, dict):
                        raise ValueError(f'items[{n}] 应为对象')
                    item["params"] = decode_params(item.get("params"), f'items[{n}].params')
                validate_group(raw)
                group["api_key"] = ""
                group["openai_api_key"] = ""
                if group.get("status") == "running":
                    group["status"] = "failed"
                    group["error_msg"] = "Studio 重启时普通队列中断；结果可能已保存，未自动重发。"
                elif group.get("status") == "batch_submitting":
                    group["status"] = "failed"
                    group["error_msg"] = "Batch 提交过程中程序中断，结果未知；请查远端控制台，未自动重发。"
                self.queue._groups.append(group)
            except ValueError as exc:
                record = sanitized(raw)
                gid = record.get('id') if isinstance(record, dict) else None
                self.queue_recovery.append({'index': index, 'id': gid if isinstance(gid, str) and gid
                                            else f'第 {index + 1} 组', 'reason': str(exc), 'record': record})

    def save_queue(self) -> None:
        with self.queue._lock:
            if self._closed:
                return
            self._save_snapshot()

    def _save_snapshot(self) -> None:
        data = self._jsonable(self.queue.snapshot())
        for group in data:
            group.pop("api_key", None)
            group.pop("openai_api_key", None)
        for entry in self.queue_recovery:
            data.insert(entry['index'], entry['record'])
        blob = json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)
        if blob != self._queue_blob:
            self.runtime.store.set_workspace_value("queue_groups", data)
            self._queue_blob = blob

    def new_session(self) -> dict[str, Any]:
        directory = Path(ensure_export_session_dir())
        sid = directory.name
        return self.session(sid, create=False)

    def _meta(self, session_id: str) -> dict[str, Any]:
        if not re.fullmatch(r"[A-Za-z0-9_]+", session_id or ""):
            raise HTTPException(400, "非法会话 ID")
        folder = self.root / "exports" / session_id
        if not (folder / "chat.md").is_file():
            raise HTTPException(404, "会话不存在")
        with self._session_lock(session_id):
            if session_id not in self.live:
                meta_file = folder / "session.json"
                try:
                    loaded = json.loads(meta_file.read_text(encoding="utf-8"))
                    if not isinstance(loaded, dict):
                        loaded = {"messages": [], "raw": [], "pending": {}, "finalized_jobs": [], "md_logged_jobs": []}
                except (OSError, ValueError):
                    loaded = {"messages": [], "raw": [], "pending": {}, "finalized_jobs": [], "md_logged_jobs": []}
                loaded.setdefault("messages", [])
                loaded.setdefault("raw", [])
                loaded.setdefault("pending", {})
                loaded.setdefault("finalized_jobs", [])
                loaded.setdefault("md_logged_jobs", [])
                self.live[session_id] = loaded
            else:
                self.live[session_id].setdefault("finalized_jobs", [])
                self.live[session_id].setdefault("md_logged_jobs", [])
            return self.live[session_id]

    def _save_meta(self, session_id: str) -> None:
        with self._session_lock(session_id):
            folder = self.root / "exports" / session_id
            meta = self._meta(session_id)
            target = folder / "session.json"
            text = json.dumps(meta, ensure_ascii=False)
            fd, tmp_name = tempfile.mkstemp(prefix="session.json.", suffix=".part", dir=str(folder))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(text)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, target)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

    def session(self, session_id: str, create: bool = True) -> dict[str, Any]:
        with self._session_lock(session_id):
            if create:
                dir_path = self.root / "exports" / session_id
                dir_path.mkdir(parents=True, exist_ok=True)
                if not (dir_path / "chat.md").is_file():
                    (dir_path / "chat.md").write_text(
                        f"# Chat Log\n\n- Session: {session_id}\n- Created: {datetime.now().isoformat(timespec='seconds')}\n",
                        encoding="utf-8",
                    )
            meta = self._meta(session_id)
            return {"id": session_id, "messages": copy.deepcopy(meta["messages"]),
                    "markdown": _read_session_file(session_id).decode("utf-8"),
                    "download": f"/api/sessions/{session_id}/chat.md"}

    def _message(self, session_id: str, message: dict[str, Any]) -> None:
        with self._session_lock(session_id):
            self._meta(session_id)["messages"].append(message)
            self._save_meta(session_id)

    def append_direct(self, session_id: str, prompt: str, params: GenerationParams,
                      images: list[str], text: str, output: list[str], raw_add: list[dict[str, Any]] | None = None) -> None:
        with self._session_lock(session_id):
            user_images = params.extra.get("user_images", [])
            meta = self._meta(session_id)
            meta["messages"].append({"role": "user", "text": prompt, "images": user_images})
            meta["messages"].append({"role": "assistant", "text": text, "images": output})
            meta["raw"].extend(raw_add if raw_add is not None else [{"role": "user", "text": prompt, "images": user_images},
                                                                    {"role": "model", "text": text, "images": output}])
            log_turn_to_md(str(self.root / "exports" / session_id), prompt, user_images, text, output, params)
            self._save_meta(session_id)

    def register_pending(self, session_id: str, job: dict[str, Any], params: GenerationParams, refs: list[str]) -> None:
        with self._session_lock(session_id):
            meta = self._meta(session_id)
            meta["pending"][job["id"]] = {"prompt": params.prompt, "params": params.public_dict(), "images": refs}
            meta["messages"].append({"role": "user", "text": params.prompt, "images": refs})
            meta["messages"].append({
                "role": "assistant", "text": "后台生成中…", "images": [], "job": job["id"],
                "pending": True, "paused": False, "status": job.get("status", "submitted"),
                "created_at": job.get('created_at'), "updated_at": job.get('updated_at'),
            })
            self._save_meta(session_id)

    def sync_pending(self, session_id: str) -> None:
        with self._session_lock(session_id):
            meta = self._meta(session_id)
            finalized = meta.setdefault("finalized_jobs", [])
            finalized_set = set(finalized)
            md_logged = meta.setdefault("md_logged_jobs", [])
            md_logged_set = set(md_logged)
            def _prune_job_lists() -> None:
                pending_ids = set(meta.get("pending", {}).keys())
                for key in ("finalized_jobs", "md_logged_jobs"):
                    items = meta.get(key) or []
                    if len(items) > 200:
                        recent = items[-200:]
                        recent_set = set(recent)
                        kept = [jid for jid in items[:-200] if jid in pending_ids and jid not in recent_set]
                        meta[key] = kept + recent
            changed = False
            for job_id, context in list(meta.get("pending", {}).items()):
                if job_id in finalized_set:
                    meta["pending"].pop(job_id, None)
                    changed = True
                    continue
                job = self.runtime.store.get_public(job_id)
                if not job:
                    continue
                is_local_pause = job["status"] == "cancelled" and bool(job.get("stop_requested"))
                for msg in meta['messages']:
                    if msg.get('job') == job_id:
                        msg.update(created_at=job.get('created_at'), updated_at=job.get('updated_at'))
                if is_local_pause:
                    pause_text = "已停止本地查询（远端可能仍在运行并计费；点击「明确恢复查询」后将继续把结果回写到当前会话）"
                    for msg in meta["messages"]:
                        if msg.get("job") == job_id and (
                            not msg.get("paused") or msg.get("status") != "paused_local" or msg.get("text") != pause_text
                        ):
                            msg.update({"pending": True, "paused": True, "status": "paused_local", "text": pause_text})
                            changed = True
                    continue
                if job["status"] in {"creating", "submitted", "running"}:
                    resume_text = "已恢复本地查询，等待远端结果…"
                    for msg in meta["messages"]:
                        if msg.get("job") == job_id and msg.get("paused"):
                            msg.update({"pending": True, "paused": False, "status": job["status"], "text": resume_text})
                            changed = True
                    continue
                if job["status"] not in {"completed", "partial", "failed", "cancelled", "expired", "incomplete", "unknown"}:
                    continue
                paths = [p for p in (job.get("result_json") or []) if Path(p).is_file()]
                if paths and job['status'] == 'partial':
                    final_text = '后台任务部分完成，请在后台核对缺失项。'
                elif paths:
                    final_text = "后台任务已完成"
                elif job["status"] == "cancelled":
                    final_text = "远端任务已取消"
                else:
                    final_text = f"后台任务 {job['status']}：{job.get('error', '')}"
                for msg in meta["messages"]:
                    if msg.get("job") == job_id:
                        msg.update({"pending": False, "paused": False, "text": final_text,
                                    "images": paths, "status": job["status"]})
                params = GenerationParams.from_dict(context["params"])
                if paths:
                    if job_id not in md_logged_set:
                        log_turn_to_md(str(self.root / "exports" / session_id), context["prompt"], context["images"],
                                       "Image generated.", paths, params, job_id=job_id)
                        md_logged.append(job_id)
                        md_logged_set.add(job_id)
                meta["raw"].extend([
                    {"role": "user", "text": context["prompt"], "images": context["images"]},
                    {"role": "model", "text": "Image generated." if paths else job.get("error", job["status"]), "images": paths},
                ])
                if job_id not in finalized_set:
                    finalized.append(job_id)
                    finalized_set.add(job_id)
                meta["pending"].pop(job_id, None)
                _prune_job_lists()
                finalized = meta["finalized_jobs"]
                md_logged = meta["md_logged_jobs"]
                self._save_meta(session_id)
                changed = False
            if changed:
                _prune_job_lists()
                self._save_meta(session_id)


def _validate_explicit_numeric(name: str, raw: Any, *, low: float, high: float, integer: bool = False) -> None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        bound = f"{int(low)}–{int(high)}" if integer else f"{low}–{high}"
        raise HTTPException(422, f"参数 {name} 无效：不能为空（允许 {bound}；留空请省略该字段）")
    if isinstance(raw, bool):
        raise HTTPException(422, f"参数 {name} 无效：不能是布尔值")
    if integer:
        if isinstance(raw, float):
            if not math.isfinite(raw) or not raw.is_integer():
                raise HTTPException(422, f"参数 {name} 无效：必须是整数（收到 {raw!r}）")
            val = int(raw)
        elif isinstance(raw, int):
            val = raw
        else:
            text = str(raw).strip()
            if not re.fullmatch(r"[+-]?\d+", text):
                raise HTTPException(422, f"参数 {name} 无效：必须是整数（收到 {raw!r}）")
            val = int(text)
        if not (low <= val <= high):
            raise HTTPException(422, f"参数 {name} 超出范围：{val}（允许 {int(low)}–{int(high)}）")
        return
    try:
        val_f = float(raw)
    except (TypeError, ValueError):
        raise HTTPException(422, f"参数 {name} 无效：必须是数字（收到 {raw!r}）") from None
    if not math.isfinite(val_f) or not (low <= val_f <= high):
        raise HTTPException(422, f"参数 {name} 超出范围：{raw!r}（允许 {low}–{high}）")


def _public_params(data: dict[str, Any], prompt: str | None = None) -> GenerationParams:
    data = dict(data or {})
    if prompt is not None:
        data["prompt"] = prompt
    raw_model = data.pop("model", None)
    model_name = str(data.get("model_name") or "").strip()
    if raw_model not in (None, ""):
        if model_name and model_name != str(raw_model):
            raise HTTPException(422, f"模型冲突：model={raw_model!r} 与 model_name={model_name!r} 不一致")
        model_name = str(raw_model)
    valid_models = {value for _, value in MODEL_CHOICES}
    if not model_name:
        raise HTTPException(422, "缺少 model_name，无法确定供应商和模型")
    if model_name not in valid_models:
        raise HTTPException(422, f"不支持的模型：{model_name}")
    data["model_name"] = model_name

    is_openai = model_name.startswith("gpt-image-")
    is_nb3 = model_name == NANO_BANANA_3_MODEL

    effective_task = "GENERATE"
    if is_nb3:
        raw_task = data.get("nano_banana_task")
        if raw_task is not None and str(raw_task).strip():
            t = str(raw_task).strip().upper()
            if t not in NANO_BANANA_3_TASKS:
                raise HTTPException(422, f"参数 nano_banana_task 无效：{raw_task!r}（可选：{', '.join(NANO_BANANA_3_TASKS)}）")
            effective_task = t
            data["nano_banana_task"] = t
        raw_bg = data.get("nano_banana_background")
        if raw_bg is not None and str(raw_bg).strip():
            bg = str(raw_bg).strip().upper()
            if bg not in NANO_BANANA_3_BACKGROUNDS:
                raise HTTPException(422, f"参数 nano_banana_background 无效：{raw_bg!r}（可选：{', '.join(NANO_BANANA_3_BACKGROUNDS)}）")
            data["nano_banana_background"] = bg
        raw_think = data.get("nano_banana_thinking")
        if raw_think is not None and str(raw_think).strip():
            th = str(raw_think).strip().upper()
            if th not in NANO_BANANA_3_THINKING_LEVELS:
                raise HTTPException(422, f"参数 nano_banana_thinking 无效：{raw_think!r}（可选：{', '.join(NANO_BANANA_3_THINKING_LEVELS)}）")
            data["nano_banana_thinking"] = th

    raw_size = data.get("image_size")
    if raw_size is not None and str(raw_size).strip():
        try:
            data["image_size"] = parse_explicit_image_size(raw_size, model_name, effective_task)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    raw_ar = data.get("aspect_ratio")
    if raw_ar is not None and str(raw_ar).strip():
        try:
            data["aspect_ratio"] = parse_explicit_aspect_ratio(raw_ar, model_name)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    if "temperature" in data:
        _validate_explicit_numeric("temperature", data.get("temperature"), low=0.0, high=2.0)
    if "top_p" in data:
        _validate_explicit_numeric("top_p", data.get("top_p"), low=0.0, high=1.0)
    if "top_k" in data:
        _validate_explicit_numeric("top_k", data.get("top_k"), low=1, high=100, integer=True)
    if "max_output_tokens" in data:
        _validate_explicit_numeric("max_output_tokens", data.get("max_output_tokens"), low=1, high=65536, integer=True)
    for bool_field, default_val in (
        ("enable_search", False),
        ("save_png_parameters", True),
        ("nano_banana_search_images", False),
    ):
        if bool_field in data:
            try:
                data[bool_field] = parse_explicit_bool(data.get(bool_field), bool_field, default=default_val)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None

    params = GenerationParams.from_dict(data)
    if is_nb3 and effective_task != "GENERATE" and (params.enable_search or params.nano_banana_search_images):
        raise HTTPException(422, "NB3 网页搜索和图片搜索仅支持 GENERATE，请关闭搜索或切换任务。")
    for key in ("openai_quality", "openai_format", "openai_compression", "openai_background",
                "openai_n", "openai_mask_path", "openai_mask_target"):
        if key in data:
            params.extra[key] = data[key]
    if not params.aspect_ratio:
        params.aspect_ratio = ASPECT_RATIO_OPTIONS[0]
    if is_openai:
        try:
            openai_image_size(params.aspect_ratio, params.image_size)
            openai_request_options(params)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
    return params


def _resolve_queue_credential(provider: str, body: dict[str, Any], group: dict[str, Any]) -> tuple[str, bool]:
    """Resolve queue execution key: explicit current request wins; explicit clear blocks stale draft key."""
    field = "openai_key" if provider == "OpenAI" else "google_key"
    env_key = (
        os.environ.get("OPENAI_API_KEY", "")
        if provider == "OpenAI"
        else (
            os.environ.get("GOOGLE_CLOUD_API_KEY", "")
            or os.environ.get("GEMINI_API_KEY", "")
            or os.environ.get("GOOGLE_API_KEY", "")
        )
    ).strip()
    if field in body:
        explicit = str(body.get(field) or "").strip()
        return (explicit or env_key), True
    draft = str(group.get("openai_api_key" if provider == "OpenAI" else "api_key") or "").strip()
    return (draft or env_key), False


def _normalize_refs(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    paths = []
    for raw in values:
        p = _safe_relative(str(raw))
        if not p.is_file():
            raise HTTPException(400, f"参考文件不存在：{raw}")
        paths.append(str(p))
    return paths


def _normalize_mask_fields(params: GenerationParams, refs: list[str]) -> None:
    """Resolve uploaded mask/target paths and validate alpha/size before send."""
    mask = str(params.extra.get("openai_mask_path") or "").strip()
    target = str(params.extra.get("openai_mask_target") or "").strip()
    if not mask:
        params.extra.pop("openai_mask_target", None)
        return
    mask_path = _safe_relative(mask)
    if not mask_path.is_relative_to((Path.cwd() / "uploads").resolve()):
        raise HTTPException(400, "蒙版必须来自本次上传到 uploads 的文件")
    if not mask_path.is_file():
        raise HTTPException(400, "蒙版上传文件不存在")
    if target:
        target_path = _safe_relative(target)
        params.extra["openai_mask_target"] = str(target_path)
    params.extra["openai_mask_path"] = str(mask_path)
    try:
        validate_openai_mask(params, refs)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


def _job_public(job: dict[str, Any]) -> dict[str, Any]:
    req = job.get("request_json") or {}
    item = (req.get("items") or [{}])[0]
    params = item.get("params") or {}
    integrity = job.get('_integrity') or inspect_local_results(job, deep=False)
    return {
        "id": job["id"], "provider": job.get("provider", ""), "mode": job.get("mode", ""), "model": job.get("model", ""),
        "status": job["status"], "remote_id": job.get("remote_id"), "remote_status": job.get("remote_status") or "",
        "error": job.get("error") or "", "created_at": job.get("created_at"), "updated_at": job.get("updated_at"),
        "estimate_usd": job.get("estimate_usd"), "actual_usd": job.get("actual_usd"), "cost_basis": job.get("cost_basis") or "",
        "images": [{"path": p, "url": _asset_url(p)} for p in integrity["present_files"]],
        "prompt": params.get("prompt", job.get('prompt_preview') or ''), "params": params,
        "item_count": len(req.get('items') or []) if req else job.get('item_count'),
        "source": job.get("source") or "local",
        "stop_requested": bool(job.get("stop_requested")),
        "paused_local": bool(job.get("stop_requested")) and job["status"] == "cancelled",
        "summary": job.get("summary_json") if isinstance(job.get("summary_json"), dict) else {},
        "poll_attempts": int(job.get("poll_attempts") or 0),
        "next_check_at": float(job.get("next_check_at") or 0.0),
        "local_recorded_count": integrity["recorded_count"],
        "local_present_count": integrity["present_count"],
        "local_missing_count": integrity["missing_count"],
        "local_missing_files": integrity["missing_files"],
        "local_corrupt_count": integrity['corrupt_count'], "local_corrupt_files": integrity['corrupt_files'],
        "local_unreadable_count": integrity['unreadable_count'], "local_unreadable_files": integrity['unreadable_files'],
        "local_verified": integrity['deep'],
    }


async def call_openai_direct_async(openai_api_key: str, params: GenerationParams,
                                   history_messages: list[dict[str, Any]], user_images: list[str]) -> tuple[str, list[str]]:
    """Native non-blocking direct Images API. Same endpoint/price as sync path."""
    key = (openai_api_key or "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("请填写 OpenAI API Key，或设置 OPENAI_API_KEY 环境变量 / OPENAI_API_KEY.txt。")
    size = openai_image_size(params.aspect_ratio, params.image_size)
    payload = {"model": params.model_name, "prompt": _request_prompt(params, history_messages),
               "size": size, **openai_request_options(params)}
    references = _reference_files(history_messages, user_images)
    mask_path, mask_target = validate_openai_mask(params, user_images)
    if mask_target:
        references = [mask_target] + [path for path in references if path != mask_target]
    files = []
    for index, path in enumerate(references):
        try:
            with Image.open(path) as source:
                buffer = io.BytesIO()
                source.convert("RGBA" if "A" in source.getbands() else "RGB").save(buffer, format="PNG")
                data = buffer.getvalue()
        except (OSError, ValueError) as exc:
            raise ValueError(f"无法读取 GPT Image 参考图: {path}") from exc
        if len(data) >= 50 * 1024 * 1024:
            raise ValueError(f"GPT Image 每张参考图必须小于 50 MB: {path}")
        files.append(("image[]", (f"reference_{index + 1}.png", data, "image/png")))
    endpoint = "edits" if files else "generations"
    if mask_path:
        if endpoint != "edits":
            raise ValueError("GPT Image 蒙版必须与参考图一起用于编辑（edits）")
        try:
            with Image.open(mask_path) as source:
                mask_buffer = io.BytesIO()
                source.convert("RGBA").save(mask_buffer, format="PNG")
            files.append(("mask", ("mask.png", mask_buffer.getvalue(), "image/png")))
        except (OSError, ValueError) as exc:
            raise ValueError(f"无法读取 GPT Image 蒙版：{mask_path}") from exc
    save_last_params(params)
    ledger_key = record_sync_estimate(params, "OpenAI", "standard")
    with operation_trace("OpenAI", params.model_name, key):
        event("SEND", api=f"/v1/images/{endpoint}", config=payload, history_turns=len(history_messages),
              media_count=len(files), async_client="httpx.AsyncClient")
        timeout = httpx.Timeout(600, connect=15)
        async with httpx.AsyncClient(timeout=timeout) as client:
            headers = {"Authorization": f"Bearer {key}"}
            if files:
                response = await client.post(f"https://api.openai.com/v1/images/{endpoint}",
                                             headers=headers, data=payload, files=files)
            else:
                response = await client.post(f"https://api.openai.com/v1/images/{endpoint}",
                                             headers=headers, json=payload)
        if response.status_code >= 400:
            try:
                detail = response.json().get("error", {}).get("message", "请求失败")
            except ValueError:
                detail = response.text[:500]
            raise RuntimeError(f"OpenAI request failed (HTTP {response.status_code}): {str(detail).replace(key, '[REDACTED]')}")
        try:
            body = response.json()
        except ValueError:
            raise OpenAIAmbiguousError(
                f"OpenAI 响应中断（ValueError），无法确认是否已计费（HTTP {response.status_code}）；未自动重试。请先核对再决定是否手动重发。"
            ) from None
        event("RECV", status=response.status_code, usage=body.get("usage"), async_client="httpx.AsyncClient")
        if not isinstance(body, dict) or body.get("error"):
            raise RuntimeError("OpenAI 返回了无效的图像响应或错误。")
        results = body.get("data")
        if not isinstance(results, list) or not results:
            raise RuntimeError("OpenAI 未返回图像，请检查提示词或模型访问权限。")
        usage_cost = cost_from_usage("OpenAI", params.model_name, "standard", body.get("usage"), image_count=len(results))
        if usage_cost is not None:
            get_ledger().settle(ledger_key, usage_cost[0], usage_cost[1])
        params.extra["openai_size"] = size
        generated = []
        for result in results:
            encoded = result.get("b64_json") if isinstance(result, dict) else None
            if not encoded:
                raise RuntimeError("OpenAI 图像响应缺少 b64_json 数据。")
            fmt = result.get("output_format") or body.get("output_format")
            mime = result.get("mime_type") or (f"image/{fmt}" if fmt else None)
            path = save_generated_image(base64.b64decode(encoded, validate=True),
                                        Path("outputs") / f"{params.model_name}_{uuid4().hex}.png", params,
                                        api=f"v1/images/{endpoint}", response_mime=mime)
            generated.append(str(path))
        return f"Image generated. ({params.model_name}, {size})", generated


def create_web_app(studio: WebStudio | None = None) -> FastAPI:
    state = studio or WebStudio()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if studio is None:
                state.close()

    async def require_active_studio(request: Request):
        if state._closing:
            raise HTTPException(503, '此工作台已关闭，请打开当前运行的服务。')
        if request.method == 'POST' and request.headers.get('origin') not in (None, str(request.base_url).rstrip('/')):
            raise HTTPException(403, '请从本机工作台操作。')

    async def dispatch_body(request: Request):
        body = await request.json()
        for field, key in state.official_keys.items():
            if key and not str(body.get(field) or '').strip():
                body[field] = key
        return body

    app = FastAPI(title="Banana Studio", version=VERSION, lifespan=lifespan,
                  dependencies=[Depends(require_active_studio)])
    app.state.studio = state

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/health")
    async def health():
        return {"ok": True, "architecture": "fastapi+vue-esm", "build_step": False, "version": VERSION}

    @app.get("/api/bootstrap")
    async def bootstrap():
        defaults = GenerationParams().public_dict()
        defaults["extra"] = {}
        return {
            "version": VERSION,
            "services": state.services.public(),
            "image_models": sorted(GEMINI_IMAGE_MODELS),
            "dimensions": {
                model: {tier: {
                    ratio: (openai_image_size(ratio, tier) if model in OPENAI_IMAGE_MODELS
                            else google_pixels(model, tier, ratio))
                    for ratio in (OPENAI_ASPECT_RATIOS if model in OPENAI_IMAGE_MODELS
                                  else [aspect_key(a) for a in ASPECT_RATIO_OPTIONS])
                } for tier in allowed_sizes_for_model(model)}
                for model in [*GEMINI_IMAGE_MODELS, *OPENAI_IMAGE_MODELS]
            },
            "queue_recovery": [{"id": e["id"], "reason": e["reason"]} for e in state.queue_recovery],
            "defaults": defaults,
            "models": [{"label": label, "value": model, "openai": model.startswith("gpt-image-")} for label, model in MODEL_CHOICES],
            "aspects": ASPECT_RATIO_OPTIONS, "sizes": NANO_BANANA_3_IMAGE_SIZES,
            "tasks": list(NANO_BANANA_3_TASKS), "backgrounds": list(NANO_BANANA_3_BACKGROUNDS),
            "thinking": list(NANO_BANANA_3_THINKING_LEVELS),
            "keys": {"google": bool(state.official_keys.get('google_key') or google_api_key()),
                     "vertex": bool(os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()),
                     "openai": bool(state.official_keys.get('openai_key') or os.environ.get("OPENAI_API_KEY"))},
            "ledger": get_ledger().summary(), "total_usd": get_ledger().total_usd(),
            "pending": len(state.runtime.store.pending()),
            "startup": state.runtime.startup_banner(),
            "sse": "/api/events",
        }

    def service_for(provider, body, *, group=None, remote=False):
        profile = state.services.profile(provider)
        revision = profile['revision'] if profile else 'official'
        if profile and remote:
            raise HTTPException(422, '自定义服务仅支持自动即时生成和普通队列，不支持 Background 或 Batch。')
        if body.get('service_revision', 'official') != revision:
            raise HTTPException(409, '服务地址或密钥已更改，请刷新页面并核对服务后再提交。')
        if group is not None and group.get('service_revision', 'official') != revision:
            raise HTTPException(409, '此草稿绑定其他服务配置，请核对后重新保存任务组。')
        return profile

    @app.post('/api/services/{provider}/{action}')
    async def service_config(provider: str, action: str, request: Request):
        if provider not in ('Google', 'OpenAI') or action not in ('check', 'save', 'reset', 'official-check', 'official-save'):
            raise HTTPException(404, '未知服务或操作。')
        if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'application/json':
            raise HTTPException(415, '请使用 JSON 提交服务配置。')
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(422, '配置格式无效。') from None
        if not isinstance(body, dict):
            raise HTTPException(422, '配置格式无效。')
        try:
            if action == 'reset':
                return await asyncio.to_thread(state.services.reset, provider)
            if body.get('acknowledge') is not True:
                raise ValueError('请确认服务地址和数据发送范围。')
            if action == 'official-check':
                return await asyncio.to_thread(state.services.check, provider, body, official=True)
            if action == 'official-save':
                result = await asyncio.to_thread(state.services.save, provider, body, official=True)
                state.official_keys['google_key' if provider == 'Google' else 'openai_key'] = body['api_key'].strip()
                return result
            if action == 'save':
                return await asyncio.to_thread(state.services.save, provider, body)
            result = await asyncio.to_thread(state.services.check, provider, body)
            # Only validate locally. No prompt, references or generation payload go to the probe.
            values = body.get('params') if isinstance(body.get('params'), dict) else None
            sample = dict(values or {'image_size': '1K', 'aspect_ratio': '1:1'})
            sample.update(model_name=body['local_model'], extra={}, openai_mask_path='', openai_mask_target='')
            try:
                params = _public_params(sample, 'preview')
                candidate = dict(body, provider=provider, api_key='preview', model=body['model'].strip(),
                                 base_url=body['base_url'].strip())
                await asyncio.to_thread(validate_custom, candidate, params, [])
                result['params_match'] = True
                result['message'] += ' 当前主页面参数通过本地检查。' if values else ' 参考参数 1K、1:1 通过本地检查。'
            except (ValueError, HTTPException, TypeError) as exc:
                return {'ok': False, 'params_match': False, 'message': '参数不匹配，请调整后重新检测。' +
                        (str(exc) if isinstance(exc, ValueError) else '请检查尺寸、比例和任务选项。')}
            return result
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        except Exception:
            raise HTTPException(502, '服务检测或保存失败，请检查配置。') from None

    @app.get("/api/queue/recovery.json")
    async def download_recovery():
        return JSONResponse(state.queue_recovery, headers={
            'Content-Disposition': 'attachment; filename="queue-recovery.json"', 'Cache-Control': 'no-store'})

    @app.post("/api/sessions")
    async def new_session():
        return state.new_session()

    @app.get("/api/sessions/{session_id}")
    async def session(session_id: str):
        state.sync_pending(session_id)
        return state.session(session_id, create=False)

    @app.get("/api/sessions/{session_id}/chat.md")
    async def session_download(session_id: str):
        data = _read_session_file(session_id)
        return FileResponse(state.root / "exports" / session_id / "chat.md", media_type="text/markdown", filename="chat.md")

    @app.post("/api/uploads")
    async def uploads(files: list[UploadFile] = File(...)):
        results = []
        for item in files:
            name = Path(item.filename or "upload.bin").name
            name = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", name)[:120] or "upload.bin"
            path = state.root / "uploads" / f"{uuid4().hex[:12]}_{name}"
            with path.open("wb") as target:
                while chunk := await item.read(1024 * 1024):
                    target.write(chunk)
            rel = path.relative_to(state.root).as_posix()
            results.append({"path": rel, "name": name, "url": _asset_url(str(path))})
        return {"files": results}

    @app.get("/api/asset")
    async def asset(path: str):
        resolved = _safe_relative(path)
        if not resolved.is_file():
            raise HTTPException(404, "文件不存在")
        return FileResponse(resolved)

    @app.post("/api/png/read")
    async def png_read(request: Request):
        body = await request.json()
        path = _safe_relative(body.get("path", ""))
        if not path.is_file():
            raise HTTPException(400, "请先上传 PNG 文件")
        try:
            params, raw = read_png_parameters(str(path))
            cwd = state.root.resolve()
            references: list[dict[str, Any]] = []
            missing_references: list[str] = []
            seen_ref_keys: set[str] = set()
            uploads_dir = (cwd / "uploads").resolve()
            extra = params.extra if isinstance(params.extra, dict) else {}
            raw_refs = extra.get("user_images") or []
            fp_map = extra.get("user_image_fingerprints") if isinstance(extra.get("user_image_fingerprints"), dict) else {}
            if isinstance(raw_refs, str):
                raw_refs = [raw_refs]

            def _file_fp(file_path: Path) -> tuple[int, str] | None:
                try:
                    st = file_path.stat()
                    if st.st_size <= 0 or st.st_size > 64 * 1024 * 1024:
                        return None
                    h = hashlib.sha256()
                    with file_path.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(65536), b""):
                            h.update(chunk)
                    return st.st_size, h.hexdigest()
                except OSError:
                    return None

            def _expected_fp(raw_key: str, target_name: str) -> tuple[int, str] | None:
                rec = fp_map.get(raw_key) or fp_map.get(target_name)
                if not isinstance(rec, dict):
                    return None
                size_v = rec.get("size")
                sha_v = str(rec.get("sha256") or "").strip().lower()
                if isinstance(size_v, int) and size_v > 0 and len(sha_v) >= 16:
                    return size_v, sha_v
                return None

            for item in raw_refs:
                text = str(item or "").strip()
                if not text:
                    continue
                target_name = Path(text).name
                exp_fp = _expected_fp(text, target_name)
                cand = Path(text)
                if not cand.is_absolute():
                    cand = (cwd / cand)
                try:
                    resolved = cand.resolve()
                except OSError:
                    resolved = None
                allowed = resolved is not None and any(resolved.is_relative_to(cwd / d) for d in ASSET_ROOTS)
                if allowed and resolved is not None and resolved.is_file():
                    rel = resolved.relative_to(cwd).as_posix()
                    if rel not in seen_ref_keys:
                        seen_ref_keys.add(rel)
                        st = resolved.stat()
                        hash_verified = False
                        hash_mismatch = False
                        if exp_fp is not None:
                            actual_fp = _file_fp(resolved)
                            if actual_fp is not None and actual_fp[0] == exp_fp[0] and actual_fp[1].startswith(exp_fp[1]):
                                hash_verified = True
                            else:
                                hash_mismatch = True
                        cand_info = {
                            "path": rel,
                            "name": resolved.name,
                            "url": _asset_url(str(resolved)),
                            "size": st.st_size,
                            "mtime": int(st.st_mtime),
                            "hash_verified": hash_verified,
                            "hash_mismatch": hash_mismatch,
                        }
                        references.append({
                            "path": rel,
                            "name": resolved.name,
                            "requested_name": target_name or resolved.name,
                            "url": _asset_url(str(resolved)),
                            "exists": True,
                            "matched_by_name": False,
                            "hash_verified": hash_verified,
                            "hash_mismatch": hash_mismatch,
                            "requires_confirm": hash_mismatch,
                            "ambiguous": False,
                            "candidates": [cand_info],
                        })
                else:
                    matched_entries: list[Path] = []
                    if target_name and uploads_dir.is_dir():
                        sanitized = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", target_name)[:120]
                        # Strip optional 12-hex upload prefix if original path came from another Studio's uploads/
                        stripped = re.sub(r"^[0-9a-f]{12}_", "", target_name)
                        wanted_names = {target_name, sanitized, stripped}
                        for entry in uploads_dir.iterdir():
                            if not entry.is_file():
                                continue
                            ename = entry.name
                            e_stripped = re.sub(r"^[0-9a-f]{12}_", "", ename)
                            if ename in wanted_names or e_stripped in wanted_names:
                                matched_entries.append(entry)
                        matched_entries.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                    cand_infos: list[dict[str, Any]] = []
                    for entry in matched_entries:
                        try:
                            rel_c = entry.resolve().relative_to(cwd).as_posix()
                            st_c = entry.stat()
                        except OSError:
                            continue
                        c_verified = False
                        c_mismatch = False
                        if exp_fp is not None:
                            actual_fp = _file_fp(entry)
                            if actual_fp is not None and actual_fp[0] == exp_fp[0] and actual_fp[1].startswith(exp_fp[1]):
                                c_verified = True
                            else:
                                c_mismatch = True
                        cand_infos.append({
                            "path": rel_c,
                            "name": entry.name,
                            "url": _asset_url(str(entry)),
                            "size": st_c.st_size,
                            "mtime": int(st_c.st_mtime),
                            "hash_verified": c_verified,
                            "hash_mismatch": c_mismatch,
                        })
                    if cand_infos:
                        verified_cands = [c for c in cand_infos if c["hash_verified"]]
                        if verified_cands:
                            best = verified_cands[0]
                            ordered = verified_cands + [c for c in cand_infos if not c["hash_verified"]]
                            if best["path"] not in seen_ref_keys:
                                seen_ref_keys.add(best["path"])
                                references.append({
                                    "path": best["path"],
                                    "name": best["name"],
                                    "requested_name": target_name or best["name"],
                                    "url": best["url"],
                                    "exists": True,
                                    "matched_by_name": True,
                                    "hash_verified": True,
                                    "hash_mismatch": False,
                                    "requires_confirm": False,
                                    "ambiguous": False,
                                    "candidates": ordered,
                                })
                        elif len(cand_infos) == 1:
                            only = cand_infos[0]
                            if only["path"] not in seen_ref_keys:
                                seen_ref_keys.add(only["path"])
                                references.append({
                                    "path": only["path"],
                                    "name": only["name"],
                                    "requested_name": target_name or only["name"],
                                    "url": only["url"],
                                    "exists": True,
                                    "matched_by_name": True,
                                    "hash_verified": False,
                                    "hash_mismatch": bool(only["hash_mismatch"]),
                                    "requires_confirm": True,
                                    "ambiguous": False,
                                    "candidates": cand_infos,
                                })
                        else:
                            amb_key = f"ambiguous:{target_name}:{'|'.join(c['path'] for c in cand_infos)}"
                            if amb_key not in seen_ref_keys:
                                seen_ref_keys.add(amb_key)
                                references.append({
                                    "path": "",
                                    "name": target_name,
                                    "requested_name": target_name,
                                    "url": "",
                                    "exists": True,
                                    "matched_by_name": True,
                                    "hash_verified": False,
                                    "hash_mismatch": all(c["hash_mismatch"] for c in cand_infos),
                                    "requires_confirm": True,
                                    "ambiguous": True,
                                    "candidates": cand_infos,
                                })
                    else:
                        missing_references.append(target_name or text)
            return {
                "params": params.public_dict(),
                "raw": raw,
                "references": references,
                "missing_references": missing_references,
            }
        except Exception as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/estimate")
    async def estimate(request: Request):
        body = await request.json()
        provider = str(body.get("provider") or ("OpenAI" if str(body.get("model", "")).startswith("gpt-image-") else "Google"))
        item = estimate_cost(provider, str(body.get("model", "")), str(body.get("mode", "standard")),
                             str(body.get("size", "1K")), quality=str(body.get("quality") or "auto"))
        result = item.to_dict()
        if provider in ('OpenAI', 'Google') and state.services.public()[provider]['custom']:
            result.update(amount_usd=None, display='待核算', basis='自定义服务按第三方账单结算。')
        return result

    @app.get("/api/last_params")
    async def last_params():
        try:
            params = load_last_params()
            return {"exists": True, "params": params.public_dict()}
        except (FileNotFoundError, ValueError):
            return {"exists": False, "params": None}

    @app.post("/api/openai-size")
    async def openai_size(request: Request):
        body = await request.json()
        try:
            model = str(body.get("model") or "gpt-image-2.6-sunburst")
            ar = parse_explicit_aspect_ratio(body.get("aspect_ratio", ""), model)
            sz = parse_explicit_image_size(body.get("image_size", "1K"), model)
            return {"size": openai_image_size(ar, sz)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post("/api/generate")
    async def generate(request: Request):
        body = await dispatch_body(request)
        try:
            include_history = parse_explicit_bool(body.get('include_history'), 'include_history')
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        prompt = str(body.get("prompt", "")).strip()
        params = _public_params(body.get("params", {}), prompt)
        refs = _normalize_refs(body.get("images", []))
        params.extra["user_images"] = refs
        from .ui import validate_attachments
        try:
            validate_attachments(params, refs, has_chat_history=include_history)
        except Exception as exc:
            raise HTTPException(400, str(exc)) from None
        if not prompt and not refs and params.nano_banana_task not in {"MASK_EDIT", "UPSCALE"}:
            raise HTTPException(400, "请输入 Prompt 或上传参考图")
        session_id = str(body.get("session_id") or "")
        if not session_id:
            session_id = state.new_session()["id"]
            state.root.joinpath("exports", session_id).mkdir(parents=True, exist_ok=True)
        state._meta(session_id)
        google_key, openai_key = str(body.get("google_key", "")), str(body.get("openai_key", ""))
        request_mode = str(body.get("request_mode") or "auto")
        if request_mode not in {"auto", "background", "batch"}:
            raise HTTPException(422, "request_mode 只能是 auto / background / batch")
        if request_mode == "batch":
            raise HTTPException(422, "Batch 必须先保存为队列任务组并在「智能队列」选中后提交，不能从主输入框直接发送。")
        provider = "OpenAI" if params.model_name.startswith("gpt-image-") else "Google"
        if params.extra.get("openai_mask_path") or params.extra.get("openai_mask_target"):
            if provider != "OpenAI":
                raise HTTPException(422, "蒙版只适用于 OpenAI GPT Image 即时编辑")
            _normalize_mask_fields(params, refs)
        explicit_background = request_mode == "background"
        profile = service_for(provider, body, remote=explicit_background)
        if profile and include_history:
            raise HTTPException(422, '请关闭携带历史消息，避免把之前的会话发送给第三方。')
        vertex_only = bool(os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()) and not google_api_key(google_key)
        auto_background = (profile is None and request_mode == "auto" and params.model_name == NANO_BANANA_3_MODEL
                           and not include_history and not vertex_only and not background_limit(params, refs))
        if explicit_background and include_history:
            raise HTTPException(422, "Background 入口不携带历史消息；如需历史请切回即时。")
        if explicit_background and provider == "Google" and params.model_name != NANO_BANANA_3_MODEL:
            raise HTTPException(422, "Google Background 只支持 gemini-nano-banana-3；其他模型请即时生成或使用 Batch。")
        # Same-price automatic server background only for Google NB3 independent sends.
        if explicit_background or auto_background:
            try:
                job = state.runtime.submit("background", params, references=refs, google_key=google_key,
                                           openai_key=openai_key)
            except Exception as exc:
                raise HTTPException(400, str(exc)) from None
            state.register_pending(session_id, job, params, refs)
            return {"kind": "job", "job": _job_public(job), "session": state.session(session_id, create=False)}
        raw_history = state._meta(session_id)["raw"] if include_history else []
        response_content: dict[str, Any] = {}
        kwargs = {"response_content": response_content} if params.model_name == NANO_BANANA_3_MODEL else {}
        try:
            if profile:
                text, images = await asyncio.to_thread(state.generation.generate, '', params, [], refs,
                                                       service_profile=profile)
            elif provider == "OpenAI":
                # Genuine native async network call, same direct Images price.
                text, images = await call_openai_direct_async(openai_key, params, raw_history, refs)
            else:
                text, images = await asyncio.to_thread(
                    state.generation.generate, google_key, params, raw_history, refs, openai_key, **kwargs)
        except Exception as exc:
            if isinstance(exc, OpenAIAmbiguousError):
                raise HTTPException(500, str(exc)) from None
            if isinstance(exc, ValueError):
                raise HTTPException(400, str(exc)) from None
            if isinstance(exc, httpx.ReadTimeout):
                detail = "请求已发出后读取超时（ReadTimeout），结果未知、可能已计费；未自动重试。请先核对再决定是否手动重发。"
            elif isinstance(exc, (httpx.ReadError, httpx.RemoteProtocolError)):
                detail = f"请求已发出后读取中断（{type(exc).__name__}），结果未知、可能已计费；未自动重试。请先核对再决定是否手动重发。"
            elif isinstance(exc, httpx.ConnectTimeout):
                detail = "连接建立超时（ConnectTimeout），请求尚未发出，可稍后重试。"
            else:
                detail = exception_detail(exc)
            raise HTTPException(500, detail) from None
        if not text and images:
            text = "Image generated."
        raw_add = [{"role": "user", "text": prompt, "images": refs, "nano_banana_task": params.nano_banana_task}]
        message = {"role": "model", "text": text, "images": images}
        if response_content:
            # Persist image bytes and thought signatures in the SDK's reversible JSON encoding.
            from google.genai import types
            message["gemini_content"] = types.Content.model_validate(response_content).model_dump(
                mode="json", exclude_none=True)
        raw_add.append(message)
        state.append_direct(session_id, prompt, params, refs, text, images, raw_add)
        return {"kind": "reply", "text": text, "images": images, "session": state.session(session_id, create=False)}

    @app.post("/api/tasks/background")
    async def background(request: Request):
        body = await dispatch_body(request)
        if "operation_id" in body and not isinstance(body["operation_id"], str):
            raise HTTPException(422, "operation_id 必须为字符串")
        params = _public_params(body.get("params") or body, str(body.get("prompt", "")))
        service_for('OpenAI' if params.model_name.startswith('gpt-image-') else 'Google', body, remote=True)
        refs = _normalize_refs(body.get("images", []))
        params.extra["user_images"] = refs
        from .ui import validate_attachments
        try:
            validate_attachments(params, refs)
            if not str(params.prompt or "").strip() and not refs:
                raise ValueError("请输入 Prompt 或上传参考图")
            job = state.runtime.submit("background", params, references=refs,
                                       operation_id=body.get("operation_id"),
                                       google_key=str(body.get("google_key", "")), openai_key=str(body.get("openai_key", "")))
            return {"job": _job_public(job), "message": state.runtime.last_message}
        except OperationConflict as exc:
            raise HTTPException(409, str(exc)) from None
        except Exception as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/api/tasks")
    async def tasks():
        return {"tasks": [_job_public(j) for j in state.runtime.store.list_public(100)],
                "table": state.runtime.task_text(), "startup": state.runtime.startup_banner(),
                "ledger": get_ledger().summary()}

    @app.get("/api/tasks/{job_id}")
    async def task(job_id: str):
        job = state.runtime.store.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        return {"job": _job_public(job)}

    @app.post("/api/tasks/{job_id}/stop")
    async def stop_task(job_id: str):
        job = state.runtime.store.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        stopped, message = state.runtime.stop_local(job_id)
        for sid in list(state.live):
            try:
                state.sync_pending(sid)
            except Exception as exc:
                print(f"[WARN] Stop sync_pending({sid}) failed: {exc}", flush=True)
        return {"job": _job_public(stopped or job), "message": message}

    @app.post("/api/tasks/{job_id}/resume-stopped")
    async def resume_stopped_task(job_id: str, request: Request):
        body = await dispatch_body(request)
        try:
            message = state.runtime.resume_stopped(job_id, str(body.get("google_key", "")),
                                                   str(body.get("openai_key", "")))
            for sid in list(state.live):
                try:
                    state.sync_pending(sid)
                except Exception as exc:
                    print(f"[WARN] Resume sync_pending({sid}) failed: {exc}", flush=True)
            return {"job": _job_public(state.runtime.store.get(job_id)), "message": message}
        except Exception as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/tasks/resume")
    async def resume(request: Request):
        body = await dispatch_body(request)
        message = state.runtime.resume_pending(str(body.get("google_key", "")), str(body.get("openai_key", "")))
        return {"message": message, "startup": state.runtime.startup_banner()}

    @app.post("/api/tasks/query")
    async def query(request: Request):
        body = await dispatch_body(request)
        try:
            refetch_missing = parse_explicit_bool(body.get("refetch_missing"), "refetch_missing", default=False)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        try:
            job = await asyncio.to_thread(state.runtime.query, str(body.get("provider", "Google")), str(body.get("mode", "background")),
                                      str(body.get("remote_id", "")), google_key=str(body.get("google_key", "")),
                                      openai_key=str(body.get("openai_key", "")), model=str(body.get("model", "")),
                                      refetch_missing=refetch_missing)
            for sid in list(state.live):
                try:
                    state.sync_pending(sid)
                except Exception as exc:
                    print(f"[WARN] Query sync_pending({sid}) failed: {exc}", flush=True)
            return {"job": _job_public(job), "message": state.runtime.last_message}
        except Exception as exc:
            raise HTTPException(400, str(exc)) from None

    def queue_payload() -> dict[str, Any]:
        state.queue.sync_batch_jobs(state.runtime.store)
        state.save_queue()
        groups = []
        for index, group in enumerate(state.queue.snapshot(), 1):
            custom_service = group.get('service_revision', 'official') != 'official'
            batch_costs = []
            standard_costs = []
            item_details = []
            for item in group.get("items", []):
                p = item["params"]
                provider_name = "OpenAI" if p.model_name.startswith("gpt-image-") else "Google"
                is_nb3 = p.model_name == NANO_BANANA_3_MODEL
                quality = str(p.extra.get("openai_quality") or "auto") if provider_name == "OpenAI" else "auto"
                ratio_short = '自动' if aspect_key(p.aspect_ratio) == 'auto' else aspect_key(p.aspect_ratio)
                if provider_name == "OpenAI":
                    try:
                        pixels = openai_image_size(p.aspect_ratio, p.image_size)
                        if group.get('ratio_only'):
                            pixels = f'{ratio_short} · 服务商决定像素'
                    except ValueError:
                        pixels = "不兼容"
                else:
                    custom = re.fullmatch(r"([1-9]\d{0,4})\s*[xX×]\s*([1-9]\d{0,4})", str(p.image_size or ""))
                    if custom:
                        pixels = f'{custom.group(1)}×{custom.group(2)}'
                    elif is_nb3 and p.nano_banana_task in ('UPSCALE', 'MASK_EDIT'):
                        pixels = '跟随原图比例'
                    else:
                        dims = None if group.get('grsai') else google_pixels(p.model_name, p.image_size, ratio_short)
                        pixels = f'{p.image_size} ({ratio_short})' + (f' · 参考 {dims}' if dims else '')
                est_batch = estimate_cost(provider_name, p.model_name, "batch", p.image_size, quality=quality)
                est_std = estimate_cost(provider_name, p.model_name, "standard", p.image_size, quality=quality)
                batch_costs.append(est_batch.amount_usd)
                standard_costs.append(est_std.amount_usd)
                item_details.append({
                    "index": len(item_details) + 1, "status": item.get("status"), "prompt": p.prompt,
                    "model": p.model_name, "provider": provider_name, "image_size": 'auto' if provider_name == 'OpenAI' and ratio_short == '自动' else p.image_size,
                    "aspect_ratio": ratio_short, "thinking": p.nano_banana_thinking if is_nb3 else None,
                    "task": p.nano_banana_task if is_nb3 else None,
                    "nb3_background": p.nano_banana_background if is_nb3 else None,
                    "enable_search": bool(p.enable_search),
                    "search_images": bool(p.nano_banana_search_images) if is_nb3 else False,
                    "attachment_count": len(group.get("ref_images") or []),
                    "pixels": pixels, "n": int(p.extra.get("openai_n") or 1) if provider_name == "OpenAI" else 1,
                    "quality": quality if provider_name == "OpenAI" else None,
                    "format": str(p.extra.get("openai_format") or "png") if provider_name == "OpenAI" else None,
                    "background": str(p.extra.get("openai_background") or "auto") if provider_name == "OpenAI" else None,
                    "compression": p.extra.get("openai_compression") if provider_name == "OpenAI" else None,
                    "billing_mode": "Batch", "estimate_usd": est_batch.amount_usd,
                    "estimate_display": est_batch.display, "estimate_basis": est_batch.basis,
                    "standard_estimate_usd": est_std.amount_usd,
                    "standard_estimate_display": est_std.display,
                    "error": item.get("error", ""),
                    "images": [{"path": img, "url": _asset_url(img)} for img in (item.get("images") or []) if Path(img).is_file()],
                })
            if custom_service:
                batch_costs.clear()
                standard_costs.clear()
                for detail in item_details:
                    detail.update(billing_mode='custom', estimate_usd=None, standard_estimate_usd=None,
                                  estimate_display='待核算', standard_estimate_display='待核算', estimate_basis='以第三方账单为准')
            total_batch = round(sum(batch_costs), 8) if batch_costs and all(v is not None for v in batch_costs) else None
            total_standard = round(sum(standard_costs), 8) if standard_costs and all(v is not None for v in standard_costs) else None
            raw_images: list[str] = []
            seen_img_keys: set[str] = set()
            for candidate in list(group.get("batch_result_images", [])) + [
                i for item in group.get("items", []) for i in item.get("images", [])
            ]:
                if not candidate or not Path(candidate).is_file():
                    continue
                norm_key = os.path.normcase(str(Path(candidate).resolve()))
                if norm_key not in seen_img_keys:
                    seen_img_keys.add(norm_key)
                    raw_images.append(candidate)
            bp = group["base_params"]
            bp_provider = "OpenAI" if bp.model_name.startswith("gpt-image-") else "Google"
            bp_is_nb3 = bp.model_name == NANO_BANANA_3_MODEL
            bp_ratio = '自动' if aspect_key(bp.aspect_ratio) == 'auto' else aspect_key(bp.aspect_ratio)
            attachments_meta = []
            for ref in (group.get("ref_images") or []):
                rp = Path(ref)
                attachments_meta.append({
                    "path": ref,
                    "name": rp.name,
                    "url": _asset_url(ref) if rp.is_file() else "",
                    "exists": rp.is_file(),
                })
            md_dir = str(group.get("md_dir") or "").strip()
            md_download = ""
            if md_dir:
                md_file = (Path(md_dir) / "chat.md").resolve()
                if md_file.is_relative_to((state.root / "exports").resolve()) and md_file.is_file():
                    md_download = f"/api/queue/{quote(str(group['id']), safe='')}/chat.md"
            groups.append({
                "display": index, "id": group["id"], "status": group["status"],
                "service_label": group.get('service_label', '官方'),
                "service_revision": group.get('service_revision', 'official'),
                "status_label": STATUS_LABELS.get(group["status"], group["status"]),
                "prompt": group["prompt"], "done": group["done_count"], "total": group["total_count"],
                "result_count": group["result_count"], "error": group.get("error_msg", ""),
                "processed_count": group.get("processed_count", group["done_count"]),
                "succeeded_count": group.get("succeeded_count", group["done_count"]),
                "failed_count": group.get("failed_count", 0),
                "missing_count": group.get("missing_count", 0),
                "batch_summary": group.get("batch_summary") if isinstance(group.get("batch_summary"), dict) else {},
                "md_dir": md_dir,
                "md_download": md_download,
                "batch_job_id": group.get("batch_job_id"), "batch_remote_status": group.get("batch_remote_status", ""),
                "batch_remote_id": group.get("batch_remote_id", ""),
                "batch_job_status": group.get("batch_job_status", ""),
                "batch_poll_attempts": int(group.get("batch_poll_attempts") or 0),
                "batch_updated_at": group.get("batch_updated_at", ""),
                "batch_next_check_at": float(group.get("batch_next_check_at") or 0.0),
                "batch_live_error": group.get("batch_live_error", ""),
                "model": bp.model_name,
                "provider": bp_provider,
                "image_size": 'auto' if bp_provider == 'OpenAI' and bp_ratio == '自动' else bp.image_size,
                "aspect_ratio": bp_ratio,
                "strategy": group.get("strategy", ""),
                "enable_search": bool(bp.enable_search),
                "nano_banana_task": bp.nano_banana_task if bp_is_nb3 else None,
                "nano_banana_background": bp.nano_banana_background if bp_is_nb3 else None,
                "nano_banana_thinking": bp.nano_banana_thinking if bp_is_nb3 else None,
                "nano_banana_search_images": bool(bp.nano_banana_search_images) if bp_is_nb3 else False,
                "openai_quality": str(bp.extra.get("openai_quality") or "auto") if bp_provider == "OpenAI" else None,
                "system_instruction": bp.system_instruction or "",
                "attachments": attachments_meta,
                "attachment_count": len(attachments_meta),
                "images": [{"path": p, "url": _asset_url(p)} for p in raw_images if Path(p).is_file()],
                "created_at": group.get("created_at"), "total_price_usd": total_batch,
                "estimate_usd": total_batch, "standard_estimate_usd": total_standard,
                "queue_mode": group.get("queue_mode", "repeat"),
                "item_details": item_details,
            })
        return {"groups": groups, "log": state.queue.log_text(), "gallery": [
            {"path": p, "url": _asset_url(p)} for p in state.queue.gallery_paths()]}

    @app.get("/api/queue")
    async def queue_get():
        return queue_payload()

    @app.get("/api/queue/{group_id}/chat.md")
    async def queue_group_download(group_id: str):
        state.queue.sync_batch_jobs(state.runtime.store)
        state.save_queue()
        group = state.queue.get_group(group_id)
        if not group or not group.get("md_dir"):
            raise HTTPException(404, "该任务组尚未生成 Markdown 日志")
        path = (Path(group["md_dir"]) / "chat.md").resolve()
        if not path.is_relative_to((state.root / "exports").resolve()) or not path.is_file():
            raise HTTPException(404, "任务组 Markdown 不存在")
        return FileResponse(path, media_type="text/markdown", filename=f"{group['id']}_chat.md")

    @app.post("/api/queue/groups")
    async def queue_add(request: Request):
        body = await request.json()
        queue_mode = str(body.get("queue_mode", "repeat"))
        prompt_lines = None
        if queue_mode == "prompts":
            prompt_lines = [str(line).strip() for line in str(body.get("prompts", "")).splitlines() if str(line).strip()]
            if not prompt_lines:
                raise HTTPException(400, "多提示词任务包每行需要一条非空 Prompt")
            base_prompt = prompt_lines[0]
        else:
            queue_mode = "repeat"
            base_prompt = str(body.get("prompt", ""))
            if not base_prompt.strip():
                raise HTTPException(400, "重复抽卡需要一个 Prompt；多行文本仍视为同一个 Prompt。")
        params = _public_params(body.get("params", {}), base_prompt)
        profile = service_for('OpenAI' if params.model_name.startswith('gpt-image-') else 'Google', body)
        refs = _normalize_refs(body.get("images", []))
        from .ui import validate_attachments
        try:
            validate_attachments(params, refs)
            if params.model_name.startswith("gpt-image-"):
                validate_openai_mode_options(params, "batch")
            count = 1 if prompt_lines is not None else max(1, min(32, int(body.get("count", 1))))
            state.queue.submit_group(
                prompt=params.prompt if prompt_lines is None else "多提示词任务包",
                ref_images=refs, batch_count=count,
                strategy="仅参数变化" if prompt_lines is not None else str(body.get("strategy", "随机种子扰动")),
                base_params=params,
                param_arrays={k: str((body.get("param_arrays") or {}).get(k, "")) for k in (
                    "aspect_ratio", "image_size", "enable_search", "temperature", "top_p", "top_k",
                    "max_output_tokens", "nano_banana_task", "nano_banana_background",
                    "nano_banana_thinking", "nano_banana_search_images")},
                api_key='' if profile else str(body.get("google_key", "")),
                openai_api_key='' if profile else str(body.get("openai_key", "")),
                prompts=prompt_lines, service_profile=profile,
            )
            data = queue_payload()
            return data
        except Exception as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/queue/{group_id}/action")
    async def queue_action(group_id: str, request: Request):
        body = await dispatch_body(request)
        action = str(body.get("action", ""))
        if action == "resume":
            try:
                group = state.queue.get_group(group_id)
                if not group:
                    raise ValueError("任务组不存在；请重新选择")
                model = group["base_params"].model_name
                provider = "OpenAI" if model.startswith("gpt-image-") else "Google"
                profile = service_for(provider, body, group=group)
                current_key, explicit_in_body = (None, False) if profile else _resolve_queue_credential(provider, body, group)
                raw_conc = body.get("concurrency")
                concurrency = int(raw_conc) if raw_conc not in (None, "") else None
                state.queue.start_group(
                    group_id,
                    google_key=str(body.get("google_key") or "").strip() if (provider == "Google" and explicit_in_body) else None,
                    openai_key=str(body.get("openai_key") or "").strip() if (provider == "OpenAI" and explicit_in_body) else None,
                    explicit_google=(provider == "Google" and explicit_in_body),
                    explicit_openai=(provider == "OpenAI" and explicit_in_body),
                    resolved_key=current_key,
                    service_profile=profile,
                    concurrency=concurrency,
                )
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from None
        elif action == "skip_item":
            state.queue.skip_item(group_id)
        elif action == "skip_group":
            state.queue.skip_group(group_id)
        elif action == "abort":
            state.queue.abort()
        elif action == "delete":
            state.queue.delete_group(group_id)
        else:
            raise HTTPException(400, "未知队列操作")
        return queue_payload()

    @app.post("/api/queue/{group_id}/batch")
    async def queue_batch(group_id: str, request: Request):
        body = await dispatch_body(request)
        draft = state.queue.get_group(group_id)
        if draft:
            provider = 'OpenAI' if draft['base_params'].model_name.startswith('gpt-image-') else 'Google'
            service_for(provider, body, group=draft, remote=True)
        group = state.queue.claim_for_batch(group_id)
        if group is None:
            raise HTTPException(409, "只能把等待中且已保存的任务组提交为 Batch；运行中或已提交的组不会重复发送。")
        try:
            items = [GenerationParams.from_dict(item["params"].public_dict()) for item in group["items"]]
            model = group["base_params"].model_name
            provider = "OpenAI" if model.startswith("gpt-image-") else "Google"
            current_key, explicit_in_body = _resolve_queue_credential(provider, body, group)
            if provider == "OpenAI":
                google_key, openai_key = "", current_key
            else:
                google_key, openai_key = current_key, ""
            job = state.runtime.submit("batch", items[0], prepared_params=items,
                                       references=group["ref_images"], google_key=google_key,
                                       openai_key=openai_key,
                                       queue_mode=group.get("queue_mode", "repeat"),
                                       batch_count=group.get("total_count", len(items)),
                                       strategy=group.get("strategy", "仅参数变化"),
                                       base_prompt=group.get("prompt", ""),
                                       base_params=group.get("base_params"))
        except Exception as exc:
            state.queue.release_batch_claim(group["id"], str(exc))
            raise HTTPException(400, str(exc)) from None
        if explicit_in_body:
            if provider == "OpenAI":
                state.queue.update_group_credentials(group["id"], openai_key=str(body.get("openai_key") or "").strip())
            else:
                state.queue.update_group_credentials(group["id"], google_key=str(body.get("google_key") or "").strip())
        state.queue.mark_batch_submitted(group["id"], job["id"])
        data = queue_payload()
        data["submitted_job"] = _job_public(job)
        data["message"] = f"已将任务组 {group['id']} 提交为 Batch / {model}；组已锁定，不会重复普通执行。"
        return data

    @app.post("/api/plugins/gif/convert")
    async def gif_convert(request: Request):
        body = await request.json()
        src_path = _safe_relative(str(body.get("path", "")))
        if not src_path.is_file():
            raise HTTPException(400, "请先上传精灵图（Sprite Sheet）图片")
        try:
            rows = int(body.get("rows", 1))
            cols = int(body.get("cols", 1))
            duration = int(body.get("duration", 100))
            loop = bool(body.get("loop", True))
        except (TypeError, ValueError):
            raise HTTPException(422, "行数、列数、帧间隔必须是整数") from None
        if not (1 <= rows <= 64 and 1 <= cols <= 64):
            raise HTTPException(422, "行数和列数必须在 1–64 之间")
        if not (10 <= duration <= 10000):
            raise HTTPException(422, "帧间隔必须在 10–10000 ms 之间")
        process_sprite_sheet, _ = _load_plugin_modules()

        def _run() -> dict[str, Any]:
            with Image.open(src_path) as image:
                image.load()
                width, height = image.size
                out_path = process_sprite_sheet(image.copy(), rows, cols, duration, loop)
            if not out_path:
                raise ValueError("GIF 转换失败")
            out_abs = Path(out_path).resolve()
            actual_duration = duration
            actual_frames = rows * cols
            with Image.open(out_abs) as saved_gif:
                actual_frames = getattr(saved_gif, "n_frames", rows * cols)
                info_dur = saved_gif.info.get("duration")
                if info_dur is not None and int(info_dur) > 0:
                    actual_duration = int(info_dur)
            actual_fps = round(1000.0 / actual_duration, 2) if actual_duration > 0 else 0.0
            rel = out_abs.relative_to(state.root.resolve()).as_posix()
            return {
                "path": rel,
                "url": _asset_url(str(out_abs)),
                "filename": out_abs.name,
                "frames": actual_frames,
                "frame_width": width // cols,
                "frame_height": height // rows,
                "duration": actual_duration,
                "actual_duration": actual_duration,
                "requested_duration": duration,
                "actual_fps": actual_fps,
                "duration_rounded": actual_duration != duration,
                "loop": loop,
            }

        try:
            return await asyncio.to_thread(_run)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except Exception as exc:
            raise HTTPException(500, f"GIF 转换失败：{exc}") from None

    @app.get("/api/plugins/png-optimizer/status")
    async def png_optimizer_status():
        return state.png_optimizer.snapshot()

    @app.post("/api/plugins/png-optimizer/start")
    async def png_optimizer_start(request: Request):
        body = await request.json()
        try:
            return state.png_optimizer.start(
                folders=body.get("folders", "outputs"),
                recursive=bool(body.get("recursive", True)),
                unmarked=bool(body.get("unmarked", False)),
                reoptimize=bool(body.get("reoptimize", False)),
                watch=bool(body.get("watch", False)),
                jobs=int(body.get("jobs", 1)),
                level=int(body.get("level", 2)),
                threshold=float(body.get("threshold", 30.0)),
                hard_limit=float(body.get("hard_limit", 0.0) or 0.0),
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except Exception as exc:
            raise HTTPException(500, f"启动 PNG 无损优化失败：{exc}") from None

    @app.post("/api/plugins/png-optimizer/stop")
    async def png_optimizer_stop():
        return state.png_optimizer.stop()

    @app.get("/api/events")
    async def events(request: Request):
        def build_event(last):
            # Keep the previous digest only, never a second task list per connection.
            snapshot = {"type": "snapshot", "tasks": [_job_public(j) for j in state.runtime.store.list_public(100)],
                        "queue": queue_payload(), "total_usd": get_ledger().total_usd(),
                        "ledger": get_ledger().summary(), "startup": state.runtime.startup_banner(),
                        "png_optimizer": state.png_optimizer.snapshot()}
            stable = {**snapshot, "queue": {k: v for k, v in snapshot["queue"].items() if k != "log"}}
            digest = hashlib.sha256()
            for part in json.JSONEncoder(ensure_ascii=False, sort_keys=True, default=str).iterencode(stable):
                digest.update(part.encode('utf-8'))
            fingerprint = digest.digest()
            if fingerprint == last:
                return last, ': keepalive\n\n'
            payload = json.dumps(snapshot, ensure_ascii=False, default=str)
            return fingerprint, f'event: snapshot\ndata: {payload}\n\n'

        async def stream():
            last = None
            while True:
                if await request.is_disconnected():
                    return
                for sid in list(state.live):
                    try:
                        state.sync_pending(sid)
                    except Exception as exc:
                        print(f"[WARN] SSE sync_pending({sid}) failed: {exc}", flush=True)
                try:
                    last, chunk = build_event(last)
                except MemoryError:
                    # Retain the client's last valid view. Never change job state or resubmit.
                    print('[WARN] SSE 内存不足，跳过本次快照，5 秒后重试。', flush=True)
                    yield ': snapshot delayed\n\n'
                    await asyncio.sleep(5)
                    continue
                yield chunk
                del chunk
                await asyncio.sleep(1)
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    app.mount("/assets", StaticFiles(directory=str(WEB)), name="assets")
    return app


app: FastAPI | None = None
