"""Asynchronous provider clients and durable background / Batch job runtime.

Network work runs in daemon threads, each owning an asyncio loop and
httpx.AsyncClient. Gradio callbacks only enqueue/persist and return; timers read
SQLite. A restart never automatically re-POSTs an uncertain request.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import sqlite3
import stat
import threading
import time
from typing import Any
from uuid import uuid4

import httpx
from PIL import Image, UnidentifiedImageError
from google.genai import types

from .config import GEMINI_IMAGE_MODELS, NANO_BANANA_3_MODEL, NANO_BANANA_2_LITE_MODEL
from .costing import estimate_cost, get_ledger
from .diagnostics import event, operation_trace
from .nano_banana_3 import (
    LOSSLESS_TASKS, aspect_key, background_limit, build_interaction_body, google_api_key, interaction_payload_to_response,
    nano_banana_current_content,
)
from .openai_images import (is_openai_image_model, openai_image_size, _request_prompt,
                            openai_request_options, validate_openai_mode_options)
from .params import GenerationParams, is_custom_size, save_last_params
from .png_metadata import InvalidImageDataError, save_generated_image
from .png_integrity import validate_png_file
from .task_store import TERMINAL, TaskStore

GOOGLE = "https://generativelanguage.googleapis.com/v1beta"
GOOGLE_DOWNLOAD = "https://generativelanguage.googleapis.com/download/v1beta"
OPENAI = "https://api.openai.com/v1"
GOOGLE_HEADERS = {"Api-Revision": "2026-05-20"}
POLL_SECONDS = {"background": 15.0, "batch": 60.0}


def poll_delay(mode: str) -> float:
    env_name = "BANANA_POLL_BATCH_SECONDS" if mode == "batch" else "BANANA_POLL_BACKGROUND_SECONDS"
    raw = os.environ.get(env_name, "").strip()
    if raw:
        try:
            return max(5.0, float(raw))
        except ValueError:
            pass
    return POLL_SECONDS.get(mode, 15.0)


def exception_detail(exc: BaseException) -> str:
    """httpx timeouts often have an empty str(); never display a blank error."""
    text = str(exc).strip()
    if text:
        return text[:900]
    name = type(exc).__name__
    if isinstance(exc, httpx.TimeoutException):
        return f"网络读取超时（{name}）"
    if isinstance(exc, httpx.TransportError):
        return f"网络传输异常（{name}）"
    return name


class TaskInputError(ValueError):
    pass


class _Transient(Exception):
    pass


class _Fatal(RuntimeError):
    pass


def _provider(model: str) -> str:
    return "OpenAI" if is_openai_image_model(model) else "Google"


def _key(kind: str, explicit: str = "") -> str:
    if kind == "google":
        return google_api_key(explicit)
    value = (explicit or "").strip()
    if value:
        return value
    value = os.environ.get("OPENAI_API_KEY", "").strip()
    if kind == "openai" and not value:
        path = Path("OPENAI_API_KEY.txt")
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
    return value


def _auth(kind: str, key: str) -> dict[str, str]:
    if kind == "google":
        return {"x-goog-api-key": key, **GOOGLE_HEADERS, "Content-Type": "application/json"}
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _redact(message: Any, key: str) -> str:
    text = str(message or "")
    return text.replace(key, "[REDACTED]") if key else text


def _error_message(response: httpx.Response, key: str) -> str:
    try:
        payload = response.json()
        error = payload.get("error", payload) if isinstance(payload, dict) else payload
        if isinstance(error, dict):
            message = error.get("message") or error.get("detail") or json.dumps(error, ensure_ascii=False)
        else:
            message = str(error)
    except (ValueError, TypeError):
        message = response.text[:800]
    return _redact(message, key)[:1200]


async def _json(response: httpx.Response, key: str) -> dict[str, Any]:
    if response.status_code in {408, 409, 425, 429, 500, 502, 503, 504}:
        raise _Transient(f"HTTP {response.status_code}: {_error_message(response, key)}")
    try:
        body = response.json()
    except ValueError:
        raise RuntimeError(f"HTTP {response.status_code}: 非 JSON 响应") from None
    if response.status_code >= 400 or not isinstance(body, dict) or body.get("error"):
        raise _Fatal(f"HTTP {response.status_code}: {_error_message(response, key)}")
    return body


def _item_params(item: dict[str, Any], job: dict[str, Any]) -> GenerationParams:
    if item.get("params"):
        return GenerationParams.from_dict(item["params"])
    return GenerationParams.from_dict({"prompt": item.get("prompt", ""), "model_name": job["model"]})


def _save_images(images: list[dict[str, Any]], params: GenerationParams, job_id: str, api: str,
                 text: str = "") -> list[str]:
    paths: list[str] = []
    prefix = f"{params.model_name}_{job_id[:8]}"
    for index, image in enumerate(images, 1):
        encoded = image.get("data")
        if not encoded:
            continue
        data = base64.b64decode(encoded, validate=True)
        path = save_generated_image(
            data, Path("outputs") / f"{prefix}_{index:02}_{uuid4().hex[:6]}.png", params,
            api=api, response_mime=image.get("mime_type") or image.get("mimeType"),
            requested_mime="image/png",
        )
        paths.append(str(path))
    return paths


def _safe_file_token(token: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(token or "")).strip("_")
    return cleaned[:40] or "item"


def _local_image_state(path: Path, *, deep: bool = True) -> str:
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            return "unreadable"
        if not info.st_size:
            return "corrupt"
        if deep:
            if path.suffix.lower() == ".png":
                validate_png_file(path)
            else:
                with Image.open(path) as image:
                    image.load()
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    except (PermissionError, MemoryError, Image.DecompressionBombError):
        return "unreadable"
    except OSError as exc:
        # Pillow also uses OSError (without errno) for malformed image data.
        return "unreadable" if exc.errno is not None or path.suffix.lower() == ".png" else "corrupt"
    except (ValueError, SyntaxError, EOFError):
        return "corrupt"
    return "present"


def _save_images_checked(
    images: list[dict[str, Any]],
    params: GenerationParams,
    job_id: str,
    api: str,
    text: str = "",
    *,
    item_key: str = "",
    existing_paths: list[str] | None = None,
    image_slots: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Save images with deterministic per-(job, item, index) filenames and reuse intact files.

    Deterministic data errors (invalid Base64, corrupt/unrecognized image bytes) are returned
    as item-level error messages instead of aborting the whole batch.
    """
    paths: list[str] = []
    errors: list[str] = []
    prefix = f"{params.model_name}_{job_id[:8]}"
    item_part = f"_{_safe_file_token(item_key)}" if item_key else ""
    # JSON keys are one-based image numbers. Legacy success lists can have holes,
    # so only trust filenames that identify this job, item and original slot.
    slots = image_slots if image_slots is not None else {}
    previous = dict(slots)
    slots.clear()
    legacy_name = re.compile(re.escape(prefix + item_part) + r"_(\d+)(?:_[0-9a-f]{6})?(?:_original)?\.(?:png|jpg|webp)")
    for name in existing_paths or []:
        if not name:
            continue
        match = legacy_name.fullmatch(Path(name).name)
        if match:
            previous.setdefault(str(int(match[1])), name)
    for index, image in enumerate(images, 1):
        slot = str(index)
        base_target = Path("outputs") / f"{prefix}{item_part}_{index:02}.png"
        candidates = [Path(previous[slot])] if previous.get(slot) else []
        for ext in (".png", ".jpg", ".webp"):
            candidates.extend((base_target.with_suffix(ext), base_target.with_name(f"{base_target.stem}_original{ext}")))
        for candidate in dict.fromkeys(candidates):
            state = _local_image_state(candidate)
            if state == "unreadable":
                errors.append(f"第 {index} 张本地图像暂时不可读，未覆盖，请检查文件权限或占用。")
                break
            if state == "present" and str(candidate) not in paths:
                slots[slot] = str(candidate)
                paths.append(str(candidate))
                break
        if slot in slots or state == "unreadable":
            continue
        encoded = image.get("data")
        if not encoded:
            errors.append(f"第 {index} 张图像缺少 Base64 数据（data / b64_json）")
            continue
        try:
            if not isinstance(encoded, str):
                raise ValueError("图像 Base64 字段不是字符串")
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError, TypeError) as exc:
            errors.append(f"第 {index} 张图像 Base64 解码失败：{exc}")
            continue
        try:
            path = save_generated_image(
                data, base_target, params,
                api=api, response_mime=image.get("mime_type") or image.get("mimeType"),
                requested_mime="image/png",
            )
            slots[slot] = str(path)
            paths.append(str(path))
        except (UnidentifiedImageError, InvalidImageDataError, ValueError) as exc:
            errors.append(f"第 {index} 张图像数据无效：{exc}")
            continue
    return paths, errors


def inspect_local_results(job: dict[str, Any], *, deep: bool = True) -> dict[str, Any]:
    """Validate each unique file once. Push updates use stat only (deep=False)."""
    files = {state: [] for state in ("present", "missing", "corrupt", "unreadable")}
    affected = {state: {} for state in files if state != "present"}
    states: dict[str, str] = {}

    def record(value: Any, item: str = "") -> None:
        path = str(value or "").strip()
        if not path:
            return
        norm = os.path.normcase(os.path.abspath(path))
        if norm not in states:
            states[norm] = _local_image_state(Path(path), deep=deep)
            files[states[norm]].append(path)
        if item and states[norm] in affected:
            affected[states[norm]][item] = None

    summary = job.get("summary_json") if isinstance(job.get("summary_json"), dict) else {}
    summary_items = summary.get("items") if isinstance(summary.get("items"), list) else []
    for rec in summary_items:
        if not isinstance(rec, dict):
            continue
        for path in rec.get("images") or []:
            record(path, str(rec.get("custom_id") or rec.get("id", "")))
    for path in job.get("result_json") or []:
        record(path)
    return {
        "deep": deep, "recorded_count": len(states),
        **{f"{state}_count": len(paths) for state, paths in files.items()},
        **{f"{state}_files": paths for state, paths in files.items()},
        **{f"{state}_items": list(items) for state, items in affected.items()},
    }


def _google_batch_generation_config(params: GenerationParams) -> dict[str, Any]:
    if params.model_name == NANO_BANANA_3_MODEL:
        if params.nano_banana_task != "GENERATE" or is_custom_size(params.image_size):
            raise TaskInputError("NB3 Batch 仅支持 GENERATE 和标准尺寸，请使用即时生成。")
        if params.enable_search or params.nano_banana_search_images:
            raise TaskInputError("NB3 Batch 尚未确认支持网页搜索或图片搜索。请关闭两项搜索，或改用普通队列。")
        config: dict[str, Any] = {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {
                "imageSize": params.image_size,
                "background": params.nano_banana_background,
            },
            "responseFormat": {"image": {"mimeType": "IMAGE_PNG"}},
            "thinkingConfig": {"thinkingLevel": params.nano_banana_thinking},
        }
        if aspect_key(params.aspect_ratio) != 'auto':
            config["imageConfig"]["aspectRatio"] = aspect_key(params.aspect_ratio)
        return config
    image_size = "1024px" if params.model_name == NANO_BANANA_2_LITE_MODEL else params.image_size
    config = {
        "responseModalities": ["TEXT", "IMAGE"],
        "imageConfig": {} if params.model_name == 'gemini-2.5-flash-image' else {"imageSize": image_size},
        "responseFormat": {"image": {"mimeType": "IMAGE_PNG"}},
        "temperature": params.temperature, "topP": params.top_p, "topK": params.top_k,
        "maxOutputTokens": params.max_output_tokens,
    }
    if aspect_key(params.aspect_ratio) != 'auto':
        config['imageConfig']['aspectRatio'] = aspect_key(params.aspect_ratio)
    if params.enable_search:
        config["tools"] = [{"googleSearch": {}}]
    return config


def google_batch_request(params: GenerationParams, references: list[str]) -> dict[str, Any]:
    config = _google_batch_generation_config(params)
    parts: list[dict[str, Any]] = []
    text = params.prompt.strip()
    if params.system_instruction.strip():
        text = params.system_instruction.strip() + "\n\n" + text
    parts.append({"text": text or "Create an image using the supplied references."})
    for path in references:
        p = Path(path)
        if not p.is_file():
            raise TaskInputError(f"参考图不存在：{path}")
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        if not mime.startswith("image/"):
            raise TaskInputError(f"Batch 参考文件不是图片：{path}")
        parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(p.read_bytes()).decode("ascii")}})
    return {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": config}


def _openai_input(params: GenerationParams, references: list[str]) -> str | list[dict[str, Any]]:
    prompt = params.prompt.strip() or "Create an image using the supplied references."
    if params.system_instruction.strip():
        prompt = params.system_instruction.strip() + "\n\n" + prompt
    if not references:
        return prompt
    content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
    for path in references:
        p = Path(path)
        if not p.is_file():
            raise TaskInputError(f"参考图不存在：{path}")
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        if not mime.startswith("image/"):
            raise TaskInputError(f"Responses 参考文件不是图片：{path}")
        if p.stat().st_size > 50 * 1024 * 1024:
            raise TaskInputError(f"参考图必须小于 50 MB：{path}")
        data = base64.b64encode(p.read_bytes()).decode("ascii")
        content.append({"type": "input_image", "image_url": f"data:{mime};base64,{data}"})
    return [{"role": "user", "content": content}]


def openai_background_request(params: GenerationParams, references: list[str],
                              host_model: str) -> dict[str, Any]:
    size = openai_image_size(params.aspect_ratio, params.image_size)
    quality = openai_request_options(params)["quality"]
    tool: dict[str, Any] = {
        "type": "image_generation", "model": params.model_name,
        "size": size, "quality": quality,
        "output_format": "png",
    }
    body: dict[str, Any] = {
        "model": host_model, "input": _openai_input(params, references), "tools": [tool],
        "tool_choice": {"type": "image_generation"}, "background": True, "store": True,
    }
    # Only mainline eligible models accept the discounted windows. Never attach
    # the 2h/8h window here or apply a discount to image output tokens.
    return body


def _safe_body_log(body: dict[str, Any]) -> dict[str, Any]:
    """Return metadata suitable for the diagnostic log (no inline base64)."""
    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            if value.get("type") in {"image", "input_image"}:
                return {"type": value.get("type"), "omitted": True}
            return {k: scrub(v) for k, v in value.items() if k not in {"data", "image_url", "result"}}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        if isinstance(value, str) and len(value) > 1000:
            return f"<{len(value)} chars omitted>"
        return value
    return scrub(body)


class TaskRuntime:
    def __init__(self, store: TaskStore | None = None) -> None:
        if store is not None:
            self.store = store
        else:
            try:
                self.store = TaskStore()
            except sqlite3.OperationalError as exc:
                # Some portable/test sessions run under a restricted app-data
                # ACL. Keep a predictable per-working-directory fallback.
                fallback = Path.cwd() / ".banana_studio_tasks.sqlite3"
                print(f"[WARN] Task state directory unavailable ({exc}); using {fallback}", flush=True)
                self.store = TaskStore(fallback)
        self._lock = threading.RLock()
        self._allowed: set[str] = set()
        self._threads: dict[str, threading.Thread] = {}
        self._stop = threading.Event()
        self.last_message = ""
        self.on_job_terminal: Any = None

    def _notify_terminal(self, job_id: str) -> None:
        callback = self.on_job_terminal
        if callback is None:
            return
        try:
            callback(job_id)
        except Exception as exc:
            print(f"[WARN] Failed to run terminal hook for {job_id[:8]}: {exc}", flush=True)

    def unconfirmed_pending(self) -> list[dict[str, Any]]:
        """Return pending jobs that have not yet been explicitly confirmed/resumed."""
        with self._lock:
            pending = self.store.pending()
            result: list[dict[str, Any]] = []
            for job in pending:
                jid = job["id"]
                thread = self._threads.get(jid)
                if jid in self._allowed or (thread is not None and thread.is_alive()):
                    continue
                result.append(job)
            return result

    def startup_banner(self) -> str:
        """Banner text for Web UI (without leading ⚠ icon); empty once confirmed."""
        pending = self.unconfirmed_pending()
        if not pending:
            return ""
        known = sum(bool(job.get("remote_id")) for job in pending)
        unknown = len(pending) - known
        return (f"启动发现 {len(pending)} 个未完成任务（{known} 个已有远端 ID，可确认后恢复；"
                f"{unknown} 个提交结果未知，绝不自动重发）。")

    # ---- lifecycle / queries used by Gradio ---------------------------------
    def startup_text(self) -> str:
        pending = self.unconfirmed_pending()
        if not pending:
            return "当前没有未完成任务。任务与计费记录均保存在本机。"
        known = sum(bool(job.get("remote_id")) for job in pending)
        unknown = len(pending) - known
        return (f"⚠ 启动发现 {len(pending)} 个未完成任务（{known} 个已有远端 ID，可确认后恢复；"
                f"{unknown} 个提交结果未知，绝不自动重发）。")

    def resume_pending(self, google_key: str = "", openai_key: str = "") -> str:
        """Explicit user confirmation: poll known IDs, quarantine unknown ones."""
        pending = self.store.pending()
        if not pending:
            self.last_message = "没有需要恢复的未完成任务。"
            return self.last_message
        resumed = quarantined = 0
        resumed_items: list[dict[str, Any]] = []
        for job in pending:
            if job.get("remote_id"):
                self.store.update(job["id"], status="submitted" if job["status"] != "running" else "running",
                                  next_check_at=time.time(), error="")
                self._allowed.add(job["id"])
                resumed += 1
                resumed_items.append({"id": job["id"][:8], "provider": job["provider"],
                                      "mode": job["mode"], "remote_id": job["remote_id"]})
            elif job["id"] not in self._threads:
                self.store.update(job["id"], status="unknown", finished_at=job.get("finished_at") or self._now(),
                                  error="提交响应未确认，未自动重发；如有日志 ID，请用“手动查询”。")
                quarantined += 1
        with operation_trace("Studio", "resume"):
            event("RESUME", resumed=resumed, quarantined=quarantined, jobs=resumed_items)
        for job in self.store.pending():
            if job["id"] in self._allowed:
                key_kind = "google" if job["provider"] == "Google" else "openai"
                self._start(job["id"], _key(key_kind, google_key if key_kind == "google" else openai_key))
        self.last_message = (f"已确认：恢复 {resumed} 个已知任务；{quarantined} 个未知任务已隔离。"
                             "恢复仅查询/下载，不会重发创建请求。")
        return self.last_message

    def stop_local(self, job_id: str) -> tuple[dict[str, Any], str]:
        """Persist local stop intent; never claims or performs remote cancellation."""
        job = self.store.get(job_id)
        if not job:
            raise TaskInputError("任务不存在")
        if job["status"] in TERMINAL:
            return job, "任务已经结束，无需停止本地查询。"
        self.store.update(job_id, stop_requested=1)
        stopped = self.store.finish(
            job_id, "cancelled",
            error="已停止本地查询（不是远端取消）；远端任务可能仍在运行并计费。迟到响应只保留 ID，未明确恢复前不再轮询。",
        )
        self._notify_terminal(job_id)
        return stopped, "已停止本地查询。这不是远端取消；远端任务可能继续运行并计费。"

    def resume_stopped(self, job_id: str, google_key: str = "", openai_key: str = "") -> str:
        """Explicitly allow resumed polling for a known stopped job only."""
        job = self.store.get(job_id)
        if not job:
            raise TaskInputError("任务不存在")
        if not job.get("stop_requested"):
            raise TaskInputError("该任务不是手动停止的本地查询")
        if not job.get("remote_id"):
            raise TaskInputError("该任务没有远端 ID；停止发生在创建确认前，请使用手动查询或等待迟到 ID，不能自动重发。")
        self.store.update(job_id, stop_requested=0, status="submitted", finished_at=None,
                          error="已明确恢复本地查询；只查询既有远端 ID，不重发。", next_check_at=time.time())
        self._allowed.add(job_id)
        key_kind = "google" if job["provider"] == "Google" else "openai"
        self._start(job_id, _key(key_kind, google_key if key_kind == "google" else openai_key))
        return "已明确恢复该任务的本地查询；仅查询既有远端 ID，不重发创建请求。"

    def close(self) -> None:
        self._stop.set()

    def wait_for_idle(self, timeout: float = 5.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            threads = [t for t in self._threads.values() if t.is_alive()]
            if not threads:
                return
            for thread in threads:
                thread.join(min(.1, max(0, end - time.monotonic())))

    @staticmethod
    def _now() -> str:
        from datetime import datetime
        return datetime.now().astimezone().isoformat(timespec="seconds")

    # ---- submission ---------------------------------------------------------
    def submit(self, mode: str, params: GenerationParams, *, prompts: list[str] | None = None,
               prepared_params: list[GenerationParams] | None = None,
               references: list[str] | None = None, google_key: str = "", openai_key: str = "",
               host_model: str = "", source: str = "local",
               queue_mode: str = "", batch_count: int | None = None, strategy: str = "",
               base_prompt: str | None = None, base_params: GenerationParams | None = None,
               operation_id: str | None = None) -> dict[str, Any]:
        if operation_id is not None and (not isinstance(operation_id, str) or
                                         not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", operation_id)):
            raise TaskInputError("operation_id 必须为 1 至 128 个英文字母、数字或 . _ : - 字符。")
        mode = "background" if mode == "background" else "batch"
        host_model = (host_model or os.environ.get("BANANA_OPENAI_HOST_MODEL") or "gpt-6.3-astra").strip()
        params = GenerationParams.from_dict(params.public_dict())
        refs = [str(Path(path)) for path in (references or [])]
        values = [str(p).strip() for p in (prompts if prompts is not None else [params.prompt])]
        values = [p for p in values if p]
        allow_blank = (mode == "background" and params.model_name == NANO_BANANA_3_MODEL
                       and params.nano_banana_task in {"MASK_EDIT", "UPSCALE"} and bool(refs))
        if not values and allow_blank:
            values = [""]
        source_params = prepared_params
        if source_params is None and not values:
            raise TaskInputError("请输入 Prompt；Batch 请先在智能队列保存并选择一个任务组。")
        if source_params is not None and not source_params:
            raise TaskInputError("所选任务组没有可提交的请求。")
        if mode == "background" and ((source_params is None and len(values) != 1) or
                                    (source_params is not None and len(source_params) != 1)):
            raise TaskInputError("Background 模式每条任务只能有一个 Prompt；多条请用 Batch。")
        provider = _provider(params.model_name)
        if provider == "Google":
            key = _key("google", google_key)
            if not key:
                raise TaskInputError("后台/Batch 需要 Google API Key（本版本不支持仅 ADC 的 Vertex 后台）。")
            if mode == "background" and params.model_name != NANO_BANANA_3_MODEL:
                raise TaskInputError("Google 背景任务仅对 gemini-nano-banana-3 开放；其余模型请即时生成或用 Batch。")
            if mode == "batch" and params.nano_banana_task != "GENERATE":
                raise TaskInputError("Google Batch 当前只开放普通图像生成/参考图编辑（任务 GENERATE），其他专用任务请即时生成。")
        else:
            key = _key("openai", openai_key)
            if not key:
                raise TaskInputError("后台/Batch 需要 OpenAI API Key。")
            if not host_model.strip():
                raise TaskInputError("Responses Background 必须填写支持图片工具的主线模型。")
            if mode == "batch" and refs:
                raise TaskInputError("OpenAI Batch 当前只支持无参考图的 /v1/images/generations；有参考图请用 Background 或即时编辑。")
        items = []
        if source_params is None:
            prepared = []
            for prompt in values:
                p = GenerationParams.from_dict(params.public_dict())
                p.prompt = prompt
                prepared.append(p)
        else:
            prepared = [GenerationParams.from_dict(p.public_dict()) for p in source_params]
            values = [p.prompt for p in prepared]
        for index, p in enumerate(prepared):
            if provider == "OpenAI":
                try:
                    validate_openai_mode_options(p, mode)
                except ValueError as exc:
                    raise TaskInputError(str(exc)) from None
            p.extra["user_images"] = refs.copy()
            p.extra["request_mode"] = mode
            if mode == "batch":
                p.extra["batch_item"] = index
            items.append({"id": f"{index}", "params": p.public_dict()})
        qmode = str(queue_mode or "").strip().lower()
        if mode == "batch" and qmode == "repeat":
            saved = GenerationParams.from_dict(
                base_params.public_dict() if base_params is not None else items[0]["params"]
            )
            if base_prompt is not None:
                saved.prompt = str(base_prompt)
            saved.extra["user_images"] = refs.copy()
            saved.extra["request_mode"] = mode
            saved.extra["queue_mode"] = "repeat"
            saved.extra["batch_count"] = int(batch_count if batch_count is not None else len(items))
            saved.extra["strategy"] = str(strategy or "仅参数变化")
            saved.extra["batch_prompts"] = []
        elif mode == "batch" and (qmode == "prompts" or (not qmode and len(values) > 1)):
            saved = GenerationParams.from_dict(items[0]["params"])
            saved.extra["queue_mode"] = "prompts"
            saved.extra["batch_count"] = len(values)
            saved.extra["strategy"] = "仅参数变化"
            saved.extra["batch_prompts"] = values if len(values) > 1 else []
        else:
            saved = GenerationParams.from_dict(items[0]["params"])
            saved.extra["batch_prompts"] = []
            saved.extra.pop("queue_mode", None)
            saved.extra.pop("batch_count", None)
            saved.extra.pop("strategy", None)
        request: dict[str, Any] = {
            "version": 1, "items": items, "references": refs,
            "host_model": host_model,
            "mode": mode, "provider": provider,
        }
        if provider == "Google" and mode == "background":
            if reason := background_limit(saved, refs):
                raise TaskInputError(reason)
            try:
                content = nano_banana_current_content(saved, refs)
                interaction = build_interaction_body(saved, content, background=True)
                request["interaction_body"] = interaction
            except Exception as exc:
                raise TaskInputError(f"无法构造 Google 后台请求：{exc}") from None
            # Avoid storing duplicated inline base64 outside request.items refs.
            del request["interaction_body"]
        elif provider == "Google" and mode == "batch":
            request["remote_items"] = []
            total = 0
            for index, item in enumerate(items):
                p = GenerationParams.from_dict(item["params"])
                body = google_batch_request(p, refs)
                request["remote_items"].append({"key": item["id"], "request": body})
                total += len(json.dumps(body, ensure_ascii=False).encode("utf-8"))
            if total > 16 * 1024 * 1024:
                raise TaskInputError("Google Batch 内联请求体积超过 16 MB；请减少参考图/请求数量（大文件上传将在后续升级支持）。")
        elif provider == "OpenAI":
            if mode == "background":
                request["openai_body"] = openai_background_request(saved, refs, request["host_model"])
            else:
                lines = []
                for item in items:
                    p = GenerationParams.from_dict(item["params"])
                    quality = openai_request_options(p)["quality"]
                    lines.append({"custom_id": self._custom_id(item["id"]), "method": "POST",
                                  "url": "/v1/images/generations",
                                  "body": {"model": p.model_name, "prompt": _request_prompt(p, []),
                                           "size": openai_image_size(p.aspect_ratio, p.image_size),
                                           "n": 1, "output_format": "png", "quality": quality}})
                request["jsonl"] = "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n"
                if len(request["jsonl"].encode("utf-8")) > 190 * 1024 * 1024:
                    raise TaskInputError("OpenAI Batch 输入文件超过 190 MB 保护上限。")
        job_id = uuid4().hex
        estimates = [estimate_cost(provider, GenerationParams.from_dict(item["params"]).model_name,
                                   mode, GenerationParams.from_dict(item["params"]).image_size)
                     for item in items]
        total_estimate = (round(sum(e.amount_usd for e in estimates), 8)
                          if all(e.amount_usd is not None for e in estimates) else None)
        cost_basis = (estimates[0].basis if len(estimates) == 1 else
                      f"Batch {len(estimates)} 项图像输出基础估价合计（逐项尺寸可不同）；不含输入图/文本、文字输出及搜索。以实际 usage / 账单为准。")
        # All local validation/request building succeeded. Persist the input
        # snapshot BEFORE writing the intent/starting the worker that can send.
        operation = None
        if operation_id is not None:
            # Bind the intent to normalized inputs, excluding credentials and generated transport data.
            inputs = [provider, mode, params.model_name, items, refs, host_model if provider == "OpenAI" else None]
            canonical = json.dumps(inputs, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            operation = (operation_id, hashlib.sha256(canonical.encode("utf-8")).hexdigest())
        job = self.store.create(provider, mode, params.model_name, request,
                                estimate_usd=total_estimate, cost_basis=cost_basis,
                                job_id=job_id, operation=operation, before_insert=lambda: save_last_params(saved))
        if job["id"] != job_id:
            self.last_message = f"已登记本地任务 {job['id'][:8]}，未重复派发。"
            return job
        ledger_key = get_ledger().charge(provider=provider, model=params.model_name, mode=mode,
                                         amount=total_estimate, basis=cost_basis)
        self.store.update(job_id, ledger_key=ledger_key)
        self._allowed.add(job_id)
        self._start(job_id, key)
        self.last_message = (f"已提交本地任务 {job_id[:8]}（{mode} / {provider}）；"
                             "远端 ID 写入 SQLite 后可在任务表查看，重启前请确认完成或保留 DB。")
        return job

    @staticmethod
    def _custom_id(local_item_id: str) -> str:
        return f"studio-{local_item_id}"

    def query(self, provider: str, mode: str, remote_id: str, *, google_key: str = "",
              openai_key: str = "", model: str = "", refetch_missing: bool = False) -> dict[str, Any]:
        provider = "OpenAI" if str(provider).lower() == "openai" else "Google"
        mode = "batch" if str(mode).lower() == "batch" else "background"
        rid = str(remote_id).strip()
        if not rid or any(ch.isspace() or ch in "\r\n" for ch in rid):
            raise TaskInputError("请输入有效的远端任务 ID（不能包含空白或换行）。")
        existing = self.store.by_remote(provider, mode, rid)
        resumed_stopped = False
        refetching_missing = False
        if existing:
            job = existing
            integrity = inspect_local_results(job)
            job = {**job, "_integrity": integrity}
            if job["status"] == "completed" and not job.get("stop_requested"):
                if integrity["recorded_count"] and integrity["present_count"] == integrity["recorded_count"]:
                    self.last_message = (
                        f"任务 {job['id'][:8]} 已完成且全部 {integrity['present_count']} 张图像均完整保存在本地，未重复下载或创建。"
                    )
                    return job
                if integrity["unreadable_count"]:
                    self.last_message = (
                        f"本地有 {integrity['unreadable_count']} 张结果暂时不可读，缺失 {integrity['missing_count']} 张，"
                        f"损坏 {integrity['corrupt_count']} 张。请检查权限或文件占用后再查询，未覆盖或补取。"
                    )
                    return job
                if integrity["missing_count"] + integrity["corrupt_count"] and not refetch_missing:
                    self.last_message = (
                        f"远端任务 {job['id'][:8]} 已完成，本地缺失 {integrity['missing_count']} 张，损坏 {integrity['corrupt_count']} 张，"
                        f"完整 {integrity['present_count']} 张。请勾选补取后再次查询，将按原 ID 修复缺失或损坏文件，不创建新任务。"
                    )
                    return job
                refetching_missing = bool(integrity["missing_count"] or integrity["corrupt_count"])
            if job["status"] in TERMINAL:
                # An explicit query may retrieve more output for a terminal
                # object (e.g. completed Batch object whose file appeared) or
                # explicitly resume a locally stopped job atomically.
                resumed_stopped = bool(job.get("stop_requested"))
                job = self.store.update(job["id"], stop_requested=0, status="submitted",
                                        finished_at=None, next_check_at=time.time(),
                                        error="", remote_status=job.get("remote_status", ""))
            else:
                job = self.store.update(job["id"], stop_requested=0, next_check_at=time.time(), error="")
            job = {**job, "_integrity": integrity}
        else:
            model = model.strip() or (next(iter(GEMINI_IMAGE_MODELS)) if provider == "Google" else "gpt-image-2.6-sunburst")
            jid = uuid4().hex
            job = self.store.create(provider, mode, model,
                                    {"version": 1, "items": [], "references": [], "manual": True,
                                     "host_model": "gpt-6.3-astra"}, remote_id=rid,
                                    status="submitted", source="manual", job_id=jid)
        self._allowed.add(job["id"])
        self._start(job["id"], _key("google" if provider == "Google" else "openai",
                                    google_key if provider == "Google" else openai_key))
        if resumed_stopped:
            self.last_message = f"手动查询已恢复本地轮询（已清除暂停标记），本地任务 {job['id'][:8]}（{provider} / {mode}），只查询既有 ID，不会重新创建。"
        elif refetching_missing:
            self.last_message = f"已开始按原 ID 补取任务 {job['id'][:8]} 缺失或损坏的本地结果（完整文件直接复用，不创建新任务）。"
        else:
            self.last_message = f"手动查询已激活本地任务 {job['id'][:8]}（{provider} / {mode}），只查询 ID，不会重新创建。"
        return job

    # ---- worker -------------------------------------------------------------
    def _start(self, job_id: str, key: str) -> None:
        with self._lock:
            old = self._threads.get(job_id)
            if old is not None and old.is_alive():
                return
            thread = threading.Thread(target=self._thread_main, args=(job_id, key),
                                      name=f"banana-task-{job_id[:6]}", daemon=True)
            self._threads[job_id] = thread
            thread.start()

    def _thread_main(self, job_id: str, key: str) -> None:
        try:
            asyncio.run(self._run_job(job_id, key))
        except Exception as exc:
            # Never raise from a daemon thread or silently lose the error.
            current = self.store.get(job_id)
            if current and current.get("stop_requested"):
                return
            self.store.update(job_id, status="failed", error=f"本地任务运行时异常：{type(exc).__name__}: {exc}",
                              finished_at=self._now())

    async def _run_job(self, job_id: str, key: str) -> None:
        first = True
        while not self._stop.is_set():
            job = self.store.get(job_id)
            if not job or job["status"] in TERMINAL:
                return
            model = job["model"]
            provider = job["provider"]
            operation = "OpenAI" if provider == "OpenAI" else "Google"
            context = dict(task_id=job_id, mode=job['mode'], attempt=int(job.get('poll_attempts') or 0) + 1,
                           first=first, submitted=not job.get('remote_id'))
            first = False
            if not key:
                kind = "Google" if provider == "Google" else "OpenAI"
                self._allowed.discard(job_id)
                with operation_trace(operation, model, **context):
                    event("POLL_WAIT_KEY", task_id=job_id[:8], remote_id=job.get("remote_id"),
                          provider=kind, message=f"缺少 {kind} API Key")
                self.store.update(job_id, error=f"缺少 {kind} API Key；任务未丢失，填入 Key 后再次点击确认恢复。")
                return
            try:
                with operation_trace(operation, model, key, **context) as trace_id:
                    if not job.get("remote_id"):
                        await self._submit_remote(job, key)
                        job = self.store.get(job_id)
                        if not job or job["status"] in TERMINAL:
                            if job and job["status"] in TERMINAL:
                                self._notify_terminal(job_id)
                            return
                    event("POLL_START", task_id=job_id[:8], mode=job["mode"],
                          remote_id=job.get("remote_id"), attempt=int(job.get("poll_attempts") or 0) + 1)
                    await self._poll_once(job, key)
                    job = self.store.get(job_id)
                    is_done = bool(job and job["status"] in TERMINAL)
                    event("POLL", task_id=job_id[:8], remote_id=job.get("remote_id") if job else None,
                          remote_status=job.get("remote_status") if job else None,
                          status=job.get("status") if job else None,
                          image_count=len(job.get('result_json') or []) if job else 0,
                          error=job.get('error') if is_done else None,
                          next_delay_s=None if is_done else poll_delay(job["mode"]) if job else None,
                          trace=trace_id)
                    if job and job["status"] not in TERMINAL and job.get("error"):
                        # A successful response makes an old transient message
                        # obsolete; show only the latest server state.
                        self.store.update(job_id, error="")
                        job = self.store.get(job_id)
                    if is_done:
                        self._notify_terminal(job_id)
                        return
            except _Transient as exc:
                job = self.store.get(job_id)
                if not job or job["status"] in TERMINAL:
                    return
                if not job.get("remote_id"):
                    # A retryable HTTP reply to CREATE is still an ambiguous
                    # submission from the client's perspective. Never re-POST.
                    self.store.finish(job_id, "unknown",
                                      error="提交返回暂时性错误，未自动重发；如有日志 ID，请用“手动查询”。" + str(exc)[:600])
                    self._notify_terminal(job_id)
                    return
                attempts = int(job.get("poll_attempts") or 0) + 1
                delay = poll_delay(job["mode"])
                with operation_trace(operation, model, key, **context):
                    event("POLL_ERROR", task_id=job_id[:8], remote_id=job.get("remote_id"),
                          error=exception_detail(exc), next_delay_s=delay)
                self.store.update(job_id, poll_attempts=attempts, next_check_at=time.time() + delay,
                                  error=f"暂时性查询错误，仍将查询同一 ID：{exception_detail(exc)}")
                await asyncio.sleep(delay)
                continue
            except _Fatal as exc:
                job = self.store.get(job_id)
                if not job or job["status"] in TERMINAL:
                    return
                self.store.finish(job_id, "failed", error=str(exc)[:1200])
                self._notify_terminal(job_id)
                return
            except Exception as exc:
                job = self.store.get(job_id)
                if not job or job["status"] in TERMINAL:
                    return
                if job.get("remote_id"):
                    # Poll/parse failure for a known ID: retry same ID instead
                    # of declaring a paid task complete (or re-creating it).
                    attempts = int(job.get("poll_attempts") or 0) + 1
                    delay = poll_delay(job["mode"])
                    with operation_trace(operation, model, key, **context):
                        event("POLL_ERROR", task_id=job_id[:8], remote_id=job.get("remote_id"),
                              error=exception_detail(exc), next_delay_s=delay)
                    self.store.update(job_id, poll_attempts=attempts, next_check_at=time.time() + delay,
                                      error=f"查询/保存失败，仍将查询同一 ID：{exception_detail(exc)}")
                    await asyncio.sleep(delay)
                    continue
                # During creation, ConnectionError before bytes go out is safe;
                # timeout/read loss after dispatch is ambiguous and quarantined.
                if isinstance(getattr(exc, "__cause__", None), (httpx.ConnectError, httpx.ConnectTimeout)):
                    status = "failed"
                elif isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
                    status = "failed"
                elif isinstance(exc, httpx.HTTPStatusError):
                    status = "failed"
                else:
                    status = "unknown"
                message = exception_detail(exc)
                if status == "unknown":
                    message = "提交响应丢失或状态不确定，未自动重发；如日志已有 ID，请手动查询。" + message
                self.store.finish(job_id, status, error=message[:1200])
                self._notify_terminal(job_id)
                return
            job = self.store.get(job_id)
            if not job or job["status"] in TERMINAL:
                if job and job["status"] in TERMINAL:
                    self._notify_terminal(job_id)
                return
            attempts = int(job.get("poll_attempts") or 0) + 1
            delay = poll_delay(job["mode"])
            self.store.update(job_id, poll_attempts=attempts, next_check_at=time.time() + delay)
            # Wait in small slices so close() (used by tests and orderly exit)
            # can stop polling promptly.
            deadline = time.monotonic() + delay
            while not self._stop.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(min(.25, max(0.01, deadline - time.monotonic())))

    async def _submit_remote(self, job: dict[str, Any], key: str) -> None:
        provider, mode, job_id = job["provider"], job["mode"], job["id"]
        req = job["request_json"]
        if provider == "Google":
            if not key:
                self.store.finish(job_id, "failed", error="没有 Google API Key，无法提交（未发送）。")
                return
            if mode == "background":
                item = req["items"][0]
                params = _item_params(item, job)
                try:
                    content = nano_banana_current_content(params, req.get("references", []))
                    body = build_interaction_body(params, content, background=True)
                except Exception as exc:
                    self.store.finish(job_id, "failed", error=f"构造 Google 后台请求失败：{exc}")
                    return
                event("SEND", api="interactions", version="v1beta", background=True, store=True,
                      task=params.nano_banana_task, config=body["generation_config"],
                      response_format=body["response_format"], media_count=len(content.parts or []))
                async with httpx.AsyncClient(timeout=httpx.Timeout(45, connect=15)) as client:
                    response = await client.post(f"{GOOGLE}/interactions", headers=_auth("google", key), json=body)
                data = await _json(response, key)
                rid = data.get("id")
                if not rid:
                    raise RuntimeError("Google Interactions 响应缺少任务 ID")
                self._attach(job_id, rid, data)
                return
            body = {"batch": {
                "display_name": f"banana-{job_id[:8]}",
                "input_config": {"requests": {"requests": [
                    {"request": row["request"], "metadata": {"key": row["key"]}} for row in req["remote_items"]
                ]}},
            }}
            event("SEND", api="batchGenerateContent", model=job["model"], batch_size=len(req["remote_items"]))
            async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=15)) as client:
                response = await client.post(f"{GOOGLE}/models/{job['model']}:batchGenerateContent",
                                             headers=_auth("google", key), json=body)
            data = await _json(response, key)
            rid = data.get("name")
            if not rid:
                raise RuntimeError("Google Batch 响应缺少任务名")
            self._attach(job_id, rid, data)
            return
        # OpenAI
        if not key:
            self.store.finish(job_id, "failed", error="没有 OpenAI API Key，无法提交（未发送）。")
            return
        async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=15)) as client:
            if mode == "background":
                body = req["openai_body"]
                event("SEND", api="responses", background=True, store=True,
                      request=_safe_body_log(body))
                response = await client.post(f"{OPENAI}/responses", headers=_auth("openai", key), json=body)
                data = await _json(response, key)
                rid = data.get("id")
                if not rid:
                    raise RuntimeError("OpenAI Responses 响应缺少任务 ID")
                self._attach(job_id, rid, data)
                return
            event("SEND", api="batch", model=job["model"], batch_size=len(req["items"]))
            files = {"file": (f"banana-{job_id[:8]}.jsonl", req["jsonl"].encode("utf-8"), "application/jsonl")}
            upload = await client.post(f"{OPENAI}/files", headers=_auth("openai", key),
                                       data={"purpose": "batch"}, files=files)
            upload_data = await _json(upload, key)
            file_id = upload_data.get("id")
            if not file_id:
                raise RuntimeError("OpenAI Files 响应缺少输入文件 ID")
            batch_body = {"input_file_id": file_id, "endpoint": "/v1/images/generations",
                          "completion_window": "24h", "metadata": {"local_job": job_id}}
            created = await client.post(f"{OPENAI}/batches", headers=_auth("openai", key), json=batch_body)
            data = await _json(created, key)
            rid = data.get("id")
            if not rid:
                raise RuntimeError("OpenAI Batches 响应缺少 Batch ID")
            self._attach(job_id, rid, data)

    def _attach(self, job_id: str, remote_id: str, data: dict[str, Any]) -> None:
        status, remote = self._map_remote_status(remote_id, data)
        # Emit the ID before the DB update: if the local disk write fails, the
        # console still has the only inexpensive recovery handle (manual query).
        event("TASK_ID", local_id=job_id, remote_id=remote_id)
        event("RECV", response_id=remote_id, state=remote, usage=data.get("usage"),
              status_code=data.get("status_code"), has_output=bool(data.get("output")))
        existing = self.store.get(job_id)
        if existing and existing.get("stop_requested"):
            self.store.update(job_id, remote_id=remote_id, remote_status=remote,
                              next_check_at=0,
                              error="已停止本地查询（不是远端取消）；迟到响应已取回远端 ID，未明确恢复前不再轮询。")
            return
        job = self.store.update(job_id, remote_id=remote_id, remote_status=remote,
                                # Even a completed create reply is retrieved and
                                # saved by the same ID; never stop before that.
                                status="running" if status == "active" else "submitted",
                                next_check_at=time.time() + poll_delay(existing["mode"] if existing else "background"), error="")

    def _map_remote_status(self, remote_id: str, data: dict[str, Any]) -> tuple[str, str]:
        meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        done = data.get("done") is True
        has_result = bool(data.get("response") or data.get("dest") or data.get("destination"))
        if done and (data.get("error") or (meta.get("error") and not has_result)):
            # Explicit terminal LRO error overrides stale metadata.state (e.g. RUNNING/PENDING).
            return "failed", "failed"
        raw = str(data.get("status") or data.get("state") or meta.get("state") or meta.get("status") or "").lower()
        if not raw:
            if done:
                raw = "failed" if data.get("error") else "succeeded"
            elif remote_id.startswith("batch_") or remote_id.startswith("file-"):
                raw = "in_progress"
            else:
                raw = "queued"
        if raw.startswith("job_state_"):
            raw = raw[len("job_state_"):]
        elif raw.startswith("batch_state_"):
            raw = raw[len("batch_state_"):]
        active = {"unspecified", "queued", "queued_for_processing", "in_progress", "running", "pending",
                  "validating", "finalizing", "cancelling", "requires_action"}
        if done and raw in active:
            if data.get("response") or data.get("dest") or data.get("destination"):
                return "completed", "succeeded"
        if raw in active or raw == "":
            return "active", raw or "submitted"
        if raw in {"completed", "succeeded", "success", "complete"}:
            return "completed", raw
        if raw in {"failed", "failure", "expired", "cancelled", "canceled"}:
            return {"canceled": "cancelled"}.get(raw, raw), raw
        if raw == "incomplete":
            return "incomplete", raw
        return "failed", raw

    async def _poll_once(self, job: dict[str, Any], key: str) -> None:
        if job["provider"] == "Google":
            if job["mode"] == "background":
                await self._poll_google_background(job, key)
            else:
                await self._poll_google_batch(job, key)
        elif job["mode"] == "background":
            await self._poll_openai_background(job, key)
        else:
            await self._poll_openai_batch(job, key)

    async def _poll_google_background(self, job: dict[str, Any], key: str) -> None:
        if not key:
            return
        async with httpx.AsyncClient(timeout=httpx.Timeout(45, connect=15)) as client:
            response = await client.get(f"{GOOGLE}/interactions/{job['remote_id']}",
                                        headers=_auth("google", key))
        data = await _json(response, key)
        raw = str(data.get("status") or "queued").lower()
        event("RECV", api="interactions", response_id=data.get("id") or job["remote_id"],
              status=raw, usage=data.get("usage"))
        mapped, raw = self._map_remote_status(job["remote_id"], data)
        self.store.update(job["id"], remote_status=raw)
        if mapped in {"active"}:
            return
        if raw == "completed":
            await asyncio.to_thread(self._finalize_google_background, job, data)
        elif raw == "cancelled":
            self.store.finish(job["id"], "cancelled", error="远端任务已取消。", remote_status=raw)
        elif raw == "queued" or raw == "pending":
            return
        else:
            details = data.get("errors") or data.get("error") or raw
            status = "incomplete" if raw == "incomplete" else "failed"
            self.store.finish(job["id"], status, error=f"Google Interaction {raw}: {str(details)[:1000]}",
                              remote_status=raw)

    def _finalize_google_background(self, job: dict[str, Any], data: dict[str, Any]) -> None:
        key = job.get("provider", "")
        try:
            converted = interaction_payload_to_response(
                {"input": [], "response_format": {}}, "", data, 200,
            )
        except Exception as exc:
            # A 200 completed response without any output is incomplete, not
            # a reason to re-create a paid job.
            self.store.finish(job["id"], "incomplete", error=f"完成响应解析失败：{exc}",
                              remote_status="completed", actual_usd=None)
            return
        parts = converted.candidates[0].content.parts or [] if converted.candidates else []
        images: list[dict[str, Any]] = []
        text_parts: list[str] = []
        for part in parts:
            if part.inline_data and part.inline_data.data is not None:
                images.append({"data": base64.b64encode(part.inline_data.data).decode("ascii"),
                               "mime_type": part.inline_data.mime_type})
            elif part.text:
                text_parts.append(part.text)
        params = _item_params(job["request_json"]["items"][0], job) if job["request_json"].get("items") else GenerationParams.from_dict({"model_name": job["model"]})
        prev_paths = list(job.get("result_json") or [])
        paths, img_errors = _save_images_checked(
            images, params, job["id"], "v1beta/interactions", "\n".join(text_parts),
            existing_paths=prev_paths,
        )
        if not paths:
            detail = "; ".join(img_errors) or "\n".join(text_parts).strip() or "远端已完成但未返回图像"
            self.store.finish(job["id"], "incomplete", error=detail[:1200], remote_status="completed")
            return
        actual = None
        basis = None
        try:
            from .costing import cost_from_usage
            result = cost_from_usage("Google", job["model"], "background", data.get("usage"), image_count=len(paths))
            if result is not None:
                actual, basis = result
                if job.get("ledger_key"):
                    get_ledger().settle(job["ledger_key"], actual, basis)
        except Exception:
            pass
        self.store.finish(job["id"], "completed", result=paths, error="", actual_usd=actual,
                          cost_basis=basis or job.get("cost_basis", ""), remote_status="completed")

    async def _poll_google_batch(self, job: dict[str, Any], key: str) -> None:
        if not key:
            return
        # Large 8K inline responses and responsesFile downloads can exceed 100 MB;
        # align read timeout with gemini_batch_progress.py (600s) and disable redirects.
        async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=15), follow_redirects=False) as client:
            response = await client.get(f"{GOOGLE}/{job['remote_id']}", headers=_auth("google", key))
            data = await _json(response, key)
            meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
            stats = meta.get("batchStats") or data.get("batchStats") or {}
            mapped, raw = self._map_remote_status(job["remote_id"], data)
            event("RECV", api="batchGenerateContent", name=job["remote_id"], state=raw,
                  done=data.get("done"), stats=stats or None)
            self.store.update(job["id"], remote_status=raw)
            if mapped == "active":
                return
            if mapped == "completed" or raw in {"success", "succeeded"}:
                result_obj = data.get("response") or data.get("dest") or data.get("destination") or {}
                file_content: bytes | None = None
                if isinstance(result_obj, dict):
                    file_name = (result_obj.get("responsesFile") or result_obj.get("responses_file")
                                 or result_obj.get("fileName") or result_obj.get("file_name"))
                    if file_name:
                        file_name = str(file_name).strip()
                        if not re.fullmatch(r"files/[\w.-]+", file_name) or file_name.endswith(("/.", "/..")):
                            raise _Fatal(f"Google Batch 结果文件 ID 格式异常：{file_name}")
                        event("DOWNLOAD", api="batchGenerateContent", task_id=job["id"][:8],
                              file=file_name, stage="start")
                        file_resp = await client.get(
                            f"{GOOGLE_DOWNLOAD}/{file_name}:download?alt=media",
                            headers=_auth("google", key),
                        )
                        if file_resp.status_code >= 400:
                            raise _Transient(f"Google Batch 结果文件暂不可下载 HTTP {file_resp.status_code}: {_error_message(file_resp, key)}")
                        file_content = file_resp.content
                        event("DOWNLOAD", api="batchGenerateContent", task_id=job["id"][:8],
                              file=file_name, stage="done", bytes=len(file_content))
                event("FINALIZE", api="batchGenerateContent", task_id=job["id"][:8],
                      remote_id=job["remote_id"], source="file" if file_content is not None else "inline")
                await asyncio.to_thread(self._finalize_google_batch, job, data, file_content)
            elif mapped == "incomplete":
                self.store.finish(job["id"], "incomplete", error="Google Batch 未完整返回。", remote_status=raw)
            elif mapped in {"cancelled", "expired", "failed"}:
                error = data.get("error") or meta.get("error") or ""
                if isinstance(error, dict):
                    error = error.get("message") or json.dumps(error, ensure_ascii=False)
                self.store.finish(job["id"], mapped, error=f"Google Batch {raw}: {str(error)[:1000]}", remote_status=raw)
            else:
                self.store.finish(job["id"], "failed", error=f"Google Batch 未知状态 {raw}", remote_status=raw)

    def _finalize_google_batch(self, job: dict[str, Any], data: dict[str, Any],
                               file_content: bytes | None = None) -> None:
        # Real Gemini REST LRO returns results under data["response"] (with
        # inlinedResponses possibly nested as {"inlinedResponses": [...]}) or
        # responsesFile JSONL; SDK/mocks may use data["dest"].
        result_obj = data.get("response") or data.get("dest") or data.get("destination") or {}
        records: list[dict[str, Any]] = []
        parse_failures: list[str] = []
        if file_content is not None:
            for lineno, raw_line in enumerate(file_content.decode("utf-8-sig", errors="replace").splitlines(), 1):
                if not raw_line.strip():
                    continue
                try:
                    row = json.loads(raw_line)
                    if isinstance(row, dict):
                        records.append(row)
                except ValueError:
                    parse_failures.append(f"结果文件第 {lineno} 行无法解析")
        elif isinstance(result_obj, dict):
            inline = result_obj.get("inlinedResponses") or result_obj.get("inlined_responses") or []
            if isinstance(inline, dict):
                inline = (inline.get("inlinedResponses") or inline.get("inlined_responses")
                          or inline.get("responses") or [])
            if isinstance(inline, list):
                records = [entry for entry in inline if isinstance(entry, dict)]
        items = job["request_json"].get("items", [])
        is_manual = bool(job.get("source") == "manual" or job["request_json"].get("manual")) and not items
        by_key = {str(item["id"]): item for item in items}
        prev_summary = job.get("summary_json") if isinstance(job.get("summary_json"), dict) else {}
        prev_images_by_key: dict[str, dict[str, Any]] = {}
        for prev_rec in (prev_summary.get("items") or []):
            if isinstance(prev_rec, dict) and prev_rec.get("id") is not None:
                prev_images_by_key[str(prev_rec["id"])] = prev_rec
        item_states: dict[str, dict[str, Any]] = {
            str(item["id"]): {"id": str(item["id"]), "status": "missing", "images": [], "error": ""}
            for item in items
        }
        seen_keys: set[str] = set()
        duplicates = 0
        paths: list[str] = []
        failures: list[str] = list(parse_failures)
        for index, entry in enumerate(records):
            meta = entry.get("metadata") or {}
            key = str(entry.get("key") if entry.get("key") is not None else meta.get("key", meta.get("id", index)))
            if key in seen_keys:
                duplicates += 1
                failures.append(f"{key}: 检测到重复结果行，已忽略重复计入")
                continue
            seen_keys.add(key)
            if is_manual:
                params = GenerationParams.from_dict({
                    "prompt": f"[手动导入 · 原参数缺失] key={key}",
                    "model_name": job["model"],
                })
                params.extra.update(manual_import=True, original_params_missing=True, remote_key=key)
                item_states[key] = {"id": key, "status": "pending", "images": [], "error": ""}
            else:
                item = by_key.get(key)
                if item is None:
                    failures.append(f"输出 key 无本地匹配：{key}")
                    continue
                params = _item_params(item, job)
            resp = entry.get("response") if isinstance(entry.get("response"), dict) else entry
            err = entry.get("error") or (resp.get("error") if isinstance(resp, dict) else None)
            if err:
                msg = str(err)[:300]
                failures.append(f"{key}: {msg}")
                item_states[key].update(status="failed", error=msg)
                continue
            candidates = resp.get("candidates") or [] if isinstance(resp, dict) else []
            final_images: list[dict[str, Any]] = []
            thought_images: list[dict[str, Any]] = []
            texts: list[str] = []
            for candidate in candidates:
                parts = (((candidate or {}).get("content") or {}).get("parts") or [])
                for part in parts:
                    inline_data = part.get("inlineData", part.get("inline_data"))
                    if isinstance(inline_data, dict):
                        img_item = {"data": inline_data.get("data"),
                                    "mime_type": inline_data.get("mimeType") or inline_data.get("mime_type")}
                        if part.get("thought"):
                            thought_images.append(img_item)
                        else:
                            final_images.append(img_item)
                    elif part.get("text") and not part.get("thought"):
                        texts.append(part["text"])
            images = final_images or thought_images
            previous = prev_images_by_key.get(key, {})
            slots = dict(previous.get("image_slots") or {})
            saved_item, img_errors = _save_images_checked(
                images, params, job["id"], "batchGenerateContent", "\n".join(texts),
                item_key=key, existing_paths=previous.get("images"), image_slots=slots,
            )
            item_states[key]["image_slots"] = slots
            paths.extend(saved_item)
            if saved_item and not img_errors:
                item_states[key].update(status="completed", images=saved_item, error="")
            elif img_errors:
                err_msg = "; ".join(img_errors)
                item_states[key].update(status="failed", images=saved_item, error=err_msg)
                failures.append(f"{key}: {err_msg}")
            elif texts:
                item_states[key].update(status="failed", error="仅返回文本，无图像")
                failures.append(f"{key}: 完成项未返回图像")
            else:
                item_states[key].update(status="failed", error="完成项没有图像或文本")
                failures.append(f"{key}: 完成项没有图像或文本")
        missing_count = 0
        for key, rec in item_states.items():
            if rec["status"] == "missing":
                missing_count += 1
                rec["error"] = "批次输出中缺失该项"
                failures.append(f"{key}: 批次输出中缺失该项")
        ordered_items = [item_states[str(item["id"])] for item in items] if items else list(item_states.values())
        succeeded = sum(1 for rec in ordered_items if rec["status"] == "completed")
        failed = sum(1 for rec in ordered_items if rec["status"] == "failed")
        meta_obj = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        stats = meta_obj.get("batchStats") or data.get("batchStats") or {}
        def _stat_int(*names: str) -> int:
            if not isinstance(stats, dict):
                return 0
            for name in names:
                val = stats.get(name)
                if val is not None and str(val).strip() != "":
                    try:
                        return max(0, int(val))
                    except (TypeError, ValueError):
                        continue
            return 0
        remote_total = _stat_int("requestCount", "request_count")
        remote_succeeded = _stat_int("successfulRequestCount", "successful_request_count")
        remote_failed = _stat_int("failedRequestCount", "failed_request_count")
        if is_manual:
            expected = max(len(ordered_items), remote_total, remote_succeeded + remote_failed)
            missing_count = max(0, expected - len(ordered_items))
            if missing_count > 0:
                failures.append(
                    f"远端统计预期 {expected} 项，但结果仅返回 {len(ordered_items)} 项唯一记录，缺失 {missing_count} 项"
                )
            elif remote_succeeded > succeeded:
                failures.append(f"远端统计成功 {remote_succeeded} 项，本地仅提取 {succeeded} 项")
        else:
            expected = len(items)
        processed = succeeded + failed
        if remote_failed > 0 and not failures:
            failures.append(f"远端 batchStats 报告 {remote_failed} 项失败")
        cost_scope = (
            f"手动导入批次（原提示词与部分参数缺失）：对账 {succeeded}/{expected} 成功（失败 {failed}、缺失 {missing_count}、图片 {len(paths)} 张）；以供应商账单为准。" if is_manual else
            f"对账 {succeeded}/{expected} 成功（失败 {failed}、缺失 {missing_count}、图片 {len(paths)} 张）"
        )
        summary = {
            "expected": expected, "processed": processed, "succeeded": succeeded,
            "failed": failed, "missing": missing_count, "duplicates": duplicates,
            "image_count": len(paths), "manual_import": is_manual, "cost_scope": cost_scope,
            "items": ordered_items,
        }
        all_ok = bool(paths) and not failures and missing_count == 0 and failed == 0 and duplicates == 0 and remote_failed == 0 and succeeded == expected
        if paths:
            status = "completed" if all_ok else "partial"
            basis = job.get("cost_basis", "")
            if is_manual:
                basis = (
                    "手动导入 Google Batch（原参数缺失）；以供应商账单为准。" if status == "completed" else
                    f"手动导入部分完成：{cost_scope}"
                )
            elif status == "partial":
                basis = f"部分完成：{cost_scope}；估算仅作参考，以供应商账单为准。"
            self.store.finish(job["id"], status, result=paths,
                              error="; ".join(failures)[:1200], cost_basis=basis,
                              remote_status="succeeded", summary=summary)
        else:
            self.store.finish(job["id"], "failed",
                              error="; ".join(failures)[:1200] or "Batch 完成但未找到可提取结果（response/dest/responsesFile 均为空）。",
                              remote_status="succeeded", summary=summary)

    async def _poll_openai_background(self, job: dict[str, Any], key: str) -> None:
        if not key:
            return
        async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=15)) as client:
            response = await client.get(f"{OPENAI}/responses/{job['remote_id']}", headers=_auth("openai", key))
        data = await _json(response, key)
        raw = str(data.get("status") or "queued").lower()
        event("RECV", api="responses", response_id=data.get("id") or job["remote_id"], status=raw,
              usage=data.get("usage"), has_output=bool(data.get("output")))
        mapped, raw = self._map_remote_status(job["remote_id"], data)
        self.store.update(job["id"], remote_status=raw)
        if mapped == "active":
            return
        if raw == "completed":
            await asyncio.to_thread(self._finalize_openai_background, job, data)
        elif raw == "cancelled":
            self.store.finish(job["id"], "cancelled", error="Responses 任务已取消。", remote_status=raw)
        elif raw == "incomplete":
            details = data.get("incomplete_details") or "incomplete"
            self.store.finish(job["id"], "incomplete", error=f"Responses 未完成：{details}", remote_status=raw)
        else:
            error = data.get("error") or raw
            if isinstance(error, dict):
                error = error.get("message") or json.dumps(error, ensure_ascii=False)
            self.store.finish(job["id"], "failed", error=f"Responses {raw}: {str(error)[:1000]}", remote_status=raw)

    def _finalize_openai_background(self, job: dict[str, Any], data: dict[str, Any]) -> None:
        params = _item_params(job["request_json"]["items"][0], job) if job["request_json"].get("items") else GenerationParams.from_dict({"model_name": job["model"]})
        images: list[dict[str, Any]] = []
        errors: list[str] = []
        for call in data.get("output") or []:
            if not isinstance(call, dict) or call.get("type") != "image_generation_call":
                continue
            result = call.get("result")
            if result:
                images.append({"data": result, "mime_type": f"image/{call.get('output_format') or 'png'}",
                               "output_format": call.get("output_format")})
            if call.get("error"):
                errors.append(str(call["error"])[:300])
        prev_paths = list(job.get("result_json") or [])
        paths, img_errors = _save_images_checked(
            images, params, job["id"], "v1/responses", existing_paths=prev_paths
        )
        if not paths:
            all_err = "; ".join(img_errors + errors)[:800]
            self.store.finish(job["id"], "incomplete", error="Responses 完成但图片工具未返回可保存图像：" + all_err,
                              remote_status="completed")
            return
        # Responses usage aggregates the mainline model and its tool. Its image
        # tokens are not exposed separately, so do not pretend output_tokens
        # can be multiplied by the image rate as an exact actual cost.
        actual = None
        basis = job.get("cost_basis", "") + " Responses 实耗未与主线模型 token 可靠拆分，保留估算/账单口径。"
        self.store.finish(job["id"], "completed", result=paths, error="",
                          actual_usd=actual, cost_basis=basis, remote_status="completed")

    async def _poll_openai_batch(self, job: dict[str, Any], key: str) -> None:
        if not key:
            return
        async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=15)) as client:
            response = await client.get(f"{OPENAI}/batches/{job['remote_id']}", headers=_auth("openai", key))
            data = await _json(response, key)
            raw = str(data.get("status") or "validating").lower()
            event("RECV", api="batch", batch_id=data.get("id") or job["remote_id"], status=raw,
                  counts=data.get("request_counts"), output_file_id=data.get("output_file_id"),
                  error_file_id=data.get("error_file_id"))
            mapped, raw = self._map_remote_status(job["remote_id"], data)
            self.store.update(job["id"], remote_status=raw)
            if mapped == "active":
                return
            if raw in {"completed", "cancelled", "expired", "failed"} or mapped in {"cancelled", "expired", "failed"}:
                output_id = data.get("output_file_id")
                error_id = data.get("error_file_id")
                if (output_id or error_id) and raw in {"completed", "cancelled", "expired", "failed"}:
                    output_bytes = b""
                    error_bytes = b""
                    if output_id:
                        event("DOWNLOAD", api="batch", task_id=job["id"][:8], file=output_id, file_kind="output", stage="start")
                        output = await client.get(f"{OPENAI}/files/{output_id}/content", headers=_auth("openai", key))
                        if output.status_code >= 400:
                            raise _Transient(f"输出文件暂不可下载 HTTP {output.status_code}: {_error_message(output, key)}")
                        output_bytes = output.content
                        event("DOWNLOAD", api="batch", task_id=job["id"][:8], file=output_id, file_kind="output", stage="done", bytes=len(output_bytes))
                    if error_id:
                        event("DOWNLOAD", api="batch", task_id=job["id"][:8], file=error_id, file_kind="error", stage="start")
                        err_resp = await client.get(f"{OPENAI}/files/{error_id}/content", headers=_auth("openai", key))
                        if err_resp.status_code >= 400:
                            raise _Transient(f"错误文件暂不可下载 HTTP {err_resp.status_code}: {_error_message(err_resp, key)}")
                        error_bytes = err_resp.content
                        event("DOWNLOAD", api="batch", task_id=job["id"][:8], file=error_id, file_kind="error", stage="done", bytes=len(error_bytes))
                    event("FINALIZE", api="batch", task_id=job["id"][:8], remote_id=job["remote_id"])
                    await asyncio.to_thread(self._finalize_openai_batch, job, output_bytes, data, error_bytes)
                elif raw == "completed":
                    self.store.finish(job["id"], "failed", error="Batch 已完成但缺少 output_file_id",
                                      remote_status=raw)
                else:
                    errors = data.get("errors") or data.get("error") or ""
                    self.store.finish(job["id"], mapped, error=f"OpenAI Batch {raw}: {str(errors)[:1000]}",
                                      remote_status=raw)
            elif raw == "incomplete":
                self.store.finish(job["id"], "incomplete", error="OpenAI Batch 未完整返回。", remote_status=raw)

    def _finalize_openai_batch(self, job: dict[str, Any], content: bytes, data: dict[str, Any],
                               error_content: bytes = b"") -> None:
        items = job["request_json"].get("items", [])
        is_manual = bool(job.get("source") == "manual" or job["request_json"].get("manual")) and not items
        by_id = {self._custom_id(item["id"]): item for item in items}
        prev_summary = job.get("summary_json") if isinstance(job.get("summary_json"), dict) else {}
        prev_images_by_cid: dict[str, dict[str, Any]] = {}
        for prev_rec in (prev_summary.get("items") or []):
            if isinstance(prev_rec, dict):
                cid_key = str(prev_rec.get("custom_id") or prev_rec.get("id") or "")
                if cid_key:
                    prev_images_by_cid[cid_key] = prev_rec
        item_states: dict[str, dict[str, Any]] = {
            self._custom_id(item["id"]): {
                "id": str(item["id"]), "custom_id": self._custom_id(item["id"]),
                "status": "missing", "images": [], "error": "",
            }
            for item in items
        }
        seen_ids: set[str] = set()
        duplicates = 0
        paths: list[str] = []
        failures: list[str] = []
        usage_known_count = 0
        actual_total = 0.0
        from .costing import cost_from_usage

        def handle_lines(raw_bytes: bytes, *, is_error_file: bool) -> None:
            nonlocal duplicates, usage_known_count, actual_total
            for lineno, raw_line in enumerate(raw_bytes.decode("utf-8-sig", errors="replace").splitlines(), 1):
                if not raw_line.strip():
                    continue
                try:
                    entry = json.loads(raw_line)
                except ValueError:
                    failures.append(f"{'错误文件' if is_error_file else '输出文件'}第 {lineno} 行无法解析")
                    continue
                if not isinstance(entry, dict):
                    failures.append(f"{'错误文件' if is_error_file else '输出文件'}第 {lineno} 行格式异常")
                    continue
                cid = str(entry.get("custom_id") or "").strip()
                if cid and cid in seen_ids:
                    duplicates += 1
                    failures.append(f"{cid}: 检测到重复行，已忽略重复计入")
                    continue
                if cid:
                    seen_ids.add(cid)
                response = entry.get("response") or {}
                code = int(response.get("status_code") or 0) if isinstance(response, dict) else 0
                body = response.get("body") or {} if isinstance(response, dict) else {}
                has_err = is_error_file or code < 200 or code >= 300 or (isinstance(body, dict) and body.get("error")) or entry.get("error")
                if is_manual:
                    manual_cid = cid or f"line-{lineno}"
                    if manual_cid not in item_states:
                        item_states[manual_cid] = {"id": manual_cid, "custom_id": manual_cid, "status": "pending", "images": [], "error": ""}
                    if has_err:
                        err = entry.get("error") or (body.get("error") if isinstance(body, dict) else None) or f"HTTP {code}"
                        msg = str(err)[:260]
                        failures.append(f"{manual_cid}: {msg}")
                        item_states[manual_cid].update(status="failed", error=msg)
                        continue
                    params = GenerationParams.from_dict({
                        "prompt": f"[手动导入 · 原参数缺失] custom_id={manual_cid}",
                        "model_name": job["model"],
                    })
                    params.extra.update(manual_import=True, original_params_missing=True, custom_id=manual_cid)
                    target_key = manual_cid
                else:
                    item = by_id.get(cid)
                    if item is None:
                        err = entry.get("error") or (body.get("error") if isinstance(body, dict) else None)
                        failures.append(f"输出 custom_id 无本地匹配：{cid or '空'}" + (f" ({str(err)[:160]})" if err else ""))
                        continue
                    target_key = cid
                    if has_err:
                        err = entry.get("error") or (body.get("error") if isinstance(body, dict) else None) or f"HTTP {code}"
                        msg = str(err)[:260]
                        failures.append(f"{cid}: {msg}")
                        item_states[target_key].update(status="failed", error=msg)
                        continue
                    params = _item_params(item, job)
                results = body.get("data") if isinstance(body, dict) else None
                if not isinstance(results, list) or not results:
                    msg = "响应缺少 data 图像"
                    failures.append(f"{target_key}: {msg}")
                    item_states[target_key].update(status="failed", error=msg)
                    continue
                images: list[dict[str, Any]] = []
                for result in results:
                    encoded = result.get("b64_json") if isinstance(result, dict) else None
                    mime = result.get("mime_type") if isinstance(result, dict) else None
                    images.append({"data": encoded, "mime_type": mime or "image/png"})
                previous = prev_images_by_cid.get(target_key, {})
                slots = dict(previous.get("image_slots") or {})
                saved_item, img_errors = _save_images_checked(
                    images, params, job["id"], "v1/images/generations",
                    item_key=target_key, existing_paths=previous.get("images"), image_slots=slots,
                )
                item_states[target_key]["image_slots"] = slots
                if img_errors:
                    msg = "; ".join(img_errors)
                    failures.append(f"{target_key}: {msg}")
                    paths.extend(saved_item)
                    item_states[target_key].update(status="failed", images=saved_item, error=msg)
                    continue
                if not saved_item:
                    msg = "响应缺少 b64_json"
                    failures.append(f"{target_key}: {msg}")
                    item_states[target_key].update(status="failed", error=msg)
                    continue
                paths.extend(saved_item)
                item_states[target_key].update(status="completed", images=saved_item, error="")
                try:
                    result_cost = cost_from_usage("OpenAI", job["model"], "batch", body.get("usage"), image_count=len(saved_item))
                except Exception:
                    result_cost = None
                if result_cost is not None:
                    usage_known_count += 1
                    actual_total += result_cost[0]

        if content:
            handle_lines(content, is_error_file=False)
        if error_content:
            handle_lines(error_content, is_error_file=True)

        missing_count = 0
        for cid_key, rec in item_states.items():
            if rec["status"] == "missing":
                missing_count += 1
                rec["error"] = "批次输出与错误文件中均缺失该项"
                failures.append(f"{cid_key}: 批次输出与错误文件中均缺失该项")

        ordered_items = [item_states[self._custom_id(item["id"])] for item in items] if items else list(item_states.values())
        succeeded = sum(1 for rec in ordered_items if rec["status"] == "completed")
        failed = sum(1 for rec in ordered_items if rec["status"] == "failed")
        counts = data.get("request_counts") if isinstance(data.get("request_counts"), dict) else {}
        remote_total = int(counts.get("total") or 0)
        remote_failed = int(counts.get("failed") or 0)
        expected = len(items) if items else max(len(ordered_items), remote_total)
        processed = succeeded + failed
        if remote_failed > 0 and failed == 0:
            failures.append(f"远端 request_counts 报告 {remote_failed} 项失败")
        if not is_manual and remote_total > 0 and succeeded < remote_total and missing_count == 0 and failed == 0:
            failures.append(f"远端总数 {remote_total} 与成功数 {succeeded} 不一致")
        if is_manual and remote_total > len(ordered_items):
            missing_count += remote_total - len(ordered_items)
            failures.append(f"手动导入批次有 {remote_total - len(ordered_items)} 项未出现在输出文件")

        all_ok = (bool(paths) and not failures and missing_count == 0 and failed == 0
                  and duplicates == 0 and remote_failed == 0 and (expected == 0 or succeeded == expected))
        if usage_known_count > 0 and usage_known_count == succeeded:
            actual = round(actual_total, 8)
            if all_ok and not is_manual:
                cost_scope = f"覆盖全部 {succeeded}/{expected} 项 OpenAI Batch usage 估算（USD）"
            elif is_manual:
                cost_scope = f"手动导入（原参数缺失）：仅覆盖 {usage_known_count}/{expected} 成功项 usage 估算（USD）"
            else:
                cost_scope = f"仅覆盖 {usage_known_count}/{expected} 成功项的 usage 估算（USD）；其余 {max(0, expected - usage_known_count)} 项失败或缺失未计入，以账单为准"
        else:
            actual = None
            if is_manual:
                cost_scope = f"手动导入（原参数缺失）：对账 {succeeded}/{expected} 成功，usage 不全，待核算"
            else:
                cost_scope = f"对账 {succeeded}/{expected} 成功（usage 可解析 {usage_known_count} 项），费用待核算，以账单为准"

        summary = {
            "expected": expected, "processed": processed, "succeeded": succeeded,
            "failed": failed, "missing": missing_count, "duplicates": duplicates,
            "image_count": len(paths), "manual_import": is_manual, "cost_scope": cost_scope,
            "request_counts": counts, "items": ordered_items,
        }
        remote_final = str(data.get("status") or "completed").lower()
        if paths:
            basis = cost_scope
            if actual is not None and job.get("ledger_key"):
                get_ledger().settle(job["ledger_key"], actual, basis)
            self.store.finish(job["id"], "completed" if all_ok else "partial", result=paths,
                              error="; ".join(failures)[:1200], actual_usd=actual, cost_basis=basis,
                              remote_status=remote_final, summary=summary)
        else:
            self.store.finish(job["id"], "failed", error="; ".join(failures)[:1200] or "Batch 输出没有成功项",
                              cost_basis=cost_scope, remote_status=remote_final, summary=summary)

    # ---- Gradio rendering helpers ------------------------------------------
    def rows(self) -> list[list[str]]:
        rows: list[list[str]] = []
        for job in self.store.list_public(100):
            results = job.get("result_json") or []
            cost = job.get("actual_usd") if job.get("actual_usd") is not None else job.get("estimate_usd")
            rows.append([job["id"][:8], ("后台" if job["mode"] == "background" else "批处理"),
                         job["model"], job["status"], job.get("remote_id") or "—",
                         f"${cost:.4f}" if cost is not None else "按 usage", str(len(results))])
        return rows

    def task_text(self) -> str:
        rows = self.rows()
        if not rows:
            return "尚无后台 / 批量任务。"
        lines = ["本地ID | 模式 | 模型 | 状态 | 远端ID | 成本USD | 结果数"]
        lines.extend(" | ".join(row) for row in rows[:12])
        errors = [f"{job['id'][:8]}: {job['error']}" for job in self.store.list_public(20) if job.get("error")]
        if errors:
            lines.append("\n最近提示：\n" + "\n".join(errors[:3]))
        return "\n".join(lines)
