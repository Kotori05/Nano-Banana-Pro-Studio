from __future__ import annotations

import copy
import os
import random
import re
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from .export import log_queue_group_to_md
from .generation import GeminiTransportError, GenerationService, queue_generation_guard
from .config import ASPECT_RATIO_OPTIONS, NANO_BANANA_3_THINKING_LEVELS, OPENAI_IMAGE_MODELS
from .openai_images import OpenAIAmbiguousError, OpenAIConnectError
from .params import (
    GenerationParams, allowed_sizes_for_model, aspect_key, normalize_aspect_ratio,
    parse_explicit_aspect_ratio, parse_explicit_bool, parse_explicit_image_size,
    save_last_params, suppress_last_params,
)


TERMINAL_STATUSES = {"completed", "failed", "partial", "skipped", "canceled"}
IN_FLIGHT_WARNING = "请求可能已在途，仍可能执行并计费。"
STATUS_LABELS = {
    "pending": "等待中",
    "running": "运行中",
    "completed": "已完成",
    "failed": "失败",
    "partial": "部分完成",
    "skipped": "已跳过",
    "canceled": "已取消",
    "batch_submitting": "正在提交 Batch",
    "batch_submitted": "已提交 Batch",
}

STRATEGY_ALIASES = {
    "随机种子扰动": "Random Seed Salt",
    "风格轮换": "Simple Style Rotation",
    "仅参数变化": "Parameters Only",
}


TRANSIENT_ERROR_MARKERS = (
    "429",
    "RESOURCE_EXHAUSTED",
    "SSL",
    "WRONG_VERSION_NUMBER",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "Connection",
    "connection",
    "timeout",
    "timed out",
    "HTTP 500",
    "HTTP 502",
    "HTTP 503",
    "HTTP 504",
)


def parse_param_array(input_str: str, target_length: int, default_val: Any, converter=str, *, field: str = "参数") -> list[Any]:
    if not input_str or not str(input_str).strip():
        return [default_val] * target_length
    parts = [part.strip() for part in str(input_str).split(",")]
    for index, raw in enumerate(parts, 1):
        if not raw:
            raise ValueError(f"逐项参数 {field} 第 {index} 项为空")
    if len(parts) == 1:
        parts = parts * target_length
    elif len(parts) != target_length:
        raise ValueError(f"逐项参数 {field} 有 {len(parts)} 项，与 {target_length} 项不一致")
    values = []
    for index, raw in enumerate(parts, 1):
        try:
            values.append(converter(raw))
        except Exception as exc:
            raise ValueError(f"逐项参数 {field} 第 {index} 项 {raw!r} 无效：{exc}") from None
    return values


_VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".mpeg", ".mpg"}
_RASTER_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def validate_queue_item_values(params: GenerationParams, raw_size: Any, raw_aspect: Any, index: int,
                               ref_images: list[str] | None = None) -> tuple[str, str]:
    """Reject invalid explicit array slots & task/attachment mismatches before normalize()."""
    model = params.model_name
    task = str(params.nano_banana_task or "GENERATE").strip().upper()
    label = f"第 {index + 1} 项"
    try:
        canonical_size = parse_explicit_image_size(raw_size, model, task)
    except ValueError as exc:
        raise ValueError(f"{label} {exc}") from None
    try:
        canonical_aspect = parse_explicit_aspect_ratio(raw_aspect, model)
    except ValueError as exc:
        raise ValueError(f"{label} {exc}") from None
    if model == "gemini-nano-banana-3" and str(params.nano_banana_thinking or "").strip().upper() not in NANO_BANANA_3_THINKING_LEVELS:
        raise ValueError(f"{label} nano_banana_thinking={params.nano_banana_thinking!r} 无效")
    refs = [str(p) for p in (ref_images or []) if str(p).strip()]
    if model != "gemini-nano-banana-3":
        if any(Path(p).suffix.lower() in _VIDEO_SUFFIXES for p in refs):
            raise ValueError(f"{label} 非 Nano Banana 3 模型不支持视频附件")
    else:
        if len(refs) > 14:
            raise ValueError(f"{label} Nano Banana 3 最多支持 14 个附件")
        if task == "MASK_EDIT" and (len(refs) < 2 or Path(refs[1]).suffix.lower() != ".png"):
            raise ValueError(f"{label} MASK_EDIT 需要至少 2 张附件且第 2 张为 PNG 蒙版")
        if task == "UPSCALE" and not refs:
            raise ValueError(f"{label} UPSCALE 任务需要上传至少 1 张源图片")
        if task != "GENERATE" and not all(Path(p).suffix.lower() in _RASTER_SUFFIXES for p in refs):
            raise ValueError(f"{label} {task} 仅支持常规位图附件（PNG/JPEG/WebP/GIF/BMP）")
    return canonical_size, canonical_aspect


def apply_strategy(prompt: str, strategy: str, index: int) -> tuple[str, dict[str, Any]]:
    strategy = STRATEGY_ALIASES.get(strategy, strategy)
    if strategy == "Random Seed Salt":
        seed = random.randint(10000, 99999)
        return f"{prompt}\n(Random Seed: {seed}, Batch: {index + 1})", {"seed": seed}
    if strategy == "Simple Style Rotation":
        modifiers = ["Cinematic Lighting", "Wide Angle", "Close-up", "Cyberpunk Style", "Watercolor"]
        modifier = modifiers[index % len(modifiers)]
        return f"{prompt}, {modifier}", {"modifier": modifier}
    return prompt, {}


class QueueBusyError(ValueError):
    """The selected group was not started because concurrency is already full."""


def _save_queue_group_last_params(group: dict[str, Any]) -> None:
    """Save a group-level pre-dispatch snapshot (clean base prompt + mode metadata, never perturbed item text)."""
    base_params = group.get("base_params")
    items = group.get("items") or []
    if isinstance(base_params, GenerationParams):
        saved = GenerationParams.from_dict(base_params.public_dict())
    elif items and isinstance(items[0].get("params"), GenerationParams):
        saved = GenerationParams.from_dict(items[0]["params"].public_dict())
    else:
        return
    saved.extra["user_images"] = list(group.get("ref_images") or [])
    saved.extra["request_mode"] = "queue"
    saved.extra.pop("seed", None)
    saved.extra.pop("modifier", None)
    if group.get("queue_mode") == "prompts":
        prompt_lines = [
            str(it["params"].prompt).strip()
            for it in items
            if isinstance(it.get("params"), GenerationParams) and str(it["params"].prompt).strip()
        ]
        saved.prompt = prompt_lines[0] if prompt_lines else str(group.get("prompt") or "")
        saved.extra["queue_mode"] = "prompts"
        saved.extra["batch_count"] = len(prompt_lines) or len(items) or 1
        saved.extra["strategy"] = "仅参数变化"
        saved.extra["batch_prompts"] = prompt_lines if len(prompt_lines) > 1 else []
    else:
        base_prompt = str(group.get("prompt") or "").strip()
        if base_prompt:
            saved.prompt = str(group.get("prompt"))
        saved.extra["queue_mode"] = "repeat"
        saved.extra["batch_count"] = int(group.get("total_count") or len(items) or 1)
        saved.extra["strategy"] = str(group.get("strategy") or "仅参数变化")
        saved.extra["batch_prompts"] = []
    save_last_params(saved)


def _count_partial_succeeded_items(group: dict[str, Any], job: dict[str, Any], paths: list[str]) -> int:
    """Count distinct succeeded items (not raw image count) for legacy/summary-less partial jobs."""
    total_count = max(0, int(group.get("total_count") or 0))
    items = group.get("items") or []
    per_item_hits = sum(
        1 for item in items if any(Path(p).is_file() for p in (item.get("images") or []))
    )
    if per_item_hits > 0:
        succeeded = min(total_count, per_item_hits) if total_count else per_item_hits
    else:
        job_id = str(job.get("id") or "")
        job_token = f"_{job_id[:8]}_" if len(job_id) >= 8 else ""
        buckets: set[tuple[str, str]] = set()
        for raw_path in paths:
            stem = re.sub(r"_original$", "", Path(raw_path).stem)
            if job_token and job_token in stem:
                tail = stem.split(job_token, 1)[1]
                item_key = re.sub(r"_\d+$", "", tail) or tail
                buckets.add(("item", item_key))
            else:
                base_stem = re.sub(r"_\d+$", "", stem) or stem
                buckets.add(("stem", base_stem))
        succeeded = min(total_count, len(buckets)) if total_count else len(buckets)
    if total_count > 1 and succeeded >= total_count:
        succeeded = total_count - 1
    return max(0, succeeded)


class QueueService:
    def __init__(self, generation_service: GenerationService, request_timeout: int = 900) -> None:
        self.generation_service = generation_service
        self.request_timeout = request_timeout
        self._groups: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._runners: list[threading.Thread] = []
        self._paused = False
        self._stop_current = False
        self.on_change: Any = None

    def _notify(self) -> None:
        callback = self.on_change
        if callback is None:
            return
        try:
            callback()
        except Exception as exc:
            print(f"[WARN] Failed to persist queue state: {exc}")

    def submit_group(
        self,
        prompt: str,
        ref_images: list[str],
        batch_count: int,
        strategy: str,
        base_params: GenerationParams,
        param_arrays: dict[str, str],
        api_key: str,
        openai_api_key: str = "",
        *,
        prompts: list[str] | None = None,
        service_profile: dict[str, Any] | None = None,
    ) -> None:
        if prompts is not None:
            # Explicit multi-prompt package: one line = one independent request.
            # This path never applies a repetition count or random prompt suffix.
            clean_prompts = [str(item).strip() for item in prompts if str(item).strip()]
            if not clean_prompts:
                raise ValueError("多提示词任务包至少需要一条非空 Prompt。")
            batch_count = len(clean_prompts)
        else:
            batch_count = max(1, int(batch_count or 1))
        items = []
        aspects = parse_param_array(param_arrays.get("aspect_ratio", ""), batch_count, base_params.aspect_ratio, field="aspect_ratio")
        sizes = parse_param_array(param_arrays.get("image_size", ""), batch_count, base_params.image_size, field="image_size")
        searches = parse_param_array(
            param_arrays.get("enable_search", ""), batch_count, bool(base_params.enable_search),
            lambda v: parse_explicit_bool(v, "enable_search"), field="enable_search",
        )
        temps = parse_param_array(param_arrays.get("temperature", ""), batch_count, base_params.temperature, float, field="temperature")
        top_ps = parse_param_array(param_arrays.get("top_p", ""), batch_count, base_params.top_p, float, field="top_p")
        top_ks = parse_param_array(param_arrays.get("top_k", ""), batch_count, base_params.top_k, int, field="top_k")
        tokens = parse_param_array(param_arrays.get("max_output_tokens", ""), batch_count, base_params.max_output_tokens, int, field="max_output_tokens")
        tasks = parse_param_array(param_arrays.get("nano_banana_task", ""), batch_count, base_params.nano_banana_task, field="nano_banana_task")
        backgrounds = parse_param_array(param_arrays.get("nano_banana_background", ""), batch_count, base_params.nano_banana_background, field="nano_banana_background")
        thinkings = parse_param_array(param_arrays.get("nano_banana_thinking", ""), batch_count, base_params.nano_banana_thinking, field="nano_banana_thinking")
        image_searches = parse_param_array(
            param_arrays.get("nano_banana_search_images", ""), batch_count, bool(base_params.nano_banana_search_images),
            lambda v: parse_explicit_bool(v, "nano_banana_search_images"), field="nano_banana_search_images",
        )
        for idx in range(batch_count):
            if prompts is not None:
                item_prompt, extra = clean_prompts[idx], {}
            else:
                item_prompt, extra = apply_strategy(prompt, strategy, idx)
            params = GenerationParams.from_dict(base_params.public_dict())
            params.prompt = item_prompt
            params.aspect_ratio = aspects[idx]
            params.image_size = sizes[idx]
            params.enable_search = bool(searches[idx])
            params.temperature = temps[idx]
            params.top_p = top_ps[idx]
            params.top_k = top_ks[idx]
            params.max_output_tokens = tokens[idx]
            params.nano_banana_task = tasks[idx]
            params.nano_banana_background = backgrounds[idx]
            params.nano_banana_thinking = thinkings[idx]
            params.nano_banana_search_images = bool(image_searches[idx])
            params.extra["user_images"] = list(ref_images or [])
            params.extra.update(extra)
            try:
                canonical_size, canonical_aspect = validate_queue_item_values(
                    params, params.image_size, params.aspect_ratio, idx, ref_images=ref_images
                )
                params.image_size = canonical_size
                params.aspect_ratio = canonical_aspect
                params.normalize()
                if service_profile is not None:
                    from .custom_images import validate_custom
                    validate_custom(service_profile, params, ref_images)
            except Exception as exc:
                detail = str(exc)
                if detail.startswith(f"第 {idx + 1} 项"):
                    raise
                raise ValueError(f"第 {idx + 1} 项参数无效：{detail}") from None
            items.append(
                {
                    "index": idx,
                    "status": "pending",
                    "params": params,
                    "images": [],
                    "text": "",
                    "error": "",
                    "started_at": "",
                    "finished_at": "",
                }
            )
        group = {
            "id": f"grp_{uuid4().hex[:16]}",
            "service_revision": service_profile['revision'] if service_profile else 'official',
            'grsai': bool(service_profile and service_profile['protocol'] == 'grsai'),
            'ratio_only': bool(service_profile and service_profile['protocol'] == 'grsai'
                               and service_profile['model'] in ('gpt-image-2', 'gpt-image-2.5', 'gpt-image-2.6')),
            "service_label": (f"{service_profile.get('api_name') or service_profile['provider']} · "
                              f"{service_profile['base_url']} · {service_profile['model']}"
                              if service_profile else ('OpenAI 官方' if base_params.model_name.startswith('gpt-image-') else 'Google 官方')),
            "prompt": prompt,
            "status": "pending",
            "done_count": 0,
            "processed_count": 0,
            "succeeded_count": 0,
            "failed_count": 0,
            "missing_count": 0,
            "total_count": batch_count,
            "result_count": 0,
            "error_msg": "",
            "strategy": strategy,
            "queue_mode": "prompts" if prompts is not None else "repeat",
            "ref_images": list(ref_images or []),
            "api_key": api_key,
            "openai_api_key": openai_api_key,
            "base_params": copy.deepcopy(base_params),
            "items": items,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "started_at": "",
            "finished_at": "",
            "md_dir": "",
            "skip_item_requested": False,
            "skip_group_requested": False,
            "abort_requested": False,
        }
        with self._lock:
            self._groups.append(group)
        self._notify()

    def ensure_running(self, target_group_id: str | None = None) -> None:
        with self._lock:
            self._runners = [runner for runner in self._runners if runner.is_alive()]
            target_count = self.generation_service.max_concurrency
            while len(self._runners) < target_count:
                runner = threading.Thread(target=self._run_loop, args=(target_group_id,), daemon=True)
                self._runners.append(runner)
                runner.start()

    def set_concurrency(self, value: int) -> None:
        self.generation_service.set_max_concurrency(value)

    def wait_for_idle(self, timeout: float = 5.0) -> bool:
        """Wait for selected-group runners to flush their terminal persistence."""
        end = time.monotonic() + timeout
        for runner in list(self._runners):
            if runner is not threading.current_thread():
                runner.join(max(0.0, end - time.monotonic()))
        return not any(runner.is_alive() for runner in self._runners)

    def update_group_credentials(
        self,
        group_id: str,
        google_key: str | None = None,
        openai_key: str | None = None,
    ) -> None:
        """Keep supplied credentials in memory for this process only (supports clearing)."""
        with self._lock:
            index = self._find_index(group_id)
            if index is None:
                raise ValueError("任务组不存在；请重新选择")
            group = self._groups[index]
            if google_key is not None:
                group["api_key"] = google_key
            if openai_key is not None:
                group["openai_api_key"] = openai_key
            self._notify()

    def move_group(self, group_id: str, direction: int) -> None:
        with self._lock:
            idx = self._find_index(group_id)
            if idx is None or self._groups[idx]["status"] != "pending":
                return
            new_idx = idx + direction
            if new_idx < 0 or new_idx >= len(self._groups):
                return
            if self._groups[new_idx]["status"] != "pending":
                return
            self._groups[idx], self._groups[new_idx] = self._groups[new_idx], self._groups[idx]

    def delete_group(self, group_id: str) -> None:
        with self._lock:
            idx = self._find_index(group_id)
            if idx is None:
                return
            if self._groups[idx]["status"] == "running":
                self._groups[idx]["status"] = "canceled"
                self._groups[idx]["error_msg"] = "Canceled while running."
                self._groups[idx]["skip_group_requested"] = True
                self._notify()
                return
            self._groups.pop(idx)
        self._notify()

    def _target_group(self, group_id: str | None = None) -> dict[str, Any] | None:
        if group_id:
            idx = self._find_index(group_id)
            if idx is not None:
                return self._groups[idx]
        for group in self._groups:
            if group["status"] == "running":
                return group
        return None

    def skip_item(self, group_id: str | None = None) -> None:
        with self._lock:
            group = self._target_group(group_id)
            if group:
                group["skip_item_requested"] = True
        self._notify()

    def skip_group(self, group_id: str | None = None) -> None:
        with self._lock:
            group = self._target_group(group_id)
            if group:
                group["skip_group_requested"] = True
        self._notify()

    def abort(self) -> None:
        with self._lock:
            self._paused = True
            self._stop_current = True
            for group in self._groups:
                if group["status"] == "running":
                    group["abort_requested"] = True
                    group["skip_group_requested"] = True
        self._notify()

    def resume(self) -> None:
        with self._lock:
            self._paused = False
            self._stop_current = False
            # Only claiming a fresh run may clear its abort flag. An old
            # worker may still be waiting for a generation slot.
        self.ensure_running()

    def resume_group(self, group_id: str) -> None:
        """Start only an explicitly selected pending group, never other drafts."""
        self.start_group(group_id)

    def start_group(
        self,
        group_id: str,
        *,
        google_key: str | None = None,
        openai_key: str | None = None,
        explicit_google: bool = False,
        explicit_openai: bool = False,
        resolved_key: str | None = None,
        concurrency: int | None = None,
        service_profile: dict[str, Any] | None = None,
    ) -> None:
        """Atomically validate, claim, bind immutable run credentials, and start one group.

        Rejected requests (missing group, non-pending status, concurrency full, or missing key)
        never mutate credentials, concurrency, or any other group's state.
        """
        with self._lock:
            index = self._find_index(group_id)
            if index is None:
                raise ValueError("任务组不存在；请重新选择")
            group = self._groups[index]
            if group["status"] != "pending":
                raise ValueError("只能启动等待中的普通任务组")
            self._runners = [runner for runner in self._runners if runner.is_alive()]
            current_limit = max(1, self.generation_service.max_concurrency)
            target_limit = max(1, int(concurrency)) if concurrency is not None else current_limit
            if len(self._runners) >= target_limit:
                raise QueueBusyError(
                    f"普通队列并发已满（{len(self._runners)}/{target_limit}）；该组尚未启动，请等待当前任务完成或调高并发后重试。"
                )
            model = group["base_params"].model_name
            is_openai = model.startswith("gpt-image-")
            if group.get('service_revision', 'official') != (service_profile['revision'] if service_profile else 'official'):
                raise ValueError('服务配置已变化，请核对后重新保存任务组。')
            if service_profile:
                from .custom_images import validate_custom
                for item in group['items']:
                    validate_custom(service_profile, item['params'], group['ref_images'])
            if resolved_key is not None and not str(resolved_key).strip():
                if is_openai:
                    raise ValueError("未启动：该 OpenAI 图像模型需要 API Key。请在主页设置填入当前 OpenAI Key 后重试（不会写入 SQLite）。")
                raise ValueError("未启动：该 Google 图像模型需要 API Key。请在主页设置填入当前 Google Key 后重试（不会写入 SQLite）。")
            # All validations passed — now atomically claim the group and bind credentials.
            if concurrency is not None:
                self.generation_service.set_max_concurrency(target_limit)
            if explicit_google and google_key is not None:
                group["api_key"] = google_key
            if explicit_openai and openai_key is not None:
                group["openai_api_key"] = openai_key
            effective_google = (
                str(resolved_key).strip() if (resolved_key is not None and not is_openai) else str(group.get("api_key") or "")
            )
            effective_openai = (
                str(resolved_key).strip() if (resolved_key is not None and is_openai) else str(group.get("openai_api_key") or "")
            )
            run_creds = (effective_google, effective_openai)
            self._paused = False
            self._stop_current = False
            group["status"] = "running"
            group["started_at"] = datetime.now().isoformat(timespec="seconds")
            group["skip_item_requested"] = False
            group["skip_group_requested"] = False
            group["abort_requested"] = False
            try:
                log_queue_group_to_md(group, phase="published")
            except Exception as exc:
                print(f"[WARN] Failed to write initial queue MD: {exc}")
            _save_queue_group_last_params(group)
            runner = threading.Thread(
                target=self._run_claimed_group, args=(group, run_creds, service_profile), daemon=True
            )
            self._runners.append(runner)
            runner.start()
        self._notify()

    def _run_claimed_group(self, group: dict[str, Any], run_creds: tuple[str, str], service_profile=None) -> None:
        self._notify()
        self._run_group(group, run_creds=run_creds, service_profile=service_profile)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._groups)

    def get_group(self, group_id: str) -> dict[str, Any] | None:
        with self._lock:
            index = self._find_index(str(group_id or "").strip())
            return copy.deepcopy(self._groups[index]) if index is not None else None

    def claim_for_batch(self, group_id: str) -> dict[str, Any] | None:
        """Atomically prevent normal queue execution before a remote Batch is created."""
        with self._lock:
            index = self._find_index(str(group_id or "").strip())
            if index is None or self._groups[index]["status"] != "pending":
                return None
            self._groups[index]["status"] = "batch_submitting"
            self._groups[index]["error_msg"] = ""
            self._notify()
            return copy.deepcopy(self._groups[index])

    def release_batch_claim(self, group_id: str, error: str) -> None:
        with self._lock:
            index = self._find_index(str(group_id or "").strip())
            if index is not None and self._groups[index]["status"] == "batch_submitting":
                self._groups[index]["status"] = "pending"
                self._groups[index]["error_msg"] = str(error)[:500]
        self._notify()

    def mark_batch_submitted(self, group_id: str, job_id: str) -> None:
        with self._lock:
            index = self._find_index(str(group_id or "").strip())
            if index is not None:
                group = self._groups[index]
                group["status"] = "batch_submitted"
                group["batch_job_id"] = job_id
                group["error_msg"] = ""
                try:
                    log_queue_group_to_md(group, phase="batch_submitted")
                except Exception as exc:
                    print(f"[WARN] Failed to write batch publish MD: {exc}")
        self._notify()

    def sync_batch_jobs(self, store: Any) -> None:
        """Link durable server task state/results back to submitted queue groups."""
        changed = False
        with self._lock:
            for group in self._groups:
                job = getattr(store, 'get_public', store.get)(group['batch_job_id']) if group.get('batch_job_id') else None
                if not job:
                    continue
                before = (
                    group["status"], group.get("result_count"), group.get("done_count"),
                    group.get("succeeded_count"), group.get("failed_count"), group.get("missing_count"),
                    group.get("batch_remote_status"), group.get("batch_remote_id"),
                    group.get("batch_job_status"), group.get("batch_poll_attempts"),
                    group.get("batch_updated_at"), group.get("batch_live_error"), group.get("error_msg"),
                )
                group["batch_remote_status"] = job.get("remote_status") or job.get("status")
                group["batch_remote_id"] = job.get("remote_id") or ""
                group["batch_job_status"] = job.get("status") or ""
                group["batch_poll_attempts"] = int(job.get("poll_attempts") or 0)
                group["batch_updated_at"] = job.get("updated_at") or ""
                group["batch_next_check_at"] = float(job.get("next_check_at") or 0.0)
                group["batch_live_error"] = job.get("error") or ""
                if group["status"] in {"pending", "running", "batch_submitting"}:
                    continue
                if job["status"] in {"completed", "partial", "failed", "cancelled", "expired", "incomplete", "unknown"}:
                    raw_paths = [p for p in (job.get("result_json") or []) if Path(p).is_file()]
                    paths: list[str] = []
                    seen_paths: set[str] = set()
                    for p in raw_paths:
                        k = os.path.normcase(str(Path(p).resolve()))
                        if k not in seen_paths:
                            seen_paths.add(k)
                            paths.append(p)
                    summary = job.get("summary_json") if isinstance(job.get("summary_json"), dict) else {}
                    group["batch_result_images"] = paths
                    group["result_count"] = len(paths)
                    if summary and isinstance(summary.get("items"), list):
                        group["batch_summary"] = summary
                        by_idx = {str(rec.get("id")): rec for rec in summary["items"]}
                        for item in group.get("items", []):
                            rec = by_idx.get(str(item.get("index")))
                            if rec:
                                item["status"] = rec.get("status") or item.get("status", "pending")
                                item["images"] = [p for p in (rec.get("images") or []) if Path(p).is_file()]
                                item["error"] = rec.get("error") or ""
                        group["processed_count"] = int(summary.get("processed") or 0)
                        group["succeeded_count"] = int(summary.get("succeeded") or 0)
                        group["failed_count"] = int(summary.get("failed") or 0)
                        group["missing_count"] = int(summary.get("missing") or 0)
                        group["done_count"] = group["processed_count"]
                    elif job["status"] == "completed":
                        group["done_count"] = group["total_count"]
                        group["processed_count"] = group["total_count"]
                        group["succeeded_count"] = group["total_count"]
                        group["failed_count"] = 0
                        group["missing_count"] = 0
                    elif job["status"] == "partial":
                        raw_succ = summary.get("succeeded") if isinstance(summary, dict) else None
                        raw_fail = summary.get("failed") if isinstance(summary, dict) else None
                        raw_miss = summary.get("missing") if isinstance(summary, dict) else None
                        raw_proc = summary.get("processed") if isinstance(summary, dict) else None
                        if isinstance(raw_succ, int) and isinstance(raw_fail, int):
                            succeeded = max(0, raw_succ)
                            failures = max(0, raw_fail)
                            missing = max(0, int(raw_miss or 0))
                            processed = max(0, int(raw_proc if isinstance(raw_proc, int) else (succeeded + failures)))
                        else:
                            succeeded = _count_partial_succeeded_items(group, job, paths)
                            failures = max(0, group["total_count"] - succeeded)
                            missing = 0
                            processed = succeeded + failures
                        group["done_count"] = processed
                        group["processed_count"] = processed
                        group["succeeded_count"] = succeeded
                        group["failed_count"] = failures
                        group["missing_count"] = missing
                    else:
                        group["done_count"] = 0
                        group["processed_count"] = 0
                        group["succeeded_count"] = 0
                        group["failed_count"] = group["total_count"] if job["status"] == "failed" else 0
                        group["missing_count"] = 0
                    group["status"] = job["status"]
                    group["error_msg"] = job.get("error", "")
                    group["finished_at"] = job.get("finished_at") or datetime.now().isoformat(timespec="seconds")
                    md_sig = [job["status"], len(paths), group["succeeded_count"], group["failed_count"], group["missing_count"]]
                    if group.get("md_logged_terminal") != md_sig:
                        try:
                            log_queue_group_to_md(group, phase=job["status"])
                            group["md_logged_terminal"] = md_sig
                        except Exception as exc:
                            print(f"[WARN] Failed to update batch terminal MD: {exc}")
                after = (
                    group["status"], group.get("result_count"), group.get("done_count"),
                    group.get("succeeded_count"), group.get("failed_count"), group.get("missing_count"),
                    group.get("batch_remote_status"), group.get("batch_remote_id"),
                    group.get("batch_job_status"), group.get("batch_poll_attempts"),
                    group.get("batch_updated_at"), group.get("batch_live_error"), group.get("error_msg"),
                )
                if before != after:
                    changed = True
        if changed:
            self._notify()

    def rows(self) -> list[list[Any]]:
        rows = []
        for display_index, group in enumerate(self.snapshot(), start=1):
            rows.append(
                [
                    group["id"],
                    STATUS_LABELS.get(group["status"], group["status"]),
                    f"{group['done_count']}/{group['total_count']}",
                    group["result_count"],
                    group["prompt"][:80],
                    group.get("error_msg", ""),
                ]
            )
        return rows

    def group_choices(self) -> list[str]:
        return [group["id"] for group in self.snapshot()]

    def log_text(self) -> str:
        groups = self.snapshot()
        lines = [f"队列状态 @ {datetime.now().strftime('%H:%M:%S')}"]
        if not groups:
            lines.append("（当前无任务组）")
            return "\n".join(lines)
        now_ts = time.time()
        for display_index, group in enumerate(groups, start=1):
            bp = group.get("base_params")
            model = bp.model_name if isinstance(bp, GenerationParams) else ""
            size = bp.image_size if isinstance(bp, GenerationParams) else ""
            ar = aspect_key(bp.aspect_ratio) if isinstance(bp, GenerationParams) else ""
            refs = len(group.get("ref_images") or [])
            mode_cn = "多提示词" if group.get("queue_mode") == "prompts" else "重复抽卡"
            lines.append(
                f"[{display_index}] {STATUS_LABELS.get(group['status'], group['status'])} ({group['id']}) · "
                f"{mode_cn} · {model} {size} {ar} · 附件={refs} · "
                f"进度={group['done_count']}/{group['total_count']} "
                f"(成功 {group.get('succeeded_count', group['done_count'])} / 失败 {group.get('failed_count', 0)} / 缺失 {group.get('missing_count', 0)}) · "
                f"图片={group['result_count']} · Prompt={group['prompt'][:50]}"
            )
            if group.get("batch_job_id"):
                rid = group.get("batch_remote_id") or "尚无远端ID"
                rstat = group.get("batch_remote_status") or "尚无"
                jstat = group.get("batch_job_status") or group["status"]
                polls = int(group.get("batch_poll_attempts") or 0)
                upd = group.get("batch_updated_at") or "—"
                nxt = float(group.get("batch_next_check_at") or 0.0)
                nxt_str = f" · 下次查询约 {max(0, int(round(nxt - now_ts)))}s" if nxt > now_ts and jstat in {"submitted", "running"} else ""
                lines.append(
                    f"  Batch: 本地={group['batch_job_id'][:8]} | 远端ID={rid} | "
                    f"当前状态={jstat} | 远端返回={rstat} | 已查询 {polls} 次 | 更新={upd}{nxt_str}"
                )
            if group.get("batch_live_error") and group.get("batch_live_error") != group.get("error_msg"):
                lines.append(f"  实时提示: {group['batch_live_error']}")
            if group.get("error_msg"):
                lines.append(f"  错误: {group['error_msg']}")
            active_or_err_items = [
                it for it in group.get("items", [])
                if it.get("status") in {"running", "failed", "missing"} or it.get("error")
            ]
            for it in active_or_err_items[:6]:
                idx = int(it.get("index", 0)) + 1
                err = f" ({it['error'][:80]})" if it.get("error") else ""
                lines.append(f"  - 第 {idx} 项: {STATUS_LABELS.get(it.get('status', ''), it.get('status', ''))}{err}")
        return "\n".join(lines)

    def gallery_paths(self) -> list[str]:
        paths: list[str] = []
        seen: set[str] = set()
        def _add(image_path: str) -> None:
            if not image_path or not os.path.exists(image_path):
                return
            try:
                key = os.path.normcase(str(Path(image_path).resolve()))
            except OSError:
                key = os.path.normcase(os.path.abspath(image_path))
            if key in seen:
                return
            seen.add(key)
            paths.append(image_path)
        for group in self.snapshot():
            for image_path in group.get("batch_result_images", []):
                _add(image_path)
            for item in group.get("items", []):
                for image_path in item.get("images", []):
                    _add(image_path)
        return paths

    def _find_index(self, group_id: str) -> int | None:
        for idx, group in enumerate(self._groups):
            if str(group["id"]) == str(group_id):
                return idx
        return None

    def _next_group(self, target_group_id: str | None = None) -> dict[str, Any] | None:
        for group in self._groups:
            if group["status"] == "pending" and (target_group_id is None or group["id"] == target_group_id):
                return group
        return None

    def _run_loop(self, target_group_id: str | None = None) -> None:
        while True:
            with self._lock:
                if self._paused:
                    return
                group = self._next_group(target_group_id)
                if not group:
                    return
                group["status"] = "running"
                group["started_at"] = datetime.now().isoformat(timespec="seconds")
                self._stop_current = False
                group["skip_item_requested"] = False
                group["skip_group_requested"] = False
                group["abort_requested"] = False
            _save_queue_group_last_params(group)
            self._notify()
            self._run_group(group)

    def _run_group(self, group: dict[str, Any], run_creds: tuple[str, str] | None = None, service_profile=None) -> None:
        for item in group["items"]:
            with self._lock:
                if group.get("skip_group_requested") or group.get("abort_requested") or group["status"] == "canceled":
                    item["status"] = "skipped"
                    continue
                item["status"] = "running"
                item["started_at"] = datetime.now().isoformat(timespec="seconds")
            self._run_item(group, item, run_creds=run_creds, service_profile=service_profile)
            with self._lock:
                item["finished_at"] = datetime.now().isoformat(timespec="seconds")
                group["done_count"] = len([x for x in group["items"] if x["status"] in TERMINAL_STATUSES])
                group["processed_count"] = group["done_count"]
                group["succeeded_count"] = len([x for x in group["items"] if x["status"] == "completed"])
                group["failed_count"] = len([x for x in group["items"] if x["status"] == "failed"])
                group["missing_count"] = 0
                group["result_count"] = sum(len(x.get("images", [])) for x in group["items"])
            self._notify()
            time.sleep(0.2)
        with self._lock:
            statuses = [item["status"] for item in group["items"]]
            if group["status"] == "canceled" or group.get("abort_requested"):
                group["status"] = "canceled"
                group["error_msg"] = group.get("error_msg") or "Aborted by user."
            elif all(status == "completed" for status in statuses):
                group["status"] = "completed"
            elif all(status in {"skipped", "canceled"} for status in statuses):
                group["status"] = "skipped"
            elif any(status == "completed" for status in statuses):
                group["status"] = "partial"
            else:
                group["status"] = "failed"
            failures = [item.get("error") for item in group["items"] if item.get("error")]
            failures.sort(key=lambda message: IN_FLIGHT_WARNING not in message)
            if failures:
                group["error_msg"] = "; ".join(failures[:3])
            group["finished_at"] = datetime.now().isoformat(timespec="seconds")
            try:
                log_queue_group_to_md(group, phase=group["status"])
            except Exception as exc:
                print(f"[WARN] Failed to export queue group: {exc}")
            # Persist the terminal snapshot before releasing the lock that
            # guards get_group(), so an immediate restart cannot observe a
            # completed in-memory group but a stale "running" DB row.
            self._notify()

    def _run_item(self, group: dict[str, Any], item: dict[str, Any],
                  run_creds: tuple[str, str] | None = None, service_profile=None) -> None:
        if group.get('service_revision', 'official') != (service_profile['revision'] if service_profile else 'official'):
            item.update(status='failed', error='任务组与服务不匹配，未发送。')
            return
        google_key, openai_key = run_creds if run_creds is not None else (
            group["api_key"], group.get("openai_api_key", "")
        )
        # Latch cancellation per item. Clearing a one-shot skip for the next
        # item must never revive a detached worker waiting for a semaphore.
        stopped = False
        in_flight = False

        def stop_requested() -> bool:
            nonlocal stopped
            with self._lock:
                if not stopped and (group.get("skip_item_requested") or group.get("skip_group_requested")
                                    or group.get("abort_requested") or group["status"] == "canceled"):
                    stopped = True
                    group["skip_item_requested"] = False
                    item["status"] = "skipped"
                    item["error"] = "已跳过。" + (IN_FLIGHT_WARNING if in_flight else "未发送新请求。")
                return stopped

        def check_dispatch(dispatching: bool) -> None:
            nonlocal in_flight
            with self._lock:
                if stop_requested():
                    raise CancelledError()
                in_flight = dispatching

        def invoke_generate() -> tuple[str, list[str]]:
            with suppress_last_params(), queue_generation_guard(check_dispatch):
                check_dispatch(True)
                text, images = self.generation_service.generate(
                    google_key, item["params"], [], group["ref_images"], openai_api_key=openai_key,
                    **({'service_profile': service_profile} if service_profile else {}),
                )
                return text, images

        executor = ThreadPoolExecutor(max_workers=1)
        try:
            for attempt in range(3):
                with self._lock:
                    if stop_requested():
                        return
                    future = executor.submit(invoke_generate)
                deadline = time.monotonic() + self.request_timeout
                while not future.done():
                    with self._lock:
                        if stop_requested():
                            return
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            stopped = True
                            item["status"] = "failed"
                            item["error"] = f"Request timed out after {self.request_timeout} seconds."
                            if in_flight:
                                item["error"] += IN_FLIGHT_WARNING
                            return
                    wait([future], timeout=min(0.1, remaining))
                with self._lock:
                    error = future.exception()
                    if isinstance(error, OpenAIConnectError):
                        in_flight = False
                    if stop_requested():
                        return
                    if error is None:
                        text, images = future.result()
                        item.update(text=text, images=images, status="completed" if images or text else "failed")
                        if not images and not text:
                            item["error"] = "No output returned."
                        return
                    # Only a pre-dispatch connect timeout is safe to retry.
                    if not isinstance(error, OpenAIConnectError) or attempt == 2:
                        item.update(status="failed", error=str(error))
                        return
                # Preserve the 5/10 second delays, checking for skips and aborts
                # at the same interval as the running request monitor.
                for _ in range(50 * (2 ** attempt)):
                    if stop_requested():
                        return
                    time.sleep(0.1)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
