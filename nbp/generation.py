from __future__ import annotations

import json
import mimetypes
import os
import ssl
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import requests
from google import genai
from google.genai import types

from .config import GEMINI_IMAGE_MODELS, NANO_BANANA_2_LITE_MODEL, NANO_BANANA_3_MODEL
from .diagnostics import event, traced
from .nano_banana_3 import (
    LOSSLESS_TASKS, build_nano_banana_config, developer_files, generate_lossless_interaction,
    google_api_key, grounding_links, nano_banana_current_content, nano_banana_media_part,
)
from .params import GenerationParams, is_custom_size, save_last_params, suppress_last_params, ui_aspect_to_vertex
from .openai_images import call_openai_images, is_openai_image_model
from .png_metadata import detect_format, save_generated_image
from .costing import record_sync_estimate


IMAGE_MODELS = frozenset(GEMINI_IMAGE_MODELS)


# Keep the queue's cancellation check local to this worker and out of serialized
# generation parameters. Other callers and custom generate() signatures stay unchanged.
_queue_guard: ContextVar[Callable[[bool], None] | None] = ContextVar("queue_guard", default=None)


@contextmanager
def queue_generation_guard(check: Callable[[bool], None]):
    token = _queue_guard.set(check)
    try:
        yield
    finally:
        _queue_guard.reset(token)


class GeminiTransportError(RuntimeError):
    """Gemini's HTTP transport failed before a usable response arrived."""


def _gemini_transport_error(exc: Exception) -> tuple[GeminiTransportError, bool] | None:
    # Requests, urllib3 and HTTPX wrap OpenSSL exceptions differently.
    pending = [exc]
    seen = set()
    interrupted = False
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        if isinstance(error, ssl.SSLCertVerificationError):
            return GeminiTransportError("Gemini TLS 证书验证失败。请检查系统时间、代理和证书配置后重试。"), False
        if isinstance(error, ssl.SSLEOFError) or (
            isinstance(error, (ssl.SSLError, httpx.HTTPError, requests.RequestException))
            and "eof occurred in violation of protocol" in str(error).lower()
        ):
            interrupted = True
        pending.extend(item for item in (
            error.__cause__, error.__context__, getattr(error, "reason", None), *error.args,
        ) if isinstance(item, BaseException))
    if not interrupted:
        return None
    if isinstance(exc, httpx.ConnectError):
        return GeminiTransportError("连接 Gemini 时 TLS 握手中断。已重试一次，请检查网络或代理后再试。"), True
    return GeminiTransportError("与 Gemini 的 TLS 连接中断，未收到完整响应。请检查网络或代理后手动重试。"), False


def _gemini_generate_request(send: Callable[[], types.GenerateContentResponse]) -> types.GenerateContentResponse:
    guard = _queue_guard.get()
    for attempt in range(2):
        if guard:
            guard(True)
        try:
            return send()
        except (ssl.SSLError, httpx.HTTPError, requests.RequestException) as exc:
            failure = _gemini_transport_error(exc)
            if failure is None:
                raise
            error, retry_during_connect = failure
            if not retry_during_connect or attempt:
                raise error from None
            event('RETRY', attempt=2, delay_s=0.5, exception=type(exc).__name__, reason='TLS handshake EOF')
            if guard:
                guard(False)
            time.sleep(0.5)
    raise AssertionError("Unreachable Gemini retry state")


class GenerationService:
    def __init__(self, max_concurrency: int = 1) -> None:
        self._limit = max(1, int(max_concurrency))
        self._desired_limit = self._limit
        self._semaphore = threading.BoundedSemaphore(self._limit)
        self._lock = threading.Lock()
        self._active = 0
        self._waiting = 0

    @property
    def max_concurrency(self) -> int:
        return self._desired_limit

    def set_max_concurrency(self, value: int) -> None:
        value = max(1, int(value or 1))
        with self._lock:
            self._desired_limit = value
            if value == self._limit:
                return
            if self._active or self._waiting:
                return
            self._apply_limit_locked(value)

    def _apply_limit_locked(self, value: int) -> None:
        self._limit = value
        self._semaphore = threading.BoundedSemaphore(value)

    def generate(
        self,
        api_key: str,
        params: GenerationParams,
        history_messages: list[dict[str, Any]] | None = None,
        user_images: list[str] | None = None,
        openai_api_key: str = "",
        *,
        response_content: dict[str, Any] | None = None,
        save_last: bool = True,
        service_profile: dict[str, Any] | None = None,
    ) -> tuple[str, list[str]]:
        guard = _queue_guard.get()
        with self._lock:
            semaphore = self._semaphore
            self._waiting += 1
        acquired = False
        try:
            if guard:
                while not acquired:
                    guard(False)
                    acquired = semaphore.acquire(timeout=0.1)
            else:
                acquired = semaphore.acquire()
            with self._lock:
                self._waiting -= 1
                self._active += 1
            if guard:
                guard(True)
            ctx = nullcontext() if save_last else suppress_last_params()
            with ctx:
                if service_profile is not None:
                    from .custom_images import generate_custom
                    return generate_custom(service_profile, params, user_images or [], history_messages or [])
                if is_openai_image_model(params.model_name):
                    return call_openai_images(openai_api_key, params, history_messages or [], user_images or [])
                if response_content is not None and params.model_name == NANO_BANANA_3_MODEL:
                    return call_gemini_vertex(
                        api_key, params, history_messages or [], user_images or [], response_content=response_content,
                    )
                return call_gemini_vertex(api_key, params, history_messages or [], user_images or [])
        finally:
            if acquired:
                semaphore.release()
            with self._lock:
                if acquired:
                    self._active -= 1
                else:
                    self._waiting -= 1
                if not self._active and not self._waiting and self._desired_limit != self._limit:
                    self._apply_limit_locked(self._desired_limit)


def create_client(explicit_key: str | None = None, project: str | None = None, location: str = "global") -> genai.Client:
    project_id = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    api_key = explicit_key or os.environ.get("GOOGLE_CLOUD_API_KEY")
    if project_id:
        try:
            return genai.Client(vertexai=True, project=project_id, location=location)
        except Exception as exc:
            print(f"[WARN] Vertex client failed, falling back to API key mode: {exc}")
    if api_key:
        return genai.Client(vertexai=False, api_key=api_key)
    raise RuntimeError("Cannot create Google GenAI client: no Vertex project or API key is configured.")


def build_generate_config(params: GenerationParams, want_image: bool, want_thinking: bool) -> types.GenerateContentConfig:
    params = GenerationParams.from_dict(params.public_dict())
    if params.model_name == NANO_BANANA_3_MODEL:
        return build_nano_banana_config(params)
    safety_settings = [
        types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="OFF"),
        types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="OFF"),
        types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="OFF"),
        types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="OFF"),
    ]
    cfg_kwargs: dict[str, Any] = {
        "temperature": params.temperature,
        "top_p": params.top_p,
        "top_k": params.top_k,
        "max_output_tokens": params.max_output_tokens,
        "safety_settings": safety_settings,
    }
    if params.enable_search:
        cfg_kwargs["tools"] = [{"google_search": {}}]
    if params.system_instruction.strip() and not want_image:
        cfg_kwargs["system_instruction"] = params.system_instruction.strip()
    if want_image:
        try:
            image_config = types.ImageConfig(
                aspect_ratio=ui_aspect_to_vertex(params.aspect_ratio),
                image_size=(None if params.model_name == 'gemini-2.5-flash-image' else
                            '1024px' if params.model_name == NANO_BANANA_2_LITE_MODEL else params.image_size),
            )
        except Exception as exc:
            print(f"[WARN] ImageConfig rejected image_size; using aspect ratio only: {exc}")
            image_config = types.ImageConfig(aspect_ratio=ui_aspect_to_vertex(params.aspect_ratio))
        cfg_kwargs["response_modalities"] = ["TEXT", "IMAGE"]
        cfg_kwargs["image_config"] = image_config
    if want_thinking:
        try:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(include_thoughts=True)
        except Exception as exc:
            print(f"[WARN] ThinkingConfig ignored: {exc}")
    return types.GenerateContentConfig(**cfg_kwargs)


def file_to_image_part(path: str) -> types.Part:
    mime, _ = mimetypes.guess_type(path)
    if not mime:
        mime = "image/png"
    with open(path, "rb") as handle:
        return types.Part.from_bytes(data=handle.read(), mime_type=mime)


def _debug_print_send(params, contents, config, version):
    options = config.model_dump(exclude_none=True, exclude={'http_options'})
    extra = config.http_options.extra_body if config.http_options else {}
    for key in ('generationConfig', 'tools'):
        if extra and key in extra:
            options[key] = extra[key]
    parts = [part for turn in contents for part in turn.parts or []]
    event('SEND', api='generateContent', version=version, task=params.nano_banana_task,
          history_turns=max(0, len(contents) - 1), config=options,
          text=[p.text for p in contents[-1].parts if p.text] if contents else [],
          media_count=sum(bool(p.inline_data or p.file_data) for p in parts),
          inline_bytes=sum(len(p.inline_data.data or b'') for p in parts if p.inline_data))


def _debug_print_recv(response):
    usage = getattr(response, 'usage_metadata', None)
    candidates = getattr(response, 'candidates', None) or []
    event('RECV', response_id=getattr(response, 'response_id', None),
          model_version=getattr(response, 'model_version', None),
          finish_reason=[getattr(c, 'finish_reason', None) for c in candidates],
          usage=usage.model_dump(exclude_none=True) if usage else None,
          text=[p.text for c in candidates for p in getattr(c.content, 'parts', None) or [] if p.text and not p.thought])


def _content_from_message(message: dict[str, Any], *, nano_banana_3: bool = False) -> types.Content | None:
    if nano_banana_3 and message.get("gemini_content"):
        return types.Content.model_validate(message["gemini_content"])
    parts = []
    if message.get("text"):
        parts.append(types.Part.from_text(text=message["text"]))
    images = message.get("images", []) or []
    if message.get("nano_banana_task") == "MASK_EDIT":
        images = images[:1] + images[2:]
    for image in images:
        if Path(image).suffix.lower() == ".svg":
            continue
        try:
            parts.append(nano_banana_media_part(image) if nano_banana_3 else file_to_image_part(image))
        except Exception as exc:
            print(f"[WARN] Skipped history image {image}: {exc}")
    if not parts:
        return None
    role = "user" if message.get("role") == "user" else "model"
    return types.Content(role=role, parts=parts)


@traced('Gemini')
def call_gemini_vertex(
    api_key: str,
    params: GenerationParams,
    history_messages: list[dict[str, Any]],
    user_images: list[str],
    *,
    response_content: dict[str, Any] | None = None,
    save_last: bool = True,
) -> tuple[str, list[str]]:
    params = GenerationParams.from_dict(params.public_dict())
    nano_banana_3 = params.model_name == NANO_BANANA_3_MODEL
    if nano_banana_3:
        api_key = google_api_key(api_key)
    contents: list[types.Content] = []
    if not nano_banana_3 or params.nano_banana_task == "GENERATE":
        for message in history_messages or []:
            content = _content_from_message(message, nano_banana_3=nano_banana_3)
            if content:
                contents.append(content)

    if nano_banana_3:
        if params.nano_banana_task == "UPSCALE" and not user_images:
            recent = next((message for message in reversed(history_messages) if message.get("role") == "model" and message.get("images")), {})
            user_images = [path for path in recent.get("images", []) if Path(path).suffix.lower() != ".svg"]
        current = nano_banana_current_content(params, user_images)
        contents.append(current)
    else:
        current_parts = []
        # Image models accept instructions in the user prompt; contents roles are user/model.
        if params.model_name in IMAGE_MODELS and params.system_instruction.strip():
            current_parts.append(types.Part.from_text(text=params.system_instruction.strip()))
        if params.prompt:
            current_parts.append(types.Part.from_text(text=params.prompt))
        for image in user_images or []:
            try:
                current_parts.append(file_to_image_part(image))
            except Exception as exc:
                print(f"[WARN] Skipped input image {image}: {exc}")
        if current_parts:
            contents.append(types.Content(role="user", parts=current_parts))

    client = create_client(api_key, location="global")
    api_version = "v1" if getattr(client, "vertexai", False) is True else "v1beta"
    # Persist before file uploads and before the generation call. A dispatched
    # failure is still the "last parameters" the user should be able to recover.
    if save_last:
        save_last_params(params)
    upload_context = developer_files(client, contents) if nano_banana_3 and api_version == "v1beta" else nullcontext(contents)
    try:
        if nano_banana_3 and is_custom_size(params.image_size) and api_version != "v1":
            raise ValueError("自定义像素尺寸需要 Vertex AI，请检查 Vertex 项目和认证配置。")
        with upload_context as request_contents:
            if nano_banana_3 and api_version == "v1beta" and params.nano_banana_task in LOSSLESS_TASKS:
                record_sync_estimate(params, "Google", "standard")
                response = _gemini_generate_request(
                    lambda: generate_lossless_interaction(api_key, params, request_contents[-1]),
                )
            else:
                if nano_banana_3:
                    generate_config = build_nano_banana_config(params, request_contents[-1], api_version=api_version)
                else:
                    want_thinking = "thinking" in params.model_name.lower() or "3.1-pro" in params.model_name or "3-flash" in params.model_name
                    generate_config = build_generate_config(params, want_image=params.model_name in IMAGE_MODELS, want_thinking=want_thinking)
                    if params.model_name in IMAGE_MODELS:
                        output = ({'imageConfig': {'imageOutputOptions': {'mimeType': 'image/png'}}}
                                  if api_version == 'v1' else {'responseFormat': {'image': {'mimeType': 'IMAGE_PNG'}}})
                        generate_config.http_options = types.HttpOptions(
                            api_version=api_version, extra_body={'generationConfig': output},
                        )
                _debug_print_send(params, request_contents, generate_config, api_version)
                record_sync_estimate(params, "Google", "standard")
                content = request_contents if len(request_contents) > 1 else (request_contents[0] if request_contents else params.prompt)
                response = _gemini_generate_request(lambda: client.models.generate_content(
                    model=params.model_name, contents=content, config=generate_config,
                ))
    except (ValueError, GeminiTransportError):
        raise
    except Exception as exc:
        failure = _gemini_transport_error(exc)
        if failure:
            raise GeminiTransportError("准备 Gemini 请求时 TLS 连接失败。请检查网络、代理或证书后重试。") from None
        raise RuntimeError(f"Gemini request failed: {exc}") from exc
    finally:
        if isinstance(client, genai.Client):
            client.close()

    links = []
    if nano_banana_3:
        raw_response = getattr(response, "sdk_http_response", None)
        if raw_response is not None and isinstance(raw_response.body, (str, bytes)):
            payload = json.loads(raw_response.body)
            links = grounding_links(payload)
            response = types.GenerateContentResponse.model_validate(payload)
    if not (nano_banana_3 and api_version == 'v1beta' and params.nano_banana_task in LOSSLESS_TASKS):
        _debug_print_recv(response)
    text_chunks: list[str] = []
    generated_images: list[str] = []

    if not getattr(response, "candidates", None):
        feedback = getattr(response, "prompt_feedback", None)
        message = f"Model returned no candidates. Feedback: {feedback}"
        if nano_banana_3:
            raise RuntimeError(message)
        return message, []

    first_candidate = response.candidates[0]
    finish_reason = getattr(first_candidate, "finish_reason", "UNKNOWN")
    finish_reason = getattr(finish_reason, "value", finish_reason)

    candidate_content = getattr(first_candidate, "content", None)
    response_parts = getattr(candidate_content, "parts", None) or getattr(response, "parts", None) or []
    out_dir = Path("outputs")
    file_prefix = f"{params.model_name}_{uuid4().hex}"
    history_parts = []

    for index, part in enumerate(response_parts, start=1):
        if getattr(part, "thought", None):
            if response_content is not None and nano_banana_3 and getattr(part, "thought_signature", None):
                history_parts.append(part)
            continue
        inline_data = getattr(part, "inline_data", None)
        svg = (nano_banana_3 and getattr(inline_data, 'mime_type', None) == 'image/svg+xml'
               and detect_format(inline_data.data or b'') == 'UNKNOWN')
        if (
            response_content is not None and nano_banana_3
            and not (api_version == "v1beta" and params.nano_banana_task in LOSSLESS_TASKS)
            and isinstance(part, types.Part) and not svg
        ):
            history_parts.append(part)
        if getattr(part, "text", None):
            text_chunks.append(part.text)
        if svg and inline_data.data:
            out_dir.mkdir(exist_ok=True)
            out_path = out_dir / f"{file_prefix}_{index:02}.svg"
            out_path.write_bytes(inline_data.data)
            generated_images.append(str(out_path))
        elif inline_data and inline_data.data:
            api = api_version
            if nano_banana_3 and api_version == 'v1beta' and params.nano_banana_task in LOSSLESS_TASKS:
                api = 'v1beta/interactions'
            out_path = save_generated_image(
                inline_data.data, out_dir / f'{file_prefix}_{index:02}.png', params,
                api=api, response_mime=inline_data.mime_type,
                requested_mime='image/png' if params.model_name in IMAGE_MODELS else 'AUTO',
            )
            generated_images.append(str(out_path))

    final_text = "\n".join(chunk.strip() for chunk in text_chunks if chunk.strip())
    if nano_banana_3 and not generated_images:
        detail = final_text or f"Finish reason: {finish_reason}"
        raise RuntimeError(f"Gemini 未返回图像。{detail}")
    if not final_text and not generated_images:
        if "SAFETY" in str(finish_reason):
            return f"Content was blocked by safety policy. Finish reason: {finish_reason}", []
        if finish_reason != "STOP":
            return f"Generation stopped without content. Finish reason: {finish_reason}", []
        return "API returned STOP with empty content.", []
    if not final_text and generated_images:
        final_text = "Image generated."
    if links:
        final_text += "\n\n**搜索来源**\n" + "\n".join(f"- {link}" for link in links)
    if response_content is not None and history_parts:
        response_content.update(types.Content(role="model", parts=history_parts).model_dump(exclude_none=True))
    return final_text, generated_images
