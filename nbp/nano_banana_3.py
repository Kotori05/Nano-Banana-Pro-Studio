from __future__ import annotations

import io
import mimetypes
import os
import time
from base64 import b64decode, b64encode
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote, urlsplit

import requests
from google.genai import types
from PIL import Image, ImageOps

from .config import NANO_BANANA_3_ASPECT_AUTO
from .diagnostics import event
from .params import GenerationParams, aspect_key, is_custom_size


LOSSLESS_TASKS = frozenset({"LAYERS", "DENSE_SEGMENT", "DEPTH", "NORMALS"})

PROMPT_TASKS = {
    "LAYERS": "Separate the source image into 3 to 6 full-canvas PNG layers. Return the inpainted background first, then each foreground element on its own transparent layer, preserving position and scale.",
    "SEGMENT": "Isolate the requested objects from the source image as RGBA cutouts with transparent backgrounds.",
    "DENSE_SEGMENT": "Return a pixel-aligned RGB instance segmentation map. Assign a distinct solid color to each instance and solid black to the background. Preserve the source framing without gradients or outlines.",
    "DEPTH": (
        "Return a pixel-aligned monocular metric depth map with a smooth rainbow gradient: "
        "black at 0 m, dark red at 0.38 m, red at 0.80 m, orange at 1.28 m, yellow at 1.83 m, "
        "yellow-green at 2.47 m, green at 3.23 m, aquamarine at 4.14 m, cyan at 5.28 m, "
        "sky blue at 6.73 m, blue at 8.71 m, violet at 11.6 m, magenta at 16.5 m, "
        "pink at 27.4 m, pale pink at 50 m and white at infinity. Preserve the source framing."
    ),
    "NORMALS": (
        "Return a pixel-aligned camera-space surface normal map. For each unit normal (nx, ny, nz), "
        "use R=(1−nx)×127.5, G=(1+ny)×127.5, B=(1+nz)×127.5. Preserve the source framing."
    ),
}

_IMAGE_FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "HEIF": "image/heif", "HEIC": "image/heic"}
_VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4", ".mpeg": "video/mpeg", ".mpg": "video/mpeg", ".mov": "video/mov",
    ".avi": "video/avi", ".flv": "video/x-flv", ".webm": "video/webm", ".wmv": "video/wmv",
    ".3gp": "video/3gpp",
}


def google_api_key(explicit: str = "") -> str:
    return (explicit or "").strip() or next((
        key for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_API_KEY")
        if (key := os.environ.get(name, "").strip())
    ), "")


def background_limit(params: GenerationParams, paths: list[str]) -> str:
    """Only use Interactions when the adapter can encode the entire request."""
    if params.enable_search or params.nano_banana_search_images:
        return "NB3 Background 不支持网页搜索或图片搜索，请关闭搜索或切回自动模式。"
    if params.nano_banana_task != "GENERATE" and params.nano_banana_task not in PROMPT_TASKS:
        return f"NB3 Background 不支持 {params.nano_banana_task}，请切回自动模式。"
    if is_custom_size(params.image_size):
        return "NB3 Background 不支持自定义尺寸，请使用 Vertex AI 即时生成。"
    if any(Path(path).suffix.lower() in _VIDEO_MIME_TYPES for path in paths):
        return "NB3 Background 不支持视频，请切回自动模式。"
    return ""


def nano_banana_media_part(path: str, *, allow_video: bool = True) -> types.Part:
    source = Path(path)
    suffix = source.suffix.lower()
    mime_type = _VIDEO_MIME_TYPES.get(suffix)
    if mime_type:
        if not allow_video:
            raise ValueError(f"此 第三代图像模型 任务需要静态图片：{source.name}。")
        return types.Part.from_bytes(data=source.read_bytes(), mime_type=mime_type)
    # Pillow installations without HEIF capabilities can still send the source bytes.
    if suffix in {".heif", ".heic"}:
        mime_type = mimetypes.guess_type(path)[0] or f"image/{suffix[1:]}"
        return types.Part.from_bytes(data=source.read_bytes(), mime_type=mime_type)
    try:
        data = source.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            mime_type = _IMAGE_FORMATS.get(image.format)
            if mime_type is None:
                buffer = io.BytesIO()
                image.convert("RGBA").save(buffer, format="PNG")
                data, mime_type = buffer.getvalue(), "image/png"
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取 第三代图像模型 参考图：{source.name}。") from exc
    return types.Part.from_bytes(data=data, mime_type=mime_type)


def _normalize_masked_parts(media: list[types.Part], mask_path: str) -> None:
    try:
        with Image.open(io.BytesIO(media[0].inline_data.data)) as base, Image.open(mask_path) as mask:
            if mask.format != "PNG":
                raise ValueError("遮罩必须为无损 PNG。")
            oriented_base = ImageOps.exif_transpose(base)
            oriented_mask = ImageOps.exif_transpose(mask)
            if oriented_base.size != oriented_mask.size:
                raise ValueError("遮罩须为与底图像素尺寸相同的 PNG。")
            if oriented_mask.convert("L").getextrema()[1] <= 127:
                raise ValueError("遮罩必须包含至少一个亮度大于 127 的可编辑像素。")
            for index, (original, oriented) in enumerate(((base, oriented_base), (mask, oriented_mask))):
                if original.getexif().get(274, 1) != 1:
                    buffer = io.BytesIO()
                    oriented.save(buffer, format="PNG")
                    media[index] = types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png")
    except OSError as exc:
        raise ValueError("无法读取遮罩或底图的像素尺寸。") from exc


def _validate_upsample_sources(media: list[types.Part], paths: list[str], size: str) -> None:
    for part, path in zip(media, paths):
        try:
            with Image.open(io.BytesIO(part.inline_data.data)) as image:
                width, height = image.size
        except OSError:
            # The API can validate a supported HEIF or HEIC image without a local decoder.
            if part.inline_data.mime_type in {"image/heif", "image/heic"}:
                continue
            raise
        short, long = sorted((width, height))
        if short < 16 or long > 16384 or width * height > 8192**2 or long > short * 8:
            raise ValueError(f"超分辨率源图超出允许尺寸：{Path(path).name}（{width}×{height}）。")
        if size == "8K" and long < 4096 and ceil(width / 32) * ceil(height / 32) <= 2048:
            raise ValueError(f"8K 超分辨率需要至少 2K 级的源图，请先将 {Path(path).name} 放大到 2K。")


def nano_banana_current_content(params: GenerationParams, paths: list[str]) -> types.Content:
    task = params.nano_banana_task
    if len(paths) > 14:
        raise ValueError("第三代图像模型 单次最多可上传 14 张参考图。")
    if task == "MASK_EDIT" and len(paths) < 2:
        raise ValueError("遮罩编辑至少需要两张图，请先上传底图，再上传黑白遮罩 PNG。")
    if task == "UPSCALE" and (not paths or params.image_size == "1K"):
        raise ValueError("超分辨率需要上传图片，输出尺寸请选择 2K、4K 或 8K。")
    if task in PROMPT_TASKS and len(paths) not in ({1, 2} if task == "SEGMENT" else {1}):
        raise ValueError("请上传一张源图。对象分割还可追加一张带标注的参考图。")
    media = [nano_banana_media_part(path, allow_video=task == "GENERATE") for path in paths]
    if task == "MASK_EDIT":
        _normalize_masked_parts(media, paths[1])
    if task == "UPSCALE":
        _validate_upsample_sources(media, paths, params.image_size)
        return types.Content(role="user", parts=media)

    prompts = [params.system_instruction.strip(), PROMPT_TASKS.get(task, ""), params.prompt.strip()]
    parts = [types.Part.from_text(text=text) for text in prompts if text]
    if not parts and not media:
        raise ValueError("请输入 第三代图像模型 提示词或上传参考图。")
    return types.Content(role="user", parts=parts + media)


@contextmanager
def developer_files(client: Any, contents: list[types.Content]) -> Iterator[list[types.Content]]:
    # The Developer generateContent guide uses 20 MB as the inline request limit.
    # Leave room for JSON overhead and keep signed assistant parts byte-for-byte.
    sizing = [
        (4 * ceil(len(part.inline_data.data) / 3), turn, index)
        for turn, content in enumerate(contents)
        for index, part in enumerate(content.parts or [])
        if part.inline_data and part.inline_data.data
    ]
    limit = 19_000_000
    total = sum(length for length, _, _ in sizing)
    if total <= limit:
        yield contents
        return

    contents = [content.model_copy(update={"parts": list(content.parts or [])}) for content in contents]
    uploaded_names = []
    try:
        for length, turn, index in sorted(sizing, reverse=True):
            if total <= limit:
                break
            content = contents[turn]
            if content.role != "user":
                continue
            part = content.parts[index]
            blob = part.inline_data
            uploaded = client.files.upload(file=io.BytesIO(blob.data), config={"mime_type": blob.mime_type})
            if uploaded.name:
                uploaded_names.append(uploaded.name)
            deadline = time.monotonic() + 180
            while getattr(uploaded.state, "value", uploaded.state) == "PROCESSING":
                if not uploaded.name or time.monotonic() >= deadline:
                    raise RuntimeError("Gemini Files API 处理媒体超时。")
                time.sleep(2)
                uploaded = client.files.get(name=uploaded.name)
            if getattr(uploaded.state, "value", uploaded.state) == "FAILED" or not uploaded.uri:
                raise RuntimeError("Gemini Files API 未能处理上传的媒体。")
            content.parts[index] = part.model_copy(update={
                "inline_data": None,
                "file_data": types.FileData(file_uri=uploaded.uri, mime_type=blob.mime_type),
            })
            total -= length
        yield contents
    finally:
        for name in uploaded_names:
            try:
                client.files.delete(name=name)
            except Exception as exc:
                print(f"[WARN] Gemini Files API cleanup failed ({type(exc).__name__}).")


def _mask_wire_contents(content: types.Content) -> list[dict[str, Any]]:
    parts = []
    image_index = 0
    for part in content.parts or []:
        if part.inline_data or part.file_data:
            if part.inline_data:
                blob = part.inline_data
                serialized = {"inlineData": {"mimeType": blob.mime_type, "data": b64encode(blob.data).decode("ascii")}}
            else:
                file = part.file_data
                serialized = {"fileData": {"mimeType": file.mime_type, "fileUri": file.file_uri}}
            if image_index < 2:
                serialized["imageMetadata"] = {"referenceType": ("BASE_IMAGE", "MASK")[image_index]}
            image_index += 1
        else:
            serialized = {"text": part.text}
        parts.append(serialized)
    return [{"role": "user", "parts": parts}]


def build_interaction_body(params: GenerationParams, content: types.Content, *, background: bool = False) -> dict[str, Any]:
    if background and (reason := background_limit(params, [])):
        raise ValueError(reason)
    inputs = []
    for part in content.parts or []:
        media = part.inline_data or part.file_data
        if media and not (media.mime_type or "").startswith("image/"):
            raise ValueError("Interactions 仅支持静态图片附件，请使用即时生成。")
        if part.text:
            inputs.append({"type": "text", "text": part.text})
        elif part.inline_data:
            blob = part.inline_data
            inputs.append({"type": "image", "mime_type": blob.mime_type, "data": b64encode(blob.data).decode("ascii")})
        elif part.file_data:
            file = part.file_data
            inputs.append({"type": "image", "mime_type": file.mime_type, "uri": file.file_uri})
    output_format = {"type": "image", "mime_type": "image/png", "image_size": params.image_size,
                     "background": params.nano_banana_background.lower()}
    if params.aspect_ratio != NANO_BANANA_3_ASPECT_AUTO:
        output_format["aspect_ratio"] = aspect_key(params.aspect_ratio)
    body = {
        "model": params.model_name,
        "input": inputs,
        "store": bool(background),
        "response_modalities": ["text", "image"],
        "response_format": output_format,
        "generation_config": {"thinking_level": params.nano_banana_thinking.lower()},
    }
    if background:
        # Interactions background requires stateful storage for polling. It is
        # deliberately not silently downgraded when unavailable.
        body.update({"background": True})
        body.pop("stream", None)
    return body


def generate_lossless_interaction(api_key: str, params: GenerationParams, content: types.Content) -> types.GenerateContentResponse:
    # Developer generateContent may return JPEG for opaque outputs. Interactions
    # can request native PNG for layer backgrounds and pixel-aligned RGB maps.
    body = build_interaction_body(params, content)
    output_format = body["response_format"]
    headers = {"x-goog-api-key": api_key, "Api-Revision": "2026-05-20"}
    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    event('SEND', api='interactions', version='v1beta', revision=headers['Api-Revision'],
          task=params.nano_banana_task, config=body['generation_config'], response_format=output_format,
          text=[item['text'] for item in body['input'] if item['type'] == 'text'],
          media_count=sum(item['type'] == 'image' for item in body['input']),
          inline_bytes=sum(len(p.inline_data.data) for p in content.parts if p.inline_data))
    with requests.post(url, headers=headers, json=body, timeout=(15, 600)) as response:
        payload = response.json()
        event('RECV', status=response.status_code, response_id=payload.get('id'),
              state=payload.get('status'), usage=payload.get('usage'),
              reported_mime_types=[item.get('mime_type') for step in payload.get('steps') or []
                                   if step.get('type') == 'model_output'
                                   for item in step.get('content') or [] if item.get('type') == 'image'])
        if not response.ok or payload.get("error"):
            error = payload.get("error") or {}
            detail = str(error.get("message") if isinstance(error, dict) else error or response.reason)
            if api_key:
                detail = detail.replace(api_key, "[REDACTED]")
            raise RuntimeError(f"Interactions API HTTP {response.status_code}: {detail}")

    return interaction_payload_to_response(body, api_key, payload, 200)


def interaction_payload_to_response(
    body: dict[str, Any], api_key: str, payload: dict[str, Any], status_code: int = 200,
) -> types.GenerateContentResponse:
    inputs = body["input"]
    output_format = body["response_format"]
    if status_code >= 400 or payload.get("error"):
        error = payload.get("error") or {}
        detail = str(error.get("message") if isinstance(error, dict) else error or "request failed")
        if api_key:
            detail = detail.replace(api_key, "[REDACTED]")
        raise RuntimeError(f"Interactions API HTTP {status_code}: {detail}")
    parts = []
    for step in payload.get("steps") or []:
        if step.get("type") != "model_output":
            continue
        for item in step.get("content") or []:
            if item.get("type") == "text" and item.get("text"):
                parts.append(types.Part.from_text(text=item["text"]))
            elif item.get("type") == "image" and item.get("data"):
                # Preserve what the provider actually reported. Missing MIME is
                # distinct from a confirmed PNG, even if we requested PNG.
                blob = types.Blob(data=b64decode(item["data"]), mime_type=item.get("mime_type"))
                parts.append(types.Part(inline_data=blob))
    candidate = types.Candidate(content=types.Content(role="model", parts=parts), finish_reason="STOP")
    return types.GenerateContentResponse(candidates=[candidate])


def grounding_links(payload: dict[str, Any]) -> list[str]:
    candidates = payload.get("candidates") or []
    if not candidates:
        return []
    metadata = candidates[0].get("groundingMetadata") or {}
    links = {}
    for chunk in metadata.get("groundingChunks") or []:
        source = chunk.get("image") or chunk.get("web") or {}
        uri = source.get("sourceUri") or source.get("uri")
        if not isinstance(uri, str):
            continue
        try:
            parsed = urlsplit(uri)
        except ValueError:
            continue
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            continue
        title = str(source.get("title") or source.get("domain") or parsed.netloc)
        for char in "\\[]`*_<>":
            title = title.replace(char, " " if char == "\\" else "\\" + char)
        safe_uri = quote(uri, safe=":/?#[]@!$&'()*+,;=%-._~")
        links.setdefault(uri, f"[{title.strip()}](<{safe_uri}>)")
    return list(links.values())


def build_nano_banana_config(
    params: GenerationParams, current: types.Content | None = None, *, api_version: str | None = None,
) -> types.GenerateContentConfig:
    task = params.nano_banana_task
    custom_size = "x" in params.image_size
    if custom_size and api_version == "v1beta":
        raise ValueError("自定义像素尺寸需要 Vertex AI。使用 Gemini API Key 时请选择 1K、2K、4K 或 8K。")
    image_config: dict[str, Any] = {}
    if task != "MASK_EDIT":
        image_config["imageSize"] = params.image_size
    if not custom_size and task not in {"UPSCALE", "MASK_EDIT"} and params.aspect_ratio != NANO_BANANA_3_ASPECT_AUTO:
        image_config["aspectRatio"] = aspect_key(params.aspect_ratio)
    if task != "UPSCALE":
        image_config["background"] = params.nano_banana_background
    if task in {"UPSCALE", "SVG_LAYERING"}:
        image_config["task"] = task
    # google-genai 1.53 drops newer ImageConfig and Part fields from typed requests.
    # HttpOptions serializes this fragment directly using the public REST field names.
    extra_body: dict[str, Any] = {"generationConfig": {"imageConfig": image_config}}
    # Vertex and the Developer API use different wire fields. Keep sizing and
    # task settings in imageConfig: responseFormat.image lacks an 8K size enum.
    # For SVG_LAYERING this configures the raster preview, retaining the SVG task.
    if api_version == "v1":
        image_config["imageOutputOptions"] = {"mimeType": "image/png"}
    else:
        extra_body["generationConfig"]["responseFormat"] = {"image": {"mimeType": "IMAGE_PNG"}}
    if task != "UPSCALE":
        extra_body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": params.nano_banana_thinking}
    if task == "GENERATE" and (params.enable_search or params.nano_banana_search_images):
        search_types = {}
        if params.enable_search:
            search_types["webSearch"] = {}
        if params.nano_banana_search_images:
            search_types["imageSearch"] = {}
        extra_body["tools"] = [{"googleSearch": {"searchTypes": search_types}}]
    if task == "MASK_EDIT" and current is not None:
        extra_body["contents"] = _mask_wire_contents(current)
    return types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        should_return_http_response=task == "GENERATE" and bool(extra_body.get("tools")),
        http_options=types.HttpOptions(api_version=api_version, timeout=600_000, extra_body=extra_body),
    )
