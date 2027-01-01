from __future__ import annotations

import base64
import io
import math
import os
import re
import uuid
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from .config import OPENAI_IMAGE_MODELS
from .diagnostics import event, traced
from .params import GenerationParams, aspect_key, save_last_params
from .png_metadata import save_generated_image
from .costing import cost_from_usage, get_ledger, record_sync_estimate


OPENAI_API_URL = "https://api.openai.com/v1"
OPENAI_ASPECT_RATIOS = ("16:9", "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "21:9")


class OpenAIAmbiguousError(RuntimeError):
    """The create request may have reached OpenAI; never auto-retry it."""


class OpenAIConnectError(RuntimeError):
    """ConnectTimeout before an HTTP request was written; safe to retry."""


def validate_openai_mask(params: GenerationParams, user_images: list[str]) -> tuple[str | None, str | None]:
    """Bind an optional mask to one current (non-history) target reference."""
    extra = params.extra or {}
    mask_path = str(extra.get("openai_mask_path") or "").strip()
    if not mask_path:
        return None, None
    target = str(extra.get("openai_mask_target") or "").strip()
    current = [str(path) for path in user_images]
    if not target:
        raise ValueError("使用蒙版时必须明确选择本次新增的参考图作为作用对象")
    if target not in current:
        raise ValueError("蒙版作用对象必须是本次新增上传的参考图，不能是历史图片；请重新选择目标。")
    try:
        with Image.open(mask_path) as mask, Image.open(target) as target_image:
            if mask.size != target_image.size:
                raise ValueError(f"蒙版尺寸 {mask.width}×{mask.height} 必须与目标参考图尺寸 {target_image.width}×{target_image.height} 相同")
            alpha = mask.convert("RGBA").getchannel("A").getextrema()
            if alpha[0] >= 255:
                raise ValueError("蒙版 PNG 必须包含透明通道与透明区域")
    except OSError as exc:
        raise ValueError(f"无法读取蒙版或目标参考图：{exc}") from exc
    return mask_path, target


def openai_request_options(params: GenerationParams) -> dict[str, Any]:
    extra = params.extra or {}
    quality = str(extra.get("openai_quality") or "auto").lower()
    q_allowed = {"auto", "low", "medium", "high"}
    if any(tag in params.model_name for tag in ("2.5", "2.6")):
        q_allowed |= {"xhigh", "max"}
    if quality not in q_allowed:
        raise ValueError(f"{params.model_name} 不支持质量 {quality}；可用：{', '.join(sorted(q_allowed))}")
    fmt = str(extra.get("openai_format") or "png").lower()
    if fmt not in {"png", "jpeg", "webp"}:
        raise ValueError("GPT Image 输出格式只支持 png / jpeg / webp")
    background = str(extra.get("openai_background") or "auto").lower()
    if background not in {"auto", "transparent", "opaque"}:
        raise ValueError("GPT Image 背景只支持 auto / transparent / opaque")
    if background == "transparent" and fmt == "jpeg":
        raise ValueError("透明背景不能使用 JPEG，请选 PNG 或 WebP")
    raw_n = extra.get("openai_n")
    if raw_n is None or raw_n == "":
        n = 1
    elif isinstance(raw_n, bool):
        raise ValueError("openai_n 必须是 1–10 的整数")
    elif isinstance(raw_n, int):
        n = raw_n
    elif isinstance(raw_n, float):
        if not math.isfinite(raw_n) or not raw_n.is_integer():
            raise ValueError(f"openai_n={raw_n!r} 必须是 1–10 的整数，不能是小数")
        n = int(raw_n)
    elif isinstance(raw_n, str) and re.fullmatch(r"[+-]?\d+", raw_n.strip()):
        n = int(raw_n.strip())
    else:
        raise ValueError(f"openai_n={raw_n!r} 必须是 1–10 的整数")
    if not 1 <= n <= 10:
        raise ValueError(f"openai_n={n} 超出范围，必须是 1–10 的整数")
    options: dict[str, Any] = {"quality": quality, "n": n, "output_format": fmt, "background": background}
    raw_compression = extra.get("openai_compression")
    if fmt in {"jpeg", "webp"} and raw_compression not in (None, ""):
        if isinstance(raw_compression, bool):
            raise ValueError("openai_compression 必须是 0–100 的整数")
        elif isinstance(raw_compression, int):
            compression = raw_compression
        elif isinstance(raw_compression, float):
            if not math.isfinite(raw_compression) or not raw_compression.is_integer():
                raise ValueError(f"openai_compression={raw_compression!r} 必须是 0–100 的整数，不能是小数")
            compression = int(raw_compression)
        elif isinstance(raw_compression, str) and re.fullmatch(r"[+-]?\d+", raw_compression.strip()):
            compression = int(raw_compression.strip())
        else:
            raise ValueError(f"openai_compression={raw_compression!r} 必须是 0–100 的整数")
        if not 0 <= compression <= 100:
            raise ValueError(f"openai_compression={compression} 超出范围，必须是 0–100 的整数")
        options["output_compression"] = compression
    return options


def validate_openai_mode_options(params: GenerationParams, mode: str) -> None:
    """Reject settings that the selected transport cannot faithfully carry."""
    options = openai_request_options(params)  # validates shared quality/format/background values
    if mode == "standard":
        return
    extra = params.extra or {}
    label = "Background" if mode == "background" else "Batch"
    if options["output_format"] != "png":
        raise ValueError(f"GPT Image {label} 仅支持 PNG 输出；请切回即时，或改选 PNG。")
    if options["n"] != 1:
        raise ValueError(f"GPT Image {label} 每项固定 1 张，不能传 {options['n']} 张；不兼容设置不会被静默忽略。")
    if options["background"] != "auto":
        raise ValueError(f"GPT Image {label} 不传递背景选项（当前为 {options['background']}）；请切回即时或选 auto。")
    if extra.get("openai_compression") not in (None, ""):
        raise ValueError(f"GPT Image {label} 不支持自定义压缩率；请清空或切回即时。")
    if extra.get("openai_mask_path"):
        raise ValueError(f"GPT Image {label} 不支持蒙版；蒙版只在即时编辑（edits）中可用。")


def is_openai_image_model(model_name: str) -> bool:
    # Dated snapshots use the same API and capabilities as their model family.
    return any(model_name == name or model_name.startswith(name + "-") for name in OPENAI_IMAGE_MODELS)


def openai_image_size(aspect_ratio: str, image_size: str) -> str:
    """Map the existing K controls to OpenAI's edge, pixel and alignment limits."""
    if aspect_key(aspect_ratio) == 'auto':
        return 'auto'
    width_ratio, height_ratio = map(int, aspect_key(aspect_ratio).split(":"))
    if min(width_ratio, height_ratio) <= 0 or not 1 / 3 <= width_ratio / height_ratio <= 3:
        raise ValueError("GPT Image 的宽高比必须在 1:3 到 3:1 之间；请选择 16:9、1:1、2:3 等比例。")
    long_edge = {"1K": 1024, "2K": 2048, "4K": 3840}.get(image_size)
    if long_edge is None:
        raise ValueError("GPT Image 图片尺寸请选择 1K、2K 或 4K。")
    ratio = width_ratio / height_ratio
    if aspect_key(aspect_ratio) == "21:9":
        return {"1K": "1344x576", "2K": "2688x1152", "4K": "3808x1632"}[image_size]
    width = long_edge if ratio >= 1 else long_edge * ratio
    height = long_edge / ratio if ratio >= 1 else long_edge
    # A 4K square exceeds the pixel budget; narrow 1K images need more pixels.
    scale = min(1.0, math.sqrt(8_294_400 / (width * height)))
    scale = max(scale, math.sqrt(655_360 / (width * height)))
    width = max(16, int(width * scale) // 16 * 16)
    height = max(16, int(height * scale) // 16 * 16)
    # Rounding the short edge down can push a boundary ratio above 3:1.
    width = min(width, height * 3)
    height = min(height, width * 3)
    while width * height < 655_360:
        width += 16
        height += 16
    return f"{width}x{height}"


def _request_prompt(params: GenerationParams, history_messages: list[dict[str, Any]]) -> str:
    parts = []
    if params.system_instruction.strip():
        parts.append("Instructions:\n" + params.system_instruction.strip())
    for message in history_messages:
        if message.get("text"):
            role = "User" if message.get("role") == "user" else "Assistant"
            parts.append(f"{role}: {message['text']}")
    parts.append("Current request:\n" + (params.prompt.strip() or "Create an image using the supplied references."))
    prompt = "\n\n".join(parts)
    if len(prompt) > 32000:
        raise ValueError("GPT Image 请求文本超过 32000 字符，请缩短提示词或清空历史对话。")
    return prompt


def _reference_files(history_messages: list[dict[str, Any]], user_images: list[str]) -> list[str]:
    paths = []
    for message in history_messages:
        paths.extend(message.get("images", []) or [])
    paths.extend(user_images)
    paths = list(dict.fromkeys(str(path) for path in paths))
    if len(paths) > 16:
        raise ValueError("GPT Image 单次最多支持 16 张参考图（含历史对话图片），请减少图片或清空对话。")
    return paths


@traced('OpenAI')
def call_openai_images(
    api_key: str,
    params: GenerationParams,
    history_messages: list[dict[str, Any]],
    user_images: list[str],
    *,
    save_last: bool = True,
) -> tuple[str, list[str]]:
    key = (api_key or "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("请填写 OpenAI API Key，或设置 OPENAI_API_KEY 环境变量 / OPENAI_API_KEY.txt。")
    params = GenerationParams.from_dict(params.public_dict())
    size = openai_image_size(params.aspect_ratio, params.image_size)
    payload = {"model": params.model_name, "prompt": _request_prompt(params, history_messages),
               "size": size, **openai_request_options(params)}
    references = _reference_files(history_messages, user_images)
    mask_path, mask_target = validate_openai_mask(params, user_images)
    if mask_target:
        references = [mask_target] + [path for path in references if path != mask_target]
    # Converting references to PNG supports every image type accepted by the UI.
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
    kwargs: dict[str, Any] = {"data": payload, "files": files} if files else {"json": payload}
    # Must survive a failure, timeout or process exit during dispatch.  This is
    # before requests.post (and before any credentials reach the wire).
    if save_last:
        save_last_params(params)
    ledger_key = record_sync_estimate(params, "OpenAI", "standard")
    event('SEND', api=f'/v1/images/{endpoint}', config=payload, history_turns=len(history_messages),
          media_count=len(files), attachment_bytes=sum(len(part[1][1]) for part in files))
    try:
        response = requests.post(
            f"{OPENAI_API_URL}/images/{endpoint}",
            headers={"Authorization": f"Bearer {key}"},
            timeout=(15, 600),
            **kwargs,
        )
    except requests.exceptions.ConnectTimeout:
        raise OpenAIConnectError("OpenAI 连接建立超时（timed out before dispatch），请求尚未发出，可重试。") from None
    except requests.Timeout:
        raise OpenAIAmbiguousError("OpenAI 请求已发出后读取超时，结果未知、可能已计费；未自动重试。请先到控制台核对，确认未受理后才手动重发。") from None
    except requests.RequestException:
        raise OpenAIAmbiguousError("OpenAI 连接中断，结果未知、可能已计费；未自动重试。请先检查网络或控制台，确认未受理后才手动重发。") from None

    try:
        body = response.json()
    except ValueError:
        raise OpenAIAmbiguousError(f"OpenAI 响应中断，无法确认是否已计费（HTTP {response.status_code}）；未自动重试。请先到控制台核对，确认未受理后才手动重发。") from None
    finally:
        response.close()
    if not isinstance(body, dict):
        raise RuntimeError("OpenAI 返回了无效的图像响应。")
    event('RECV', status=response.status_code, usage=body.get('usage'), size=body.get('size'),
          quality=body.get('quality'), output_format=body.get('output_format'),
          image_count=len(body['data']) if isinstance(body.get('data'), list) else 0)
    if not response.ok or body.get("error"):
        error = body.get("error") or {}
        message = error.get("message", "请求失败") if isinstance(error, dict) else str(error)
        message = str(message).replace(key, "[REDACTED]")
        raise RuntimeError(f"OpenAI request failed (HTTP {response.status_code}): {message}")
    results = body.get("data")
    if not isinstance(results, list) or not results:
        raise RuntimeError("OpenAI 未返回图像，请检查提示词或模型访问权限。")
    usage_cost = cost_from_usage("OpenAI", params.model_name, "standard", body.get("usage"), image_count=len(results))
    if usage_cost is not None:
        get_ledger().settle(ledger_key, usage_cost[0], usage_cost[1])

    params.extra["openai_size"] = size
    generated_images = []
    for result in results:
        encoded = result.get("b64_json") if isinstance(result, dict) else None
        if not encoded:
            raise RuntimeError("OpenAI 图像响应缺少 b64_json 数据。")
        try:
            data = base64.b64decode(encoded, validate=True)
            fmt = result.get('output_format') or body.get('output_format')
            mime = result.get('mime_type') or (f'image/{fmt}' if fmt else None)
            out_path = save_generated_image(
                data, Path('outputs') / f'{params.model_name}_{uuid.uuid4().hex}.png', params,
                api=f'v1/images/{endpoint}', response_mime=mime,
            )
        except (Image.UnidentifiedImageError, ValueError, TypeError):
            raise RuntimeError("OpenAI 返回的图像数据无效。") from None
        generated_images.append(str(out_path))
    return f"Image generated. ({params.model_name}, {size})", generated_images
