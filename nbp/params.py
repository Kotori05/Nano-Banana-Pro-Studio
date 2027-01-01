from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from .config import (
    ASPECT_RATIO_OPTIONS, DEFAULT_MODEL_OPTIONS, IMAGE_SIZE_OPTIONS, LAST_PARAMS_PATH,
    LEGACY_ASPECT_LABELS, GEMINI_IMAGE_MODELS,
    NANO_BANANA_2_LITE_MODEL, NANO_BANANA_3_ASPECT_AUTO, NANO_BANANA_3_BACKGROUNDS,
    NANO_BANANA_3_IMAGE_SIZES, NANO_BANANA_3_MODEL, NANO_BANANA_3_TASKS,
    NANO_BANANA_3_THINKING_LEVELS, OPENAI_IMAGE_MODELS,
)


APP_JSON_PREFIX = "NanoBananaParams:"
OPENAI_ALLOWED_ASPECTS = {"16:9", "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "21:9"}


def is_custom_size(image_size: str | None) -> bool:
    return bool(re.fullmatch(r"\s*\d+\s*[xX×]\s*\d+\s*", image_size or ""))


def parse_explicit_bool(raw: Any, field: str = "boolean", *, default: bool = False) -> bool:
    """Parse booleans and compatible string/int flags strictly; reject unknown values."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text == "":
            return default
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"参数 {field} 无效：{raw!r}（仅支持 true/false/1/0）")


@dataclass
class GenerationParams:
    prompt: str = ""
    model_name: str = NANO_BANANA_3_MODEL
    aspect_ratio: str = ASPECT_RATIO_OPTIONS[0]
    image_size: str = "8K"
    temperature: float = 0.9
    top_p: float = 0.95
    top_k: int = 40
    max_output_tokens: int = 8192
    system_instruction: str = ""
    enable_search: bool = False
    save_png_parameters: bool = True
    extra: dict[str, Any] = field(default_factory=dict)
    nano_banana_task: str = "GENERATE"
    nano_banana_background: str = "AUTO"
    nano_banana_thinking: str = "MINIMAL"
    nano_banana_search_images: bool = False

    def public_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.model_name != NANO_BANANA_3_MODEL:
            data = {key: value for key, value in data.items() if not key.startswith("nano_banana_")}
        data["extra"] = dict(self.extra or {})
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "GenerationParams":
        data = dict(data or {})
        extra = data.pop("extra", {}) or {}
        allowed = cls.__dataclass_fields__.keys()
        clean = {k: v for k, v in data.items() if k in allowed}
        params = cls(**clean)
        params.extra = extra if isinstance(extra, dict) else {}
        params.normalize()
        return params

    def normalize(self) -> "GenerationParams":
        self.model_name = self.model_name or DEFAULT_MODEL_OPTIONS[3]
        if self.model_name == NANO_BANANA_3_MODEL:
            self._normalize_nano_banana_3()
        else:
            if str(self.aspect_ratio).strip().lower() in ('auto', '自动', NANO_BANANA_3_ASPECT_AUTO):
                self.aspect_ratio = parse_explicit_aspect_ratio('auto', self.model_name)
            else:
                self.aspect_ratio = normalize_aspect_ratio(self.aspect_ratio)
            size_upper = str(self.image_size or "").strip().upper()
            if size_upper in IMAGE_SIZE_OPTIONS:
                self.image_size = size_upper
            if self.image_size not in IMAGE_SIZE_OPTIONS:
                self.image_size = IMAGE_SIZE_OPTIONS[0]
        self.temperature = float(self.temperature)
        self.top_p = float(self.top_p)
        self.top_k = int(self.top_k)
        self.max_output_tokens = int(self.max_output_tokens)
        self.enable_search = parse_explicit_bool(self.enable_search, "enable_search", default=False)
        self.save_png_parameters = parse_explicit_bool(self.save_png_parameters, "save_png_parameters", default=True)
        if self.model_name in OPENAI_IMAGE_MODELS or self.model_name.startswith("gpt-image-"):
            self.enable_search = False
        if self.model_name != NANO_BANANA_3_MODEL:
            self.nano_banana_search_images = False
        if self.model_name == 'gemini-2.5-flash-image':
            self.image_size = '1K'
        if self.model_name == NANO_BANANA_2_LITE_MODEL:
            self.image_size = "1K"
            self.enable_search = False
            self.max_output_tokens = min(self.max_output_tokens, 4096)
        return self

    def _normalize_nano_banana_3(self) -> None:
        for field_name, choices in (
            ("nano_banana_task", NANO_BANANA_3_TASKS),
            ("nano_banana_background", NANO_BANANA_3_BACKGROUNDS),
            ("nano_banana_thinking", NANO_BANANA_3_THINKING_LEVELS),
        ):
            value = str(getattr(self, field_name) or "").strip().upper()
            if value not in choices:
                raise ValueError(f"Nano Banana 3 {field_name} 可选值：{', '.join(choices)}。")
            setattr(self, field_name, value)
        self.nano_banana_search_images = parse_explicit_bool(
            self.nano_banana_search_images, "nano_banana_search_images", default=False
        )
        aspect = str(self.aspect_ratio or "").strip()
        if aspect.lower() in {"", "auto", NANO_BANANA_3_ASPECT_AUTO}:
            self.aspect_ratio = NANO_BANANA_3_ASPECT_AUTO
        else:
            aspect_options = {option.split()[0]: option for option in ASPECT_RATIO_OPTIONS}
            selected = aspect_options.get(aspect_key(aspect)) if re.match(r"^\d+\s*:\s*\d+", aspect) else None
            if selected is None:
                raise ValueError(f"第三代图像模型不支持宽高比 {aspect}。")
            self.aspect_ratio = selected
        size = str(self.image_size or "1K").strip().upper()
        custom = re.fullmatch(r"([1-9][0-9]{0,4})\s*[X×]\s*([1-9][0-9]{0,4})", size)
        if custom and self.nano_banana_task == "GENERATE":
            width, height = map(int, custom.groups())
            if not 512**2 <= width * height <= 2048**2 or max(width, height) > 8 * min(width, height):
                raise ValueError("Vertex 自定义尺寸的像素面积需在 512×512 至 2048×2048 之间，宽高比需在 1:8 至 8:1 之间。")
            self.image_size = f"{width}x{height}"
        elif size in NANO_BANANA_3_IMAGE_SIZES:
            self.image_size = size
        else:
            raise ValueError(f"请选择 {', '.join(NANO_BANANA_3_IMAGE_SIZES)}，或在 Vertex 生成任务中输入 WIDTHxHEIGHT。")
        if self.nano_banana_task == "SVG_LAYERING" and self.image_size not in {"1K", "2K"}:
            self.image_size = "2K"
        if self.nano_banana_task == "LAYERS":
            self.nano_banana_background = "AUTO"
        elif self.nano_banana_task == "SEGMENT":
            self.nano_banana_background = "TRANSPARENT"
        elif self.nano_banana_task in {"DENSE_SEGMENT", "DEPTH", "NORMALS"}:
            self.nano_banana_background = "OPAQUE"


def aspect_key(value: str | None) -> str:
    if str(value).strip().lower() in ('auto', '自动', NANO_BANANA_3_ASPECT_AUTO):
        return 'auto'
    if not value:
        return "1:1"
    match = re.search(r"\d+\s*:\s*\d+", str(value))
    return match.group(0).replace(" ", "") if match else "1:1"


def allowed_sizes_for_model(model_name: str, nano_banana_task: str = "GENERATE") -> list[str]:
    """Single source of truth for valid image_size choices across UI, API and queue."""
    if model_name == NANO_BANANA_3_MODEL:
        task = str(nano_banana_task or "GENERATE").strip().upper()
        if task == "UPSCALE":
            return [size for size in NANO_BANANA_3_IMAGE_SIZES if size != "1K"]
        if task == "SVG_LAYERING":
            return [size for size in NANO_BANANA_3_IMAGE_SIZES if size in {"1K", "2K"}]
        return list(NANO_BANANA_3_IMAGE_SIZES)
    if model_name in (NANO_BANANA_2_LITE_MODEL, 'gemini-2.5-flash-image'):
        return ["1K"]
    return ["1K", "2K", "4K"]


def parse_explicit_image_size(raw_size: Any, model_name: str, nano_banana_task: str = "GENERATE") -> str:
    """Strictly parse and normalize an explicit image_size without silently falling back."""
    text = str(raw_size if raw_size is not None else "").strip()
    is_nb3 = model_name == NANO_BANANA_3_MODEL
    task = str(nano_banana_task or "GENERATE").strip().upper()
    allowed = allowed_sizes_for_model(model_name, task)
    upper = text.upper()
    if upper in allowed:
        return upper
    if is_nb3 and task == "GENERATE":
        custom = re.fullmatch(r"([1-9][0-9]{0,4})\s*[xX×]\s*([1-9][0-9]{0,4})", text)
        if custom:
            width, height = map(int, custom.groups())
            if not 512**2 <= width * height <= 2048**2 or max(width, height) > 8 * min(width, height):
                raise ValueError("参数 image_size 无效：Vertex 自定义尺寸像素面积需在 512×512 至 2048×2048 之间，宽高比需在 1:8 至 8:1 之间。")
            return f"{width}x{height}"
    scope = f"{model_name} ({task})" if is_nb3 else model_name
    raise ValueError(f"image_size={raw_size!r} 不适用于 {scope}（允许：{', '.join(allowed)}）")


def parse_explicit_aspect_ratio(raw_aspect: Any, model_name: str) -> str:
    """Strictly parse and normalize an explicit aspect_ratio without silent fallback."""
    text = str(raw_aspect if raw_aspect is not None else "").strip()
    if not text:
        raise ValueError("参数 aspect_ratio 不能为空")
    is_nb3 = model_name == NANO_BANANA_3_MODEL
    is_openai = model_name in OPENAI_IMAGE_MODELS or model_name.startswith("gpt-image-")
    if text == NANO_BANANA_3_ASPECT_AUTO or text.lower() == "auto" or text == "自动":
        if is_openai:
            return 'auto'
        if model_name not in GEMINI_IMAGE_MODELS:
            raise ValueError('自动比例仅适用于图像生成模型。')
        return NANO_BANANA_3_ASPECT_AUTO
    if text in LEGACY_ASPECT_LABELS:
        text = text.split()[0]
    option_by_key = {option.split()[0]: option for option in ASPECT_RATIO_OPTIONS}
    if text in ASPECT_RATIO_OPTIONS:
        key = text.split()[0]
        if is_openai and key not in OPENAI_ALLOWED_ASPECTS:
            raise ValueError(f"参数 aspect_ratio 无效：{raw_aspect!r} 不适用于 {model_name}")
        return text
    match = re.fullmatch(r"(\d+)\s*:\s*(\d+)", text)
    if match:
        key = f"{int(match.group(1))}:{int(match.group(2))}"
        canonical = option_by_key.get(key)
        if canonical is None:
            raise ValueError(f"参数 aspect_ratio 无效：{raw_aspect!r} 不在支持的宽高比列表中")
        if is_openai and key not in OPENAI_ALLOWED_ASPECTS:
            raise ValueError(f"参数 aspect_ratio 无效：{raw_aspect!r} 不适用于 {model_name}")
        return canonical
    raise ValueError(f"参数 aspect_ratio 无效：{raw_aspect!r} 格式无效；请使用标准比例（如 16:9）或界面选项")


def normalize_aspect_ratio(value: str | None) -> str:
    key = aspect_key(value)
    for option in ASPECT_RATIO_OPTIONS:
        if option.startswith(key):
            return option
    return value or ASPECT_RATIO_OPTIONS[0]


def ui_aspect_to_vertex(value: str | None) -> str | None:
    key = aspect_key(value)
    return None if key == 'auto' else key


def params_to_webui_text(params: GenerationParams) -> str:
    params = GenerationParams.from_dict(params.public_dict())
    lines = [params.prompt.strip()]
    if params.system_instruction.strip():
        lines.append(f"System instruction: {params.system_instruction.strip()}")
    app_json = json.dumps(params.public_dict(), ensure_ascii=False, separators=(",", ":"))
    lines.append(
        "Model: {model}, Size: {size}, Aspect ratio: {aspect}, Temperature: {temp}, "
        "Top P: {top_p}, Top K: {top_k}, Max output tokens: {tokens}, Search: {search}".format(
            model=params.model_name,
            size=params.image_size,
            aspect=aspect_key(params.aspect_ratio),
            temp=params.temperature,
            top_p=params.top_p,
            top_k=params.top_k,
            tokens=params.max_output_tokens,
            search=params.enable_search,
        )
    )
    lines.append(f"{APP_JSON_PREFIX} {app_json}")
    return "\n".join(lines)


def parse_webui_text(text: str | None) -> GenerationParams:
    if not text:
        raise ValueError("PNG does not contain a parameters text block.")
    for line in text.splitlines():
        if line.startswith(APP_JSON_PREFIX):
            raw = line[len(APP_JSON_PREFIX):].strip()
            return GenerationParams.from_dict(json.loads(raw))

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    prompt_lines: list[str] = []
    param_line = ""
    system_instruction = ""
    for line in lines:
        if line.startswith("System instruction:"):
            system_instruction = line.split(":", 1)[1].strip()
            continue
        if "Model:" in line and ("Temperature:" in line or "Aspect ratio:" in line):
            param_line = line
            continue
        prompt_lines.append(line)

    data: dict[str, Any] = {"prompt": "\n".join(prompt_lines), "system_instruction": system_instruction}
    if param_line:
        mapping = {
            "Model": "model_name",
            "Size": "image_size",
            "Aspect ratio": "aspect_ratio",
            "Temperature": "temperature",
            "Top P": "top_p",
            "Top K": "top_k",
            "Max output tokens": "max_output_tokens",
            "Search": "enable_search",
        }
        for part in param_line.split(","):
            if ":" not in part:
                continue
            label, value = [x.strip() for x in part.split(":", 1)]
            key = mapping.get(label)
            if not key:
                continue
            if key in {"temperature", "top_p"}:
                data[key] = float(value)
            elif key in {"top_k", "max_output_tokens"}:
                data[key] = int(float(value))
            elif key == "enable_search":
                data[key] = value.lower() in {"true", "1", "yes", "on"}
            else:
                data[key] = value
    return GenerationParams.from_dict(data)


_LAST_PARAMS_TLS = threading.local()


@contextmanager
def suppress_last_params() -> Iterator[None]:
    """Temporarily skip save_last_params() on the current thread (used per-item in normal queue)."""
    depth = int(getattr(_LAST_PARAMS_TLS, "suppress_depth", 0) or 0)
    _LAST_PARAMS_TLS.suppress_depth = depth + 1
    try:
        yield
    finally:
        _LAST_PARAMS_TLS.suppress_depth = max(0, depth)


def save_last_params(params: GenerationParams) -> None:
    """Persist dispatch inputs before any network write, without credentials."""
    if int(getattr(_LAST_PARAMS_TLS, "suppress_depth", 0) or 0) > 0:
        return
    data = params.public_dict()
    extra = dict(data.get("extra") or {})
    for key in ("openai_mask_path", "openai_mask_target", "user_image_fingerprints"):
        extra.pop(key, None)
    data["extra"] = extra
    data["saved_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    data["saving_phase"] = "dispatching"
    text = json.dumps(data, ensure_ascii=False, indent=2)
    LAST_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=LAST_PARAMS_PATH.name + ".", suffix=".part",
                                dir=str(LAST_PARAMS_PATH.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, LAST_PARAMS_PATH)
    except BaseException:
        try:
            os.unlink(name)
        except OSError:
            pass
        raise


def load_last_params() -> GenerationParams:
    if not LAST_PARAMS_PATH.exists():
        raise FileNotFoundError("还没有保存过上次生成参数。")
    return GenerationParams.from_dict(json.loads(LAST_PARAMS_PATH.read_text(encoding="utf-8")))


def format_params_preview(params: GenerationParams, raw_text: str | None = None) -> str:
    lines = [
        f"Prompt: {params.prompt}",
        f"Model: {params.model_name}",
        f"Aspect ratio: {params.aspect_ratio}",
        f"Image size: {params.image_size}",
        f"Temperature: {params.temperature}",
        f"Top P: {params.top_p}",
        f"Top K: {params.top_k}",
        f"Max output tokens: {params.max_output_tokens}",
        f"Search: {params.enable_search}",
    ]
    if params.model_name == NANO_BANANA_3_MODEL:
        lines.extend((
            f"Task: {params.nano_banana_task}",
            f"Background: {params.nano_banana_background}",
            f"Thinking level: {params.nano_banana_thinking}",
            f"Google image search: {params.nano_banana_search_images}",
        ))
    if params.system_instruction:
        lines.append(f"System instruction: {params.system_instruction}")
    if raw_text:
        lines.append("\n--- Raw PNG parameters ---\n" + raw_text)
    return "\n".join(lines)
