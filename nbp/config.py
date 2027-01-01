from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any


CONFIG_PATH = Path("config.json")
LAST_PARAMS_PATH = Path("last_params.json")

OPENAI_IMAGE_MODELS = [
    "gpt-image-2",
    "gpt-image-2.5-flare",
    "gpt-image-2.5-sunburst",
    "gpt-image-2.6-flare",
    "gpt-image-2.6-sunburst",
]

NANO_BANANA_2_LITE_MODEL = "gemini-3.1-flash-lite-image"
NANO_BANANA_3_MODEL = "gemini-nano-banana-3"
NANO_BANANA_3_ASPECT_AUTO = "自动（根据参考图）"
NANO_BANANA_3_IMAGE_SIZES = ["1K", "2K", "4K", "8K"]
NANO_BANANA_3_TASKS = (
    "GENERATE", "MASK_EDIT", "UPSCALE", "SVG_LAYERING", "LAYERS", "SEGMENT",
    "DENSE_SEGMENT", "DEPTH", "NORMALS",
)
NANO_BANANA_3_BACKGROUNDS = ("AUTO", "TRANSPARENT", "OPAQUE")
NANO_BANANA_3_THINKING_LEVELS = ("MINIMAL", "MEDIUM", "HIGH")

# Keep the UI and request routing on the same image model catalogue.
GEMINI_IMAGE_MODELS = [
    "gemini-3-pro-image-preview",
    "gemini-3.1-flash-image-preview",
    "gemini-nano-banana-2.1",
    "gemini-2.5-flash-image",
    "gemini-3.1-flash-image",
    NANO_BANANA_2_LITE_MODEL,
    "gemini-3-pro-image",
    NANO_BANANA_3_MODEL,
]

MODEL_LABELS = {
    NANO_BANANA_3_MODEL: "Nano Banana 3 · gemini-nano-banana-3",
    "gemini-nano-banana-2.1": "Nano Banana 2.1 · gemini-nano-banana-2.1",
    "gemini-3.1-flash-image": "Nano Banana 2 · gemini-3.1-flash-image",
    "gemini-3.1-flash-image-preview": "Nano Banana 2（预览版）· gemini-3.1-flash-image-preview",
    NANO_BANANA_2_LITE_MODEL: "Nano Banana 2 Lite · gemini-3.1-flash-lite-image",
    "gemini-3-pro-image": "Nano Banana Pro · gemini-3-pro-image",
}

DEFAULT_MODEL_OPTIONS = [
    "gemini-2.5-flash",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    *GEMINI_IMAGE_MODELS,
    *OPENAI_IMAGE_MODELS,
]

MODEL_CHOICES = [(MODEL_LABELS.get(model, model), model) for model in DEFAULT_MODEL_OPTIONS]

LEGACY_ASPECT_LABELS = [
    "16:9 横版风景 5504x3072",
    "1:1 正方形 4096x4096",
    "2:3 竖版照片 3392x5056",
    "3:2 横版照片 5056x3392",
    "3:4 竖版海报 3584x4800",
    "4:3 传统横版 4800x3584",
    "4:5 竖版构图 3712x4608",
    "5:4 经典横版 4608x3712",
    "9:16 竖屏人像 3072x5504",
    "21:9 超宽银幕 6336x2688",
    "1:4 竖向长图 2048x8192",
    "4:1 横向长图 8192x2048",
    "1:8 超长竖图 1536x12288",
    "8:1 超宽横图 12288x1536",
]

# Persist stable ratios and descriptions only. Pixels depend on the model and tier.
ASPECT_RATIO_OPTIONS = [label.rsplit(' ', 1)[0] for label in LEGACY_ASPECT_LABELS]
IMAGE_SIZE_OPTIONS = ["4K", "2K", "1K"]

DEFAULT_ADVANCED_CONFIG: dict[str, Any] = {
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 8192,
    "system_instruction": "",
}


def find_free_port(start: int = 7860, end: int = 7880, host: str = "127.0.0.1") -> int:
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free port found in range {start}-{end}")


def load_google_api_key_from_file() -> None:
    vertex_json_path = Path("GOOGLE_CLOUD_API_KEY.json")
    if vertex_json_path.exists() and vertex_json_path.is_file():
        try:
            data = json.loads(vertex_json_path.read_text(encoding="utf-8"))
            project_id = data.get("project_id")
            if project_id:
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(vertex_json_path.resolve())
                os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
                print(f"[INFO] Loaded Vertex credentials: {vertex_json_path.name} ({project_id})")
            else:
                print(f"[WARN] {vertex_json_path} has no project_id; Vertex credentials skipped.")
        except Exception as exc:
            print(f"[ERROR] Failed to read Vertex credentials: {exc}")

    api_key_txt_path = Path("GOOGLE_CLOUD_API_KEY.txt")
    if api_key_txt_path.exists() and api_key_txt_path.is_file():
        try:
            key = api_key_txt_path.read_text(encoding="utf-8").strip()
            if key:
                os.environ["GOOGLE_CLOUD_API_KEY"] = key
                print(f"[INFO] Loaded API key from {api_key_txt_path.name}")
        except Exception as exc:
            print(f"[ERROR] Failed to read API key: {exc}")


def load_openai_api_key_from_file() -> None:
    """Allow local credentials without including them in generation parameters."""
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return
    key_path = Path("OPENAI_API_KEY.txt")
    if key_path.is_file():
        try:
            key = key_path.read_text(encoding="utf-8-sig").strip()
            if key:
                os.environ["OPENAI_API_KEY"] = key
                print(f"[INFO] Loaded OpenAI API key from {key_path.name}")
        except (OSError, UnicodeError):
            print(f"[WARN] Could not read {key_path.name}")


def load_presets_from_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            presets = data.get("presets")
            return presets if isinstance(presets, dict) else data
    except Exception as exc:
        print(f"[WARN] Failed to read config.json: {exc}")
    return {}


def save_presets_to_config(presets: dict[str, Any]) -> None:
    data = {"presets": presets}
    CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
