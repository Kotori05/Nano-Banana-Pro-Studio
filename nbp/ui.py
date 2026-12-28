from __future__ import annotations

import importlib.util
import atexit
import mimetypes
import os
import re
import sys
from pathlib import Path
from typing import Any

import gradio as gr

from .config import (
    ASPECT_RATIO_OPTIONS,
    DEFAULT_ADVANCED_CONFIG,
    DEFAULT_MODEL_OPTIONS,
    IMAGE_SIZE_OPTIONS,
    MODEL_CHOICES,
    NANO_BANANA_2_LITE_MODEL,
    NANO_BANANA_3_ASPECT_AUTO,
    NANO_BANANA_3_BACKGROUNDS,
    NANO_BANANA_3_IMAGE_SIZES,
    NANO_BANANA_3_MODEL,
    NANO_BANANA_3_TASKS,
    NANO_BANANA_3_THINKING_LEVELS,
    load_presets_from_config,
    save_presets_to_config,
)
from .export import log_turn_to_md
from .generation import GeminiTransportError, GenerationService
from .openai_images import OPENAI_ASPECT_RATIOS, is_openai_image_model, openai_image_size
from .params import GenerationParams, allowed_sizes_for_model, aspect_key, format_params_preview, is_custom_size, load_last_params
from .png_metadata import read_png_parameters
from .queue_service import QueueService
from .costing import estimate_text, get_ledger
from .task_runtime import TaskRuntime


NANO_BANANA_3_CUSTOM_SIZE_TIP = "Cloud Vertex 支持输入自定义尺寸（例如 1024x768），总像素约为 512² 至 2048²，宽高比限 1:8 至 8:1。宽高比由输入的尺寸决定。"
NANO_BANANA_3_TASK_TIPS = {
    "GENERATE": f"输入提示词生成图片，可上传参考图片或视频。{NANO_BANANA_3_CUSTOM_SIZE_TIP}",
    "MASK_EDIT": "按顺序上传底图、黑白二值 PNG 遮罩、可选参考图。遮罩需与底图同尺寸，白色为编辑区域。输出保留底图尺寸。",
    "UPSCALE": "选择 2K、4K 或 8K，并上传要放大的图片。8K 源图长边至少 4096 像素，或超过 2048 个 32×32 像素块。",
    "SVG_LAYERING": "描述要生成或转换的图形，内嵌位图最高 2K。有 SVG 结果时可下载，并显示返回的 PNG 预览。",
    "LAYERS": "描述需要拆分的图层，或上传待拆分的参考图。",
    "SEGMENT": "上传图片并说明要分割的对象。可追加一张标注好的参考图。",
    "DENSE_SEGMENT": "上传图片，生成密集分割结果。",
    "DEPTH": "上传图片，生成深度图。",
    "NORMALS": "上传图片，生成表面法线图。",
}


def nano_banana_param_values(params: GenerationParams):
    return (
        params.nano_banana_task,
        params.nano_banana_background,
        params.nano_banana_thinking,
        params.nano_banana_search_images,
    )


def save_preset(
    preset_name: str,
    presets: dict[str, Any],
    model_name: str,
    aspect_ratio: str,
    image_size: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_output_tokens: int,
    system_instruction: str,
    enable_search: bool,
    save_png_parameters: bool,
    nano_banana_task: str = "GENERATE",
    nano_banana_background: str = "AUTO",
    nano_banana_thinking: str = "MEDIUM",
    nano_banana_search_images: bool = False,
):
    name = (preset_name or "").strip() or "default"
    presets = dict(presets or {})
    presets[name] = GenerationParams(
        model_name=model_name,
        aspect_ratio=aspect_ratio,
        image_size=image_size,
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        max_output_tokens=int(max_output_tokens),
        system_instruction=system_instruction,
        enable_search=enable_search,
        save_png_parameters=save_png_parameters,
        nano_banana_task=nano_banana_task,
        nano_banana_background=nano_banana_background,
        nano_banana_thinking=nano_banana_thinking,
        nano_banana_search_images=nano_banana_search_images,
    ).public_dict()
    save_presets_to_config(presets)
    return presets, gr.update(choices=list(presets.keys()), value=name)


def load_preset(selected_name: str, presets: dict[str, Any], *, include_nano_banana: bool = False):
    if not selected_name or selected_name not in (presets or {}):
        return (gr.update(),) * (14 if include_nano_banana else 10)
    params = GenerationParams.from_dict(presets[selected_name])
    return params_to_outputs(params, include_nano_banana=include_nano_banana)[1:]


def delete_preset(selected_name: str, presets: dict[str, Any]):
    presets = dict(presets or {})
    if selected_name in presets:
        del presets[selected_name]
        save_presets_to_config(presets)
    choices = list(presets.keys())
    return presets, gr.update(choices=choices, value=choices[0] if choices else None)


def make_params(
    prompt: str,
    model_name: str,
    aspect_ratio: str,
    image_size: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_output_tokens: int,
    system_instruction: str,
    enable_search: bool,
    save_png_parameters: bool,
    nano_banana_task: str = "GENERATE",
    nano_banana_background: str = "AUTO",
    nano_banana_thinking: str = "MEDIUM",
    nano_banana_search_images: bool = False,
) -> GenerationParams:
    return GenerationParams(
        prompt=prompt or "",
        model_name=model_name,
        aspect_ratio=aspect_ratio,
        image_size=image_size,
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        max_output_tokens=int(max_output_tokens),
        system_instruction=system_instruction or "",
        enable_search=bool(enable_search),
        save_png_parameters=bool(save_png_parameters),
        nano_banana_task=nano_banana_task,
        nano_banana_background=nano_banana_background,
        nano_banana_thinking=nano_banana_thinking,
        nano_banana_search_images=nano_banana_search_images,
    ).normalize()


def params_to_outputs(params: GenerationParams, *, include_nano_banana: bool = False):
    aspect_ratio = params.aspect_ratio
    image_size = params.image_size
    if include_nano_banana:
        aspect_ratio = model_aspect_for_ui(params.model_name, aspect_ratio, image_size, params.nano_banana_task)
        image_size = model_image_size_for_ui(params.model_name, image_size, params.nano_banana_task)
    outputs = (
        params.prompt,
        params.model_name,
        params.enable_search,
        aspect_ratio,
        image_size,
        params.temperature,
        params.top_p,
        params.top_k,
        params.max_output_tokens,
        params.system_instruction,
        params.save_png_parameters,
    )
    return (*outputs, *nano_banana_param_values(params)) if include_nano_banana else outputs


def load_last_params_for_ui(*, include_nano_banana: bool = False):
    try:
        params = load_last_params()
        images = [
            path
            for path in normalize_file_list((params.extra or {}).get("user_images", []))
            if os.path.exists(path)
        ]
        outputs = params_to_outputs(params, include_nano_banana=include_nano_banana)
        attachments = format_selected_images(images, params.model_name) if include_nano_banana else format_selected_images(images)
        return (*outputs, gr.update(value=[]), images, attachments)
    except Exception as exc:
        gr.Warning(f"读取上次参数失败: {exc}")
        return (*((gr.update(),) * (16 if include_nano_banana else 12)), [], format_selected_images([]))


def normalize_file_list(files: Any) -> list[str]:
    if not files:
        return []
    if not isinstance(files, list):
        files = [files]
    paths: list[str] = []
    for item in files:
        path = getattr(item, "name", item)
        if path:
            paths.append(str(path))
    return paths


def format_selected_images(paths: list[str], model_name: str = "") -> str:
    if not paths:
        return "尚未选择图片或视频。" if model_name == NANO_BANANA_3_MODEL else "尚未选择图片。"
    return "\n".join(f"{idx + 1}. {path}" for idx, path in enumerate(paths))


def merge_uploaded_files(current_files, existing_files, model_name: str = ""):
    existing = normalize_file_list(existing_files)
    current = normalize_file_list(current_files)
    if not current:
        return gr.update(value=[]), existing, format_selected_images(existing, model_name)
    merged = list(dict.fromkeys(existing + current))
    return gr.update(value=[]), merged, format_selected_images(merged, model_name)


def clear_uploaded_files(model_name: str = ""):
    return gr.update(value=[]), [], format_selected_images([], model_name)


def is_video(path: str) -> bool:
    return (mimetypes.guess_type(path)[0] or "").startswith("video/")


def is_raster_image(path: str) -> bool:
    mime_type = mimetypes.guess_type(path)[0] or ""
    return mime_type.startswith("image/") and mime_type != "image/svg+xml"


def validate_attachments(params: GenerationParams, paths: list[str], *, has_chat_history: bool = False) -> None:
    if params.model_name != NANO_BANANA_3_MODEL:
        if any(is_video(path) for path in paths):
            raise gr.Error("请清空视频附件或切换到 Nano Banana 3。")
        return
    if len(paths) > 14:
        raise gr.Error("Nano Banana 3 每次最多支持 14 个附件。")
    task = params.nano_banana_task
    if task == "MASK_EDIT" and (len(paths) < 2 or Path(paths[1]).suffix.lower() != ".png"):
        raise gr.Error(NANO_BANANA_3_TASK_TIPS[task])
    if task == "UPSCALE" and ((not paths and not has_chat_history) or params.image_size not in nano_banana_sizes_for_task(task)):
        raise gr.Error(NANO_BANANA_3_TASK_TIPS[task])
    if task != "GENERATE" and not all(map(is_raster_image, paths)):
        raise gr.Error(NANO_BANANA_3_TASK_TIPS[task])


def chat_media_messages(role: str, paths: list[str]) -> list[dict[str, Any]]:
    messages = []
    for path in paths:
        if is_raster_image(path):
            content = {"path": path, "alt_text": Path(path).name}
        else:
            content = gr.File(value=path, interactive=False, show_label=False, render=False)
        messages.append({"role": role, "content": content})
    return messages


def gr_chat_send(
    user_input: str,
    image_files: list[str],
    history: list[dict],
    raw_messages: list[dict[str, Any]],
    api_key: str,
    model_name: str,
    aspect_ratio: str,
    image_size: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_output_tokens: int,
    system_instruction: str,
    enable_search: bool,
    save_png_parameters: bool,
    session_dir: str,
    generation_service: GenerationService,
    openai_api_key: str = "",
    *,
    nano_banana_task: str = "GENERATE",
    nano_banana_background: str = "AUTO",
    nano_banana_thinking: str = "MEDIUM",
    nano_banana_search_images: bool = False,
    include_history: bool = False,
):
    image_files = normalize_file_list(image_files)
    params = make_params(
        user_input,
        model_name,
        aspect_ratio,
        image_size,
        temperature,
        top_p,
        top_k,
        max_output_tokens,
        system_instruction,
        enable_search,
        save_png_parameters,
        nano_banana_task,
        nano_banana_background,
        nano_banana_thinking,
        nano_banana_search_images,
    )
    empty_uploads = clear_uploaded_files(params.model_name)
    nano_banana_3 = params.model_name == NANO_BANANA_3_MODEL
    uses_image_inputs = nano_banana_3 and params.nano_banana_task in {"MASK_EDIT", "UPSCALE"}
    if not params.prompt and not image_files and not uses_image_inputs:
        return history, raw_messages, "", *empty_uploads, session_dir
    validate_attachments(params, image_files, has_chat_history=bool(raw_messages))
    params.extra["user_images"] = image_files.copy()

    history = history or []
    raw_messages = raw_messages or []
    user_message = {"role": "user", "text": params.prompt, "images": image_files.copy()}
    user_display = params.prompt
    if nano_banana_3:
        user_message["nano_banana_task"] = params.nano_banana_task
        if user_display:
            history.append({"role": "user", "content": user_display})
        history.extend(chat_media_messages("user", image_files))
    else:
        if image_files:
            user_display += "\n" + "\n".join(f"\n![image]({path.replace(os.sep, '/')})" for path in image_files)
        history.append({"role": "user", "content": user_display})
    response_content: dict[str, Any] = {}
    generate_options = {"response_content": response_content} if nano_banana_3 else {}
    # Default: each generation is independent. Existing conversation remains
    # visible but is sent only when the user explicitly opts in.
    request_history = raw_messages.copy() if include_history else []
    if not nano_banana_3:
        request_history = [
            {**message, "images": [path for path in message.get("images") or [] if is_raster_image(path)]}
            if "nano_banana_task" in message else message
            for message in request_history
        ]
    keep_inputs = False
    try:
        reply_text, generated_images = generation_service.generate(
            api_key=api_key,
            params=params,
            history_messages=request_history,
            user_images=image_files,
            openai_api_key=openai_api_key,
            **generate_options,
        )
    except GeminiTransportError as exc:
        keep_inputs = True
        reply_text = f"错误: {exc}"
        generated_images = []
    except Exception as exc:
        reply_text = f"错误: {exc}"
        generated_images = []

    display_text = f"**[{params.model_name}]**\n{reply_text}" if reply_text else f"**[{params.model_name}]**"
    if generated_images and not nano_banana_3:
        display_text += "\n" + "\n".join(f"\n![generated]({path.replace(os.sep, '/')})" for path in generated_images)
    history.append({"role": "assistant", "content": display_text})
    if nano_banana_3:
        history.extend(chat_media_messages("assistant", generated_images))
    session_dir = log_turn_to_md(
        session_dir,
        user_text=params.prompt,
        user_image_paths=image_files,
        assistant_text=reply_text,
        assistant_image_paths=generated_images,
        params=params,
    )
    if keep_inputs:
        return history, raw_messages, user_input, gr.update(), image_files, format_selected_images(image_files, params.model_name), session_dir

    raw_messages.append(user_message)
    raw_images = []
    if nano_banana_3:
        raw_images = [path for path in generated_images if is_raster_image(path)]
    elif is_openai_image_model(params.model_name):
        raw_images = generated_images.copy()
    assistant_message = {"role": "model", "text": reply_text, "images": raw_images}
    if nano_banana_3 and response_content:
        assistant_message["gemini_content"] = response_content
    raw_messages.append(assistant_message)
    return history, raw_messages, "", *empty_uploads, session_dir


def gr_clear():
    return [], []


def read_png_for_ui(png_file):
    paths = normalize_file_list(png_file)
    if not paths:
        return "请先上传 PNG 文件。", "", None
    try:
        params, raw = read_png_parameters(paths[0])
        return format_params_preview(params, raw), raw, params.public_dict()
    except Exception as exc:
        return f"读取 PNG 参数失败: {exc}", "", None


def send_png_params_to_main(parsed, *, include_nano_banana: bool = False):
    if not parsed:
        gr.Warning("没有可发送的 PNG 参数。")
        return (gr.update(),) * (15 if include_nano_banana else 11)
    return params_to_outputs(GenerationParams.from_dict(parsed), include_nano_banana=include_nano_banana)


def send_png_params_to_queue(parsed, *, include_nano_banana: bool = False):
    if not parsed:
        gr.Warning("没有可发送到智能队列的 PNG 参数。")
        return (gr.update(),) * (15 if include_nano_banana else 11)
    params = GenerationParams.from_dict(parsed)
    outputs = (
        params.prompt,
        params.model_name,
        params.aspect_ratio,
        params.image_size,
        "1" if params.enable_search else "0",
        str(params.temperature),
        str(params.top_p),
        str(params.top_k),
        str(params.max_output_tokens),
        params.system_instruction,
        params.save_png_parameters,
    )
    return (*outputs, *nano_banana_param_values(params)) if include_nano_banana else outputs


def queue_refresh(queue_service: QueueService, selected_id: str | None = None, *, include_files: bool = False):
    choices = queue_service.group_choices()
    selection = gr.update(choices=choices)
    if selected_id is not None:
        selected_id = selected_id.strip()
        selection["value"] = selected_id if selected_id in choices else (choices[0] if choices else None)
    paths = queue_service.gallery_paths()
    previews = []
    files = []
    for path in paths:
        (previews if is_raster_image(path) else files).append(path)
    outputs = queue_service.rows(), selection, queue_service.log_text(), previews
    return (*outputs, gr.update(value=files, visible=bool(files))) if include_files else outputs


def queue_submit(
    prompt,
    ref_images,
    batch_count,
    strategy,
    model_name,
    ar_arr,
    size_arr,
    search_arr,
    temp_arr,
    top_p_arr,
    top_k_arr,
    token_arr,
    api_key,
    sys_inst,
    save_png_parameters,
    queue_service: QueueService,
    openai_api_key: str = "",
    *,
    nano_banana_task: str = "GENERATE",
    nano_banana_background: str = "AUTO",
    nano_banana_thinking: str = "MEDIUM",
    nano_banana_search_images: bool = False,
):
    def first_text(value, default):
        if value is None or str(value).strip() == "":
            return default
        return str(value).split(",")[0].strip()

    def first_float(value, default):
        try:
            return float(first_text(value, default))
        except Exception:
            return float(default)

    def first_int(value, default):
        try:
            return int(float(first_text(value, default)))
        except Exception:
            return int(default)

    base_params = GenerationParams(
        prompt=prompt or "",
        model_name=model_name,
        aspect_ratio=first_text(ar_arr, ASPECT_RATIO_OPTIONS[0]),
        image_size=first_text(size_arr, IMAGE_SIZE_OPTIONS[0]),
        temperature=first_float(temp_arr, DEFAULT_ADVANCED_CONFIG["temperature"]),
        top_p=first_float(top_p_arr, DEFAULT_ADVANCED_CONFIG["top_p"]),
        top_k=first_int(top_k_arr, DEFAULT_ADVANCED_CONFIG["top_k"]),
        max_output_tokens=first_int(token_arr, DEFAULT_ADVANCED_CONFIG["max_output_tokens"]),
        system_instruction=sys_inst or "",
        enable_search=first_text(search_arr, "0").lower() in {"1", "true", "yes", "on"},
        save_png_parameters=bool(save_png_parameters),
        nano_banana_task=nano_banana_task,
        nano_banana_background=nano_banana_background,
        nano_banana_thinking=nano_banana_thinking,
        nano_banana_search_images=nano_banana_search_images,
    ).normalize()
    paths = normalize_file_list(ref_images)
    validate_attachments(base_params, paths)
    if base_params.model_name == NANO_BANANA_3_MODEL and base_params.nano_banana_task == "UPSCALE":
        sizes = [size.strip().upper() for size in (size_arr or base_params.image_size).split(",")]
        if any(size not in nano_banana_sizes_for_task("UPSCALE") for size in sizes):
            raise gr.Error(NANO_BANANA_3_TASK_TIPS["UPSCALE"])
    queue_service.submit_group(
        prompt=prompt or "",
        ref_images=paths,
        batch_count=int(batch_count or 1),
        strategy=strategy,
        base_params=base_params,
        param_arrays={
            "aspect_ratio": ar_arr,
            "image_size": size_arr,
            "enable_search": search_arr,
            "temperature": temp_arr,
            "top_p": top_p_arr,
            "top_k": top_k_arr,
            "max_output_tokens": token_arr,
        },
        api_key=api_key or "",
        openai_api_key=openai_api_key,
    )
    return queue_refresh(queue_service, None)


def queue_move(selected_id: str, direction: int, queue_service: QueueService):
    if selected_id:
        queue_service.move_group(selected_id.strip(), direction)
    return queue_refresh(queue_service, selected_id)


def queue_delete(selected_id: str, queue_service: QueueService):
    if selected_id:
        queue_service.delete_group(selected_id.strip())
    return queue_refresh(queue_service)


def queue_action(action: str, selected_id: str, queue_service: QueueService):
    selected_id = (selected_id or "").strip() or None
    if action == "skip_item":
        queue_service.skip_item(selected_id)
    elif action == "skip_group":
        queue_service.skip_group(selected_id)
    elif action == "abort":
        queue_service.abort()
    elif action == "resume":
        try:
            queue_service.resume_group(selected_id or "")
        except ValueError:
            pass
    return queue_refresh(queue_service, selected_id)


def queue_resume(selected_id: str, concurrency: int, queue_service: QueueService):
    queue_service.set_concurrency(int(concurrency or 1))
    return queue_action("resume", selected_id, queue_service)


def select_queue_row(table, evt: gr.SelectData):
    try:
        row_index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        row = table.iloc[row_index].tolist() if hasattr(table, "iloc") else table[row_index]
        return str(row[0])
    except Exception:
        pass
    if isinstance(evt.value, list) and evt.value:
        return str(evt.value[0])
    return gr.update()


def load_optional_plugins(plugin_dir: str = "plugins") -> None:
    path = Path(plugin_dir).resolve()
    if not path.exists():
        return
    for file_path in path.glob("*.py"):
        if file_path.name.startswith("__") or file_path.name == "queue_manager.py":
            continue
        try:
            spec = importlib.util.spec_from_file_location(file_path.stem, file_path)
            if not spec or not spec.loader:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[file_path.stem] = module
            spec.loader.exec_module(module)
            if hasattr(module, "create_tab") and callable(module.create_tab):
                module.create_tab()
        except Exception as exc:
            print(f"[WARN] Failed to load optional plugin {file_path.name}: {exc}")


def model_aspect_for_ui(model_name: str, aspect_ratio: str, image_size: str = "", task: str = "GENERATE"):
    supported = ASPECT_RATIO_OPTIONS
    choices = supported
    if is_openai_image_model(model_name):
        supported = [option for option in supported if aspect_key(option) in OPENAI_ASPECT_RATIOS]
        # Existing Gemini pixel labels do not describe the OpenAI output sizes.
        choices = [(" ".join(option.split()[:-1]), option) for option in supported]
    elif model_name == NANO_BANANA_3_MODEL:
        choices = [NANO_BANANA_3_ASPECT_AUTO, *((" ".join(option.split()[:-1]), option) for option in supported)]
    if aspect_ratio in {NANO_BANANA_3_ASPECT_AUTO, "auto"}:
        value = NANO_BANANA_3_ASPECT_AUTO if model_name == NANO_BANANA_3_MODEL else supported[0]
    else:
        value = next((option for option in supported if aspect_key(option) == aspect_key(aspect_ratio)), supported[0])
    fixed_size = model_name == NANO_BANANA_3_MODEL and (
        task in {"MASK_EDIT", "UPSCALE"} or (task == "GENERATE" and is_custom_size(image_size))
    )
    return gr.update(choices=choices, value=value, interactive=not fixed_size)


def nano_banana_sizes_for_task(task: str) -> list[str]:
    return allowed_sizes_for_model(NANO_BANANA_3_MODEL, task)


def model_image_size_for_ui(model_name: str, image_size: str, nano_banana_task: str = "GENERATE"):
    choices = IMAGE_SIZE_OPTIONS
    allow_custom_value = False
    interactive = True
    if model_name == NANO_BANANA_2_LITE_MODEL:
        choices = ["1K"]
    elif model_name == NANO_BANANA_3_MODEL:
        choices = nano_banana_sizes_for_task(nano_banana_task)
        allow_custom_value = nano_banana_task == "GENERATE"
        interactive = nano_banana_task != "MASK_EDIT"
    value = image_size
    if image_size not in choices and not (allow_custom_value and is_custom_size(image_size)):
        value = choices[-1] if model_name == NANO_BANANA_3_MODEL and nano_banana_task == "SVG_LAYERING" else choices[0]
    return gr.update(choices=choices, value=value, allow_custom_value=allow_custom_value, interactive=interactive)


def nano_banana_search_supported(task: str) -> bool:
    return task == "GENERATE"


def model_controls_for_ui(model_name: str, aspect_ratio: str, image_size: str, nano_banana_task: str = "GENERATE"):
    openai = is_openai_image_model(model_name)
    lite = model_name == NANO_BANANA_2_LITE_MODEL
    nano_banana_3 = model_name == NANO_BANANA_3_MODEL
    aspect = model_aspect_for_ui(model_name, aspect_ratio, image_size, nano_banana_task)
    if openai:
        image_size = model_image_size_for_ui(model_name, image_size)["value"]
        size = openai_image_size(aspect["value"], image_size)
        note = f"GPT Image：请求尺寸 **{size}**，质量由模型自动选择。System Instruction 合并到提示词；采样参数和 Google Search 不适用。"
        if image_size == "4K":
            note += " 4K 按最大边 3840 和总像素上限换算，超出 2560×1440 的尺寸为实验支持。"
    elif nano_banana_3:
        note = NANO_BANANA_3_TASK_TIPS.get(nano_banana_task, "")
        if nano_banana_task == "UPSCALE":
            note += " 对话中未上传新图时，会使用最近生成的图片。"
    elif lite:
        note = "Nano Banana 2 Lite：仅支持 1K，最多 4096 输出 tokens，不支持 Google Search；主页面和队列会自动使用这些限制。"
    else:
        note = "Gemini 使用 Google 认证及下方的生成参数。"
    search_update = gr.update(interactive=not openai and not lite and (
        not nano_banana_3 or nano_banana_search_supported(nano_banana_task)
    ))
    sampling_supported = not openai and not nano_banana_3
    token_update = gr.update(interactive=sampling_supported, maximum=32768)
    if lite:
        search_update.update(value=False)
        token_update.update(value=4096, maximum=4096)
    return (
        aspect, search_update, *(gr.update(interactive=sampling_supported) for _ in range(3)), token_update, note,
    )


def queue_model_controls_for_ui(model_name: str, nano_banana_task: str = "GENERATE"):
    if model_name == NANO_BANANA_2_LITE_MODEL:
        return (
            gr.update(value="1K", interactive=False),
            gr.update(value="0", interactive=False),
            gr.update(value="4096", interactive=False),
        )
    openai = is_openai_image_model(model_name)
    nano_banana_3 = model_name == NANO_BANANA_3_MODEL
    return (
        gr.update(interactive=True),
        gr.update(interactive=not openai and (not nano_banana_3 or nano_banana_search_supported(nano_banana_task))),
        gr.update(interactive=not openai and not nano_banana_3),
    )


def nano_banana_controls_for_ui(model_name: str, task: str, image_upload_label: str):
    nano_banana_3 = model_name == NANO_BANANA_3_MODEL
    fixed_background = {
        "LAYERS": "AUTO",
        "SEGMENT": "TRANSPARENT",
        "DENSE_SEGMENT": "OPAQUE",
        "DEPTH": "OPAQUE",
        "NORMALS": "OPAQUE",
    }.get(task) if nano_banana_3 else None
    background = gr.update(interactive=fixed_background is None and task != "UPSCALE")
    accepts_video = nano_banana_3 and task == "GENERATE"
    if fixed_background is not None:
        background["value"] = fixed_background
    return (
        gr.update(visible=nano_banana_3),
        background,
        gr.update(interactive=nano_banana_search_supported(task)),
        gr.update(
            file_types=["image", "video"] if accepts_video else ["image"],
            label="拖拽图片或视频到这里（可按顺序追加）" if accepts_video else image_upload_label,
        ),
    )


def main_editor_controls(model_name: str, aspect_ratio: str, image_size: str, task: str):
    return (
        *model_controls_for_ui(model_name, aspect_ratio, image_size, task),
        model_image_size_for_ui(model_name, image_size, task),
        *nano_banana_controls_for_ui(model_name, task, "拖拽图片到这里（可多次追加）"),
    )


def queue_editor_controls(model_name: str, aspect_array: str, size_array: str, task: str):
    nano_banana_3 = model_name == NANO_BANANA_3_MODEL
    size, search, tokens = queue_model_controls_for_ui(model_name, task)
    size_options = model_image_size_for_ui(model_name, "", task)
    aspect_example = NANO_BANANA_3_ASPECT_AUTO if nano_banana_3 else "1:1"
    aspects = gr.update(
        interactive=size_options["interactive"] and not (nano_banana_3 and task == "UPSCALE"),
        info=f"逗号分隔，例如 16:9, {aspect_example}。",
    )
    size["interactive"] = size["interactive"] and size_options["interactive"]
    size["info"] = f"逗号分隔，可选 {' / '.join(size_options['choices'])}。"
    if size_options["allow_custom_value"]:
        size["info"] += " Cloud Vertex 可输入 1024x768 等自定义尺寸。"
    if not nano_banana_3:
        ratios = [part.strip() for part in (aspect_array or "").split(",")]
        fixed_ratios = ["16:9" if ratio.lower() in {"auto", NANO_BANANA_3_ASPECT_AUTO} else ratio for ratio in ratios]
        if fixed_ratios != ratios:
            aspects["value"] = ", ".join(fixed_ratios)
    if size_array and "value" not in size:
        values = [part.strip() for part in size_array.split(",")]
        fixed_sizes = [model_image_size_for_ui(model_name, value.upper(), task)["value"] for value in values]
        if fixed_sizes != [value.upper() for value in values]:
            size["value"] = ", ".join(fixed_sizes)
    sampling_supported = not nano_banana_3
    return (
        size, search, tokens, *(gr.update(interactive=sampling_supported) for _ in range(3)), aspects,
        NANO_BANANA_3_TASK_TIPS.get(task, "") if nano_banana_3 else "",
        *nano_banana_controls_for_ui(model_name, task, "拖拽参考图片到这里（可多次追加）"),
    )


def create_nano_banana_controls(initial: GenerationParams):
    with gr.Column(visible=initial.model_name == NANO_BANANA_3_MODEL) as controls:
        task = gr.Dropdown(label="Nano Banana 3 任务", choices=list(NANO_BANANA_3_TASKS), value=initial.nano_banana_task)
        background = gr.Dropdown(label="背景", choices=list(NANO_BANANA_3_BACKGROUNDS), value=initial.nano_banana_background)
        thinking = gr.Dropdown(label="思考级别", choices=list(NANO_BANANA_3_THINKING_LEVELS), value=initial.nano_banana_thinking)
        search_images = gr.Checkbox(label="启用 Google 图片搜索", value=initial.nano_banana_search_images)
    return controls, task, background, thinking, search_images


ASYNC_MODE_CHOICES = ["后台任务（Background）", "批处理（Batch）"]
ASYNC_PROVIDERS = ["Google", "OpenAI"]


def task_mode_key(label: str) -> str:
    return "batch" if "批处理" in str(label) or str(label).lower() == "batch" else "background"


def task_preview_ui(mode_label: str, model: str, image_size: str) -> str:
    mode = task_mode_key(mode_label)
    provider = "OpenAI" if is_openai_image_model(model) else "Google"
    preview = estimate_text(provider, model, mode, image_size)
    boundary = ""
    if provider == "Google" and mode == "background" and model != NANO_BANANA_3_MODEL:
        boundary = "\n\n⚠ Google 后台仅支持 gemini-nano-banana-3；其它模型请选择 Batch 或仅在主页面即时生成。"
    elif provider == "Google" and mode == "batch":
        boundary = "\n\nGoogle Batch 使用 Developer API Key；默认基础输出价减半，专用图像任务当前只即时生成。"
    elif provider == "Google" and mode == "background":
        boundary = "\n\n使用 Interactions background=true 且 store=true；提交后轮询同一 ID，不自动重发。"
    elif provider == "OpenAI" and mode == "batch":
        boundary = "\n\nOpenAI Batch 当前仅无参考图文生图（/v1/images/generations，24h）。"
    elif provider == "OpenAI":
        boundary = "\n\nOpenAI Background 通过 Responses 图片工具，顶层主线模型默认 gpt-6.3-astra；不是 Images API 的透明背景字段。"
    return preview + boundary + "\n\n" + get_ledger().summary()


def main_cost_preview_ui(model: str, image_size: str) -> str:
    """Immediate-request expected price, using the same published price book."""
    provider = "OpenAI" if is_openai_image_model(model) else "Google"
    return estimate_text(provider, model, "standard", image_size)


def task_submit_ui(
    mode_label: str, model: str, prompt_text: str, uploaded: Any, image_size: str, aspect_ratio: str,
    nano_task: str, nano_background: str, nano_thinking: str, search_images: bool,
    google_key: str, openai_key: str, host_model: str, runtime: TaskRuntime,
):
    try:
        mode = task_mode_key(mode_label)
        if mode == "batch":
            raise ValueError("真实 Batch 只能先保存智能队列任务组、选中任务组后提交；一个 Prompt 的多行文本不会拆成多条请求。")
        refs = normalize_file_list(uploaded)
        params = make_params(
            prompt_text, model, aspect_ratio, image_size, 0.9, .95, 40, 8192, "", False, True,
            nano_task, nano_background, nano_thinking, search_images,
        )
        if refs:
            validate_attachments(params, refs)
        prompts = [prompt_text]
        if not prompts or not any(str(p).strip() for p in prompts):
            raise ValueError("请输入 Prompt；Batch 每行是一份独立 Prompt。")
        job = runtime.submit(mode, params, prompts=prompts, references=refs,
                             google_key=google_key, openai_key=openai_key, host_model=host_model)
        status = (f"已提交本地任务 {job['id'][:8]}（{job['mode']}）。提交前已保存上次参数；"
                  "远端任务 ID 和结果会显示在下方任务表。")
        return runtime.task_text(), get_ledger().summary(), status
    except Exception as exc:
        # Local validation failures never create a remote task.
        return runtime.task_text(), get_ledger().summary(), f"提交失败（尚未发送）：{exc}"


def task_manual_query_ui(provider: str, mode_label: str, remote_id: str, model: str,
                         google_key: str, openai_key: str, runtime: TaskRuntime):
    try:
        job = runtime.query(provider, task_mode_key(mode_label), remote_id,
                            google_key=google_key, openai_key=openai_key, model=model)
        return runtime.task_text(), get_ledger().summary(), runtime.last_message
    except Exception as exc:
        return runtime.task_text(), get_ledger().summary(), f"手动查询失败：{exc}"


def task_resume_ui(google_key: str, openai_key: str, runtime: TaskRuntime):
    message = runtime.resume_pending(google_key, openai_key)
    return runtime.task_text(), get_ledger().summary(), message


def create_gradio_app() -> gr.Blocks:
    presets = load_presets_from_config()
    first_key = next(iter(presets.keys()), None)
    initial = GenerationParams.from_dict(presets.get(first_key, {})) if first_key else GenerationParams()
    generation_service = GenerationService(max_concurrency=1)
    queue_service = QueueService(generation_service)
    task_runtime = TaskRuntime()
    atexit.register(task_runtime.close)

    with gr.Blocks(title="Banana Studio") as demo:
        gr.Markdown("# Banana Studio")
        task_startup_banner = gr.Markdown(task_runtime.startup_text() if task_runtime.store.pending() else "")
        global_cost_display = gr.Markdown(get_ledger().summary())
        with gr.Tabs():
            with gr.Tab("主页面"):
                raw_messages_state = gr.State([])
                export_session_dir = gr.State("")
                image_files_state = gr.State([])
                with gr.Row():
                    with gr.Column(scale=1, min_width=320):
                        gr.Markdown("### 设置")
                        api_key = gr.Textbox(
                            label="GOOGLE_CLOUD_API_KEY（留空则使用环境变量）",
                            value=os.environ.get("GOOGLE_CLOUD_API_KEY", ""),
                            type="password",
                        )
                        openai_api_key = gr.Textbox(
                            label="OpenAI API Key（主页面 / 智能队列共用）",
                            type="password",
                            placeholder="sk-...；留空使用 OPENAI_API_KEY 环境变量或 OPENAI_API_KEY.txt",
                            info="仅用于 GPT Image 模型，密钥不写入预设、PNG 或生成记录。",
                        )
                        model_name = gr.Dropdown(label="模型", choices=MODEL_CHOICES, value=initial.model_name)
                        enable_search = gr.Checkbox(label="启用 Google Search", value=initial.enable_search)
                        save_png_parameters = gr.Checkbox(label="保存生成参数到 PNG", value=initial.save_png_parameters)
                        initial_aspect = model_aspect_for_ui(initial.model_name, initial.aspect_ratio, initial.image_size, initial.nano_banana_task)
                        initial_size = model_image_size_for_ui(initial.model_name, initial.image_size, initial.nano_banana_task)
                        aspect_ratio = gr.Dropdown(
                            label="图片宽高比", choices=initial_aspect["choices"], value=initial_aspect["value"],
                            interactive=initial_aspect["interactive"],
                        )
                        image_size = gr.Dropdown(
                            label="图片尺寸", choices=initial_size["choices"], value=initial_size["value"],
                            allow_custom_value=initial_size["allow_custom_value"], interactive=initial_size["interactive"],
                        )
                        main_nano_group, main_task, main_background, main_thinking, main_search_images = create_nano_banana_controls(initial)
                        model_info = gr.Markdown()
                        temperature = gr.Slider(label="temperature", minimum=0.0, maximum=2.0, value=initial.temperature, step=0.05)
                        top_p = gr.Slider(label="top_p", minimum=0.0, maximum=1.0, value=initial.top_p, step=0.01)
                        top_k = gr.Slider(label="top_k", minimum=1, maximum=100, value=initial.top_k, step=1)
                        max_output_tokens = gr.Slider(
                            label="max_output_tokens",
                            minimum=256,
                            maximum=32768,
                            value=initial.max_output_tokens,
                            step=256,
                        )
                        system_instruction = gr.Textbox(label="System Instruction（系统指令）", lines=4, value=initial.system_instruction)
                        btn_load_last = gr.Button("读取上次参数")

                        gr.Markdown("### 参数预设")
                        presets_state = gr.State(presets)
                        preset_name_input = gr.Textbox(label="预设名称", value=first_key or "")
                        preset_dropdown = gr.Dropdown(label="已保存预设", choices=list(presets.keys()), value=first_key)
                        with gr.Row():
                            btn_save_preset = gr.Button("保存")
                            btn_load_preset = gr.Button("加载")
                            btn_delete_preset = gr.Button("删除")

                    with gr.Column(scale=2):
                        gr.Markdown("### 对话")
                        chatbot = gr.Chatbot(label="对话记录", height=520, type="messages")
                        user_input = gr.Textbox(label="Prompt / 消息", lines=4)
                        upload = nano_banana_controls_for_ui(initial.model_name, initial.nano_banana_task, "拖拽图片到这里（可多次追加）")[-1]
                        image_upload = gr.File(label=upload["label"], file_types=upload["file_types"], file_count="multiple", type="filepath")
                        selected_images = gr.Textbox(label="已选择附件（上传顺序）", value=format_selected_images([], initial.model_name), lines=5, interactive=False)
                        with gr.Row():
                            send_btn = gr.Button("发送", variant="primary")
                            clear_images_btn = gr.Button("清空附件")
                            clear_btn = gr.Button("清空对话")
                        main_cost_preview = gr.Markdown(main_cost_preview_ui(initial.model_name, initial_size["value"]))

                main_nano_params = [main_task, main_background, main_thinking, main_search_images]
                main_param_outputs = [
                    user_input,
                    model_name,
                    enable_search,
                    aspect_ratio,
                    image_size,
                    temperature,
                    top_p,
                    top_k,
                    max_output_tokens,
                    system_instruction,
                    save_png_parameters,
                    *main_nano_params,
                ]

                btn_load_last.click(
                    fn=lambda: load_last_params_for_ui(include_nano_banana=True),
                    outputs=[*main_param_outputs, image_upload, image_files_state, selected_images],
                )
                image_upload.upload(
                    fn=merge_uploaded_files, inputs=[image_upload, image_files_state, model_name],
                    outputs=[image_upload, image_files_state, selected_images],
                )
                clear_images_btn.click(fn=clear_uploaded_files, inputs=model_name, outputs=[image_upload, image_files_state, selected_images])
                send_btn.click(
                    fn=lambda key, task, background, thinking, search_images, *args: gr_chat_send(
                        *args, generation_service=generation_service, openai_api_key=key,
                        nano_banana_task=task, nano_banana_background=background,
                        nano_banana_thinking=thinking, nano_banana_search_images=search_images,
                    ),
                    inputs=[
                        openai_api_key,
                        *main_nano_params,
                        user_input,
                        image_files_state,
                        chatbot,
                        raw_messages_state,
                        api_key,
                        model_name,
                        aspect_ratio,
                        image_size,
                        temperature,
                        top_p,
                        top_k,
                        max_output_tokens,
                        system_instruction,
                        enable_search,
                        save_png_parameters,
                        export_session_dir,
                    ],
                    outputs=[chatbot, raw_messages_state, user_input, image_upload, image_files_state, selected_images, export_session_dir],
                )
                clear_btn.click(fn=gr_clear, outputs=[chatbot, raw_messages_state])

                model_inputs = [model_name, aspect_ratio, image_size, main_task]
                gr.on(
                    triggers=[demo.load, model_name.change, main_task.change],
                    fn=main_editor_controls, inputs=model_inputs,
                    outputs=[
                        aspect_ratio, enable_search, temperature, top_p, top_k, max_output_tokens, model_info,
                        image_size, main_nano_group, main_background, main_search_images, image_upload,
                    ],
                    queue=False, show_progress="hidden",
                )
                image_size.change(
                    fn=lambda *args: (model_aspect_for_ui(*args), model_controls_for_ui(*args)[-1]),
                    inputs=model_inputs, outputs=[aspect_ratio, model_info], queue=False, show_progress="hidden",
                )
                aspect_ratio.change(
                    fn=lambda *args: model_controls_for_ui(*args)[-1],
                    inputs=model_inputs, outputs=model_info, queue=False, show_progress="hidden",
                )
                gr.on(
                    triggers=[model_name.change, image_size.change],
                    fn=main_cost_preview_ui, inputs=[model_name, image_size],
                    outputs=[main_cost_preview], queue=False, show_progress="hidden",
                )

                btn_save_preset.click(
                    fn=save_preset,
                    inputs=[
                        preset_name_input,
                        presets_state,
                        model_name,
                        aspect_ratio,
                        image_size,
                        temperature,
                        top_p,
                        top_k,
                        max_output_tokens,
                        system_instruction,
                        enable_search,
                        save_png_parameters,
                        *main_nano_params,
                    ],
                    outputs=[presets_state, preset_dropdown],
                )
                btn_load_preset.click(
                    fn=lambda name, presets: load_preset(name, presets, include_nano_banana=True),
                    inputs=[preset_dropdown, presets_state],
                    outputs=main_param_outputs[1:],
                )
                btn_delete_preset.click(fn=delete_preset, inputs=[preset_dropdown, presets_state], outputs=[presets_state, preset_dropdown])

            with gr.Tab("PNG 参数读取"):
                parsed_png_state = gr.State(None)
                png_file = gr.File(label="PNG 文件", file_types=[".png"], type="filepath")
                png_preview = gr.Textbox(label="解析后的参数", lines=14)
                png_raw = gr.Textbox(label="原始参数文本", lines=10)
                with gr.Row():
                    read_png_btn = gr.Button("读取 PNG")
                    send_png_btn = gr.Button("发送到主页面", variant="primary")
                    send_png_queue_btn = gr.Button("发送到智能队列")
                read_png_btn.click(fn=read_png_for_ui, inputs=png_file, outputs=[png_preview, png_raw, parsed_png_state])
                png_file.change(fn=read_png_for_ui, inputs=png_file, outputs=[png_preview, png_raw, parsed_png_state])
                send_png_btn.click(
                    fn=lambda parsed: send_png_params_to_main(parsed, include_nano_banana=True),
                    inputs=parsed_png_state, outputs=main_param_outputs,
                )

            with gr.Tab("智能队列"):
                gr.Markdown("### 队列")
                queue_image_files_state = gr.State([])
                with gr.Row():
                    with gr.Column(scale=4):
                        queue_prompt = gr.Textbox(label="Prompt", lines=4)
                        queue_images = gr.File(label="拖拽参考图片到这里（可多次追加）", file_count="multiple", type="filepath", file_types=["image"])
                        queue_selected_images = gr.Textbox(label="已选择参考附件（上传顺序）", value=format_selected_images([]), lines=5, interactive=False)
                        queue_clear_images_btn = gr.Button("清空参考附件")
                        with gr.Row():
                            queue_batch = gr.Slider(label="执行次数（其中单条 Prompt 的重复抽卡次数）", minimum=1, maximum=32, value=1, step=1)
                            queue_strategy = gr.Radio(
                                label="差异化策略",
                                choices=["随机种子扰动", "风格轮换", "仅参数变化"],
                                value="随机种子扰动",
                            )
                            queue_concurrency = gr.Slider(label="并发数", minimum=1, maximum=8, value=1, step=1)
                        with gr.Accordion("参数数组", open=True):
                            queue_model = gr.Dropdown(label="模型", choices=MODEL_CHOICES, value=DEFAULT_MODEL_OPTIONS[3])
                            queue_ar = gr.Textbox(label="宽高比", value="16:9")
                            queue_size = gr.Textbox(label="图片尺寸", value="4K")
                            queue_search = gr.Textbox(label="Google Search (0/1)", value="0")
                            queue_nano_group, queue_task, queue_background, queue_thinking, queue_search_images = create_nano_banana_controls(GenerationParams())
                            queue_model_info = gr.Markdown()
                            queue_temp = gr.Textbox(label="Temperature", value="0.9")
                            queue_top_p = gr.Textbox(label="Top P", value="0.95")
                            queue_top_k = gr.Textbox(label="Top K", value="40")
                            queue_tokens = gr.Textbox(label="Max output tokens", value="8192")
                            queue_sys = gr.Textbox(label="System Instruction（系统指令）", lines=2)
                            queue_save_png = gr.Checkbox(label="保存生成参数到 PNG", value=True)
                        queue_api_key = gr.Textbox(label="Google API Key（可选）", type="password")
                        gr.Markdown("GPT Image 使用主页面设置中 Google 密钥下方的 **OpenAI API Key**。宽高比支持 1:3 至 3:1；尺寸为 1K / 2K / 4K。Google Search 和采样参数仅用于 Gemini。")
                        gr.Markdown("Nano Banana 2 / 2.1 支持 1K、2K、4K；2 Lite 仅支持 1K，最多 4096 输出 tokens，不支持搜索。")
                        queue_submit_btn = gr.Button("加入任务组")
                    with gr.Column(scale=5):
                        selected_group_id = gr.Dropdown(label="选择任务组", choices=[], value=None)
                        queue_table = gr.Dataframe(
                            label="队列列表",
                            headers=["ID", "状态", "进度", "结果数", "Prompt", "错误"],
                            datatype=["str", "str", "str", "number", "str", "str"],
                            interactive=False,
                        )
                        with gr.Row():
                            move_up_btn = gr.Button("↑ 上移")
                            move_down_btn = gr.Button("↓ 下移")
                            delete_btn = gr.Button("X 取消/删除", variant="stop")
                        with gr.Row():
                            skip_item_btn = gr.Button("跳过单项")
                            skip_group_btn = gr.Button("跳过组")
                            abort_btn = gr.Button("中止", variant="stop")
                            resume_btn = gr.Button("继续 / 启动队列", variant="primary")
                        queue_log = gr.Textbox(label="队列日志", lines=10)
                        queue_gallery = gr.Gallery(label="队列结果", columns=3, height=520, object_fit="contain")
                        queue_files = gr.File(label="下载队列文件", file_count="multiple", interactive=False, visible=False)

                queue_outputs = [queue_table, selected_group_id, queue_log, queue_gallery]
                queue_nano_params = [queue_task, queue_background, queue_thinking, queue_search_images]
                gr.on(
                    triggers=[demo.load, queue_model.change, queue_task.change],
                    fn=queue_editor_controls, inputs=[queue_model, queue_ar, queue_size, queue_task],
                    outputs=[
                        queue_size, queue_search, queue_tokens, queue_temp, queue_top_p, queue_top_k, queue_ar,
                        queue_model_info, queue_nano_group, queue_background, queue_search_images, queue_images,
                    ],
                    queue=False, show_progress="hidden",
                )
                queue_images.upload(
                    fn=merge_uploaded_files,
                    inputs=[queue_images, queue_image_files_state, queue_model],
                    outputs=[queue_images, queue_image_files_state, queue_selected_images],
                )
                queue_clear_images_btn.click(
                    fn=clear_uploaded_files, inputs=queue_model,
                    outputs=[queue_images, queue_image_files_state, queue_selected_images],
                )
                queue_submit_btn.click(
                    fn=lambda key, task, background, thinking, search_images, *args: queue_submit(
                        *args, queue_service=queue_service, openai_api_key=key,
                        nano_banana_task=task, nano_banana_background=background,
                        nano_banana_thinking=thinking, nano_banana_search_images=search_images,
                    ),
                    inputs=[
                        openai_api_key,
                        *queue_nano_params,
                        queue_prompt,
                        queue_image_files_state,
                        queue_batch,
                        queue_strategy,
                        queue_model,
                        queue_ar,
                        queue_size,
                        queue_search,
                        queue_temp,
                        queue_top_p,
                        queue_top_k,
                        queue_tokens,
                        queue_api_key,
                        queue_sys,
                        queue_save_png,
                    ],
                    outputs=queue_outputs,
                )
                send_png_queue_btn.click(
                    fn=lambda parsed: send_png_params_to_queue(parsed, include_nano_banana=True),
                    inputs=parsed_png_state,
                    outputs=[
                        queue_prompt,
                        queue_model,
                        queue_ar,
                        queue_size,
                        queue_search,
                        queue_temp,
                        queue_top_p,
                        queue_top_k,
                        queue_tokens,
                        queue_sys,
                        queue_save_png,
                        *queue_nano_params,
                    ],
                )
                move_up_btn.click(fn=lambda group_id: queue_move(group_id, -1, queue_service), inputs=selected_group_id, outputs=queue_outputs)
                move_down_btn.click(fn=lambda group_id: queue_move(group_id, 1, queue_service), inputs=selected_group_id, outputs=queue_outputs)
                delete_btn.click(fn=lambda group_id: queue_delete(group_id, queue_service), inputs=selected_group_id, outputs=queue_outputs)
                skip_item_btn.click(fn=lambda group_id: queue_action("skip_item", group_id, queue_service), inputs=selected_group_id, outputs=queue_outputs)
                skip_group_btn.click(fn=lambda group_id: queue_action("skip_group", group_id, queue_service), inputs=selected_group_id, outputs=queue_outputs)
                abort_btn.click(fn=lambda group_id: queue_action("abort", group_id, queue_service), inputs=selected_group_id, outputs=queue_outputs)
                resume_btn.click(
                    fn=lambda group_id, concurrency: queue_resume(group_id, concurrency, queue_service),
                    inputs=[selected_group_id, queue_concurrency],
                    outputs=queue_outputs,
                )
                queue_table.select(fn=select_queue_row, inputs=queue_table, outputs=selected_group_id)
                refresh_timer = gr.Timer(2)
                refresh_timer.tick(
                    fn=lambda: queue_refresh(queue_service, include_files=True),
                    outputs=[*queue_outputs, queue_files],
                )

            with gr.Tab("后台 / 批量 / 计费"):
                gr.Markdown("### 服务端后台 / Batch 任务与本地计价")
                gr.Markdown(
                    "这里才是真正的服务端异步：Google Interactions `background=true, store=true`（目前仅 "
                    "`gemini-nano-banana-3`）、OpenAI Responses 图片工具后台任务，以及 Google / OpenAI Batch。"
                    "常规主页面仍保持标准即时生成；API Key 不写入 SQLite。详见 `docs/ASYNC-BILLING.md`。"
                )
                gr.Markdown(task_runtime.startup_text())
                with gr.Row():
                    task_resume_btn = gr.Button("确认并恢复未完成任务（仅查询，不重发）", variant="primary")
                    task_cost_total = gr.Markdown(get_ledger().summary())
                with gr.Row():
                    with gr.Column(scale=1):
                        task_mode = gr.Radio(label="请求模式（Batch 请先保存并选择队列任务组）",
                                             choices=ASYNC_MODE_CHOICES[:1], value=ASYNC_MODE_CHOICES[0])
                        task_model = gr.Dropdown(label="图像模型", choices=MODEL_CHOICES, value=NANO_BANANA_3_MODEL)
                        task_prompt = gr.Textbox(
                            label="Prompt（Batch：每行一份独立请求）", lines=5,
                            placeholder="Background：一个 Prompt；Batch：每行一个 Prompt",
                        )
                        task_uploads = gr.File(label="参考图（Google Background/Batch；OpenAI Background 也支持）",
                                               file_count="multiple", type="filepath", file_types=["image"])
                        task_size = gr.Dropdown(label="尺寸", choices=["1K", "2K", "4K", "8K"], value="1K")
                        task_aspect = gr.Dropdown(
                            label="宽高比", choices=ASPECT_RATIO_OPTIONS,
                            value=initial.aspect_ratio if initial.aspect_ratio in ASPECT_RATIO_OPTIONS else ASPECT_RATIO_OPTIONS[0],
                        )
                        with gr.Accordion("高级参数（NB3 专用任务 / 背景 / 思考）", open=False):
                            task_nano_group, task_nano_task, task_nano_background, task_nano_thinking, task_nano_search = (
                                create_nano_banana_controls(GenerationParams())
                            )
                            task_nano_group.visible = True
                        task_host_model = gr.Textbox(
                            label="OpenAI 主线模型（仅 Background）", value="gpt-6.3-astra",
                            info="Responses 顶层 model；图像工具仍使用上方选择的 GPT Image 模型。需要账户有对应访问权限。",
                        )
                        task_submit_btn = gr.Button("提交异步任务", variant="primary")
                        task_status = gr.Textbox(label="提交 / 恢复 / 手动查询结果", lines=3)
                        task_cost_preview = gr.Markdown(
                            task_preview_ui(ASYNC_MODE_CHOICES[0], NANO_BANANA_3_MODEL, "1K")
                        )
                    with gr.Column(scale=2):
                        task_textbox = gr.Textbox(label="任务表（每 2 秒读取本地 SQLite；仅确认后才网络轮询）",
                                                  value=task_runtime.task_text(), lines=16, interactive=False)
                        with gr.Accordion("手动查询 / 导入已有远端任务 ID", open=False):
                            gr.Markdown(
                                "先看控制台 `[RECV]` / `[TASK_ID]` 诊断日志。输入日志中已有的 Google Interaction/Job 名或 "
                                "OpenAI response/batch ID。已跟踪的任务会重新查询；其它任务会导入为手动任务。"
                                "不会重新提交。手动导入缺少原 Prompt 时，PNG 中的参数为通用占位参数。"
                            )
                            with gr.Row():
                                task_manual_provider = gr.Dropdown(label="供应商", choices=ASYNC_PROVIDERS, value="Google")
                                task_manual_mode = gr.Radio(label="远端类型", choices=ASYNC_MODE_CHOICES, value=ASYNC_MODE_CHOICES[0])
                            task_manual_id = gr.Textbox(label="远端任务 ID", placeholder="v1_…（Interaction）或 resp_… / batch_… / batches/…")
                            task_manual_model = gr.Dropdown(label="导入时用于 PNG 元数据的模型", choices=MODEL_CHOICES, value=NANO_BANANA_3_MODEL)
                            task_manual_btn = gr.Button("手动查询 / 导入并继续处理")
                        gr.Markdown(
                            "**计费说明**：Google 显示按所选分辨率的图像输出基础估价（Batch 半价）；OpenAI "
                            "`quality=auto` 无固定张价，显示实际输出 tokens 单价，响应有 usage 后再估算。"
                            "累计从本次进程启动起算，包含发送尝试的估价，**不是供应商最终账单**。"
                            "普通 API Key 无法读取官方余额；这里不显示猜测的余额。"
                        )
                task_submit_btn.click(
                    fn=lambda *args: task_submit_ui(*args, runtime=task_runtime),
                    inputs=[
                        task_mode, task_model, task_prompt, task_uploads, task_size, task_aspect,
                        task_nano_task, task_nano_background, task_nano_thinking, task_nano_search,
                        api_key, openai_api_key, task_host_model,
                    ],
                    outputs=[task_textbox, task_cost_total, task_status],
                )
                task_resume_btn.click(
                    fn=lambda google_key, openai_key: task_resume_ui(google_key, openai_key, task_runtime),
                    inputs=[api_key, openai_api_key],
                    outputs=[task_textbox, task_cost_total, task_status], queue=False,
                )
                task_manual_btn.click(
                    fn=lambda provider, mode, remote_id, model, google_key, openai_key: task_manual_query_ui(
                        provider, mode, remote_id, model, google_key, openai_key, task_runtime,
                    ),
                    inputs=[task_manual_provider, task_manual_mode, task_manual_id, task_manual_model, api_key, openai_api_key],
                    outputs=[task_textbox, task_cost_total, task_status], queue=False,
                )
                gr.on(
                    triggers=[task_mode.change, task_model.change, task_size.change],
                    fn=task_preview_ui, inputs=[task_mode, task_model, task_size],
                    outputs=[task_cost_preview], queue=False, show_progress="hidden",
                )
                task_model.change(
                    fn=lambda model: gr.update(visible=model == NANO_BANANA_3_MODEL),
                    inputs=[task_model], outputs=[task_nano_group], queue=False, show_progress="hidden",
                )
                task_timer = gr.Timer(2)
                task_timer.tick(
                    fn=lambda: (task_runtime.task_text(), get_ledger().summary(),
                                task_runtime.startup_text() if task_runtime.store.pending() else "",
                                get_ledger().summary()),
                    outputs=[task_textbox, task_cost_total, task_startup_banner, global_cost_display],
                    queue=False, show_progress="hidden",
                )

            load_optional_plugins("plugins")

        return demo
