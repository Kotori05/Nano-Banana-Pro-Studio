from __future__ import annotations

import mimetypes
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image

from .config import NANO_BANANA_3_MODEL
from .params import GenerationParams, params_to_webui_text


def save_as_jpg_under_1mb(src_path: str, dst_path: str, max_bytes: int = 1024 * 1024) -> None:
    image = Image.open(src_path).convert("RGB")
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    quality = 92
    width, height = image.size
    while True:
        image.save(dst_path, format="JPEG", quality=quality, optimize=True)
        if os.path.getsize(dst_path) <= max_bytes:
            return
        quality -= 8
        if quality >= 40:
            continue
        new_w = max(256, int(width * 0.85))
        new_h = max(256, int(height * 0.85))
        if new_w == width and new_h == height:
            image.save(dst_path, format="JPEG", quality=40, optimize=True)
            return
        image = image.resize((new_w, new_h))
        width, height = image.size
        quality = 88


def ensure_export_session_dir(out_dir: str = "exports", base_name: str = "chat_session") -> str:
    Path(out_dir).mkdir(exist_ok=True)
    sid = f"{base_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    session_dir = Path(out_dir) / sid
    (session_dir / "images").mkdir(parents=True, exist_ok=True)
    md_path = session_dir / "chat.md"
    if not md_path.exists():
        md_path.write_text(
            f"# Chat Log\n\n- Session: {sid}\n- Created: {datetime.now().isoformat(timespec='seconds')}\n",
            encoding="utf-8",
        )
    return str(session_dir)


def append_md(md_path: str | Path, text: str) -> None:
    with open(md_path, "a", encoding="utf-8") as handle:
        handle.write(text if text.endswith("\n") else text + "\n")


def _media_name(src: str, stem: str, preserve_raster: bool) -> str:
    suffix = Path(src).suffix.lower()
    mime, _ = mimetypes.guess_type(src)
    if preserve_raster or suffix == ".svg" or (mime or "").startswith("video/"):
        return stem + suffix
    return stem + ".jpg"


def _export_media(src: str, dest_dir: Path, stem: str, *, preserve_raster: bool = False) -> str:
    name = _media_name(src, stem, preserve_raster)
    if preserve_raster or not name.endswith(".jpg"):
        shutil.copyfile(src, dest_dir / name)
    else:
        save_as_jpg_under_1mb(src, str(dest_dir / name))
    return f"images/{name}"


def _markdown_media(rel: str) -> str:
    mime, _ = mimetypes.guess_type(rel)
    if (mime or "").startswith("image/") and Path(rel).suffix.lower() != ".svg":
        return f"![]({rel})"
    return f"[{Path(rel).name}]({rel})"


def _turn_tail(md_path: Path, marker: str, block: list[str], variable: dict[int, str]) -> tuple[bool, bytes]:
    """Return a completed match or a verified incomplete suffix, including pre-footer logs."""
    # Bound I/O by one serialized turn, including the parameter JSON and all links.
    size = sum(len(part.encode()) + part.count("\n") + 2 for part in block)
    window = max(65536, size + 16384)  # allow for links to now-missing sources
    with md_path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        handle.seek(max(0, handle.tell() - window))
        tail = handle.read(window)
    for nl in (b"\n", b"\r\n"):
        header = nl.join((b"", b"---", b"", marker.encode()))
        start = tail.find(header + nl * 2 + b"## Turn @ ")
        if start < 0:
            start = tail.rfind(header)
        if start < 0:
            continue
        suffix = tail[start:]
        # A committed job stays logged even if its source attachments disappear.
        if (suffix.endswith(nl + block[-1].strip().encode() + nl)
                and suffix.startswith(header + nl * 2 + b"## Turn @ ")
                and nl + b"### Assistant" + nl in suffix):
            return True, b""
        # Only generated timestamps and file stems may differ across restarts.
        # Keep user-authored text literal, even if it contains marker-like lines.
        pos = 0
        for i, part in enumerate(block):
            chunk = (b"" if i == 0 else nl) + part.encode().replace(b"\n", nl)
            actual = suffix[pos:pos + len(chunk)]
            if i in variable:
                token = variable[i].encode()
                offset = chunk.index(token)
                old = actual[offset:offset + len(token)]
                # A crash can split a generated field at any byte. Match only
                # decimal timestamp digits or the random hex part of a stem.
                candidate = old + token[len(old):]
                pattern = (rb"\d{6}_[0-9a-f]{6}_" + token[-1:] if b"_" in token else
                           rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
                if re.fullmatch(pattern, candidate):
                    chunk = chunk.replace(token, candidate)
            if not chunk.startswith(actual):
                break
            pos += len(chunk)
            if pos > len(suffix):
                if i == len(block) - 1 and not actual:  # complete legacy turn
                    return True, b""
                return False, suffix
            if i == len(block) - 2 and suffix.startswith(nl + b"---" + nl, pos):
                return True, b""  # legacy turn followed by another turn
        else:
            return True, b""
    return False, b""


def log_turn_to_md(
    session_dir: str,
    user_text: str,
    user_image_paths: list[str],
    assistant_text: str,
    assistant_image_paths: list[str],
    params: GenerationParams | None = None,
    *,
    job_id: str | None = None,
    check_existing: bool = True,
) -> str:
    if not session_dir:
        session_dir = ensure_export_session_dir()
    images_dir = Path(session_dir) / "images"
    md_path = Path(session_dir) / "chat.md"
    job_marker = f"<!-- job:{job_id} -->" if job_id else ""
    preserve_raster = params is not None and params.model_name == NANO_BANANA_3_MODEL
    timestamp = datetime.now().isoformat(timespec="seconds")
    block = ["\n---\n"]
    if job_marker:
        block.append(f"{job_marker}\n")
    variable = {len(block): timestamp}
    block.extend([f"## Turn @ {timestamp}\n", "### User\n"])
    media = []

    def add_media(paths: list[str], prefix: str) -> None:
        for src in paths or []:
            if not src or not os.path.exists(src):
                continue
            stem = f"{datetime.now().strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}_{prefix}"
            media.append((src, stem))
            variable[len(block)] = stem
            rel = "images/" + _media_name(src, stem, preserve_raster)
            block.append(f"\n{_markdown_media(rel)}\n")

    if user_text:
        block.append(user_text.strip() + "\n")
    add_media(user_image_paths, "u")
    block.append("\n### Assistant\n")
    if assistant_text:
        block.append(assistant_text.strip() + "\n")
    if params:
        block.append("\n```text\n" + params_to_webui_text(params) + "\n```\n")
    add_media(assistant_image_paths, "a")
    partial = b""
    if job_marker:
        block.append(f"<!-- job-complete:{job_id} -->\n")
        if check_existing and md_path.is_file():
            complete, partial = _turn_tail(md_path, job_marker, block, variable)
            if complete:
                return session_dir
    for src, stem in media:
        _export_media(src, images_dir, stem, preserve_raster=preserve_raster)
    text = "\n".join(block)
    if partial:
        with md_path.open("r+b") as handle:
            handle.seek(-len(partial), os.SEEK_END)
            if handle.read() != partial:
                raise OSError("Markdown changed during turn recovery")
            handle.seek(-len(partial), os.SEEK_END)
            newline = "\r\n" if partial.startswith(b"\r\n") else "\n"
            handle.write(text.replace("\n", newline).encode())
    else:
        append_md(md_path, text)
    return session_dir


def export_chat_to_md(history: list[dict], out_base_name: str = "chat_export", out_dir: str = "exports") -> str:
    safe_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", (out_base_name or "chat_export").strip() or "chat_export")
    export_root = Path(out_dir) / safe_name
    images_dir = export_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    img_pat = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    used_map: dict[str, str] = {}
    img_counter = 0

    def convert_one(src: str) -> str:
        nonlocal img_counter
        src_norm = src.strip().strip('"').strip("'").replace("\\", "/")
        if src_norm in used_map:
            return used_map[src_norm]
        if not os.path.exists(src_norm):
            return src
        img_counter += 1
        rel = f"images/{img_counter}.jpg"
        save_as_jpg_under_1mb(src_norm, str(export_root / rel))
        used_map[src_norm] = rel
        return rel

    lines = [f"# Chat Export\n\n- Exported: {datetime.now().isoformat(timespec='seconds')}\n"]
    for msg in history or []:
        role = msg.get("role", "unknown")
        content = img_pat.sub(lambda m: m.group(0).replace(m.group(1), convert_one(m.group(1))), msg.get("content", ""))
        lines.append(f"\n## {role.capitalize()}\n")
        lines.append(content.strip() + "\n")
    md_path = export_root / f"{safe_name}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return str(md_path)


def log_queue_group_to_md(group: dict, out_dir: str = "exports", *, phase: str = "") -> str:
    """Create or update a queue group's canonical Markdown log (publish + completion).

    Repeat-draw groups log the prompt and base parameters once plus a compact
    seed/variation table instead of repeating full parameter blocks per item.
    """
    existing = str(group.get("md_dir") or "").strip()
    if existing and Path(existing).is_dir():
        session_dir = existing
        (Path(session_dir) / "images").mkdir(parents=True, exist_ok=True)
    else:
        session_dir = ensure_export_session_dir(out_dir, "queue_session")
        group["md_dir"] = session_dir
    session_path = Path(session_dir)
    images_dir = session_path / "images"
    md_path = session_path / "chat.md"
    params = group.get("base_params")
    queue_mode = group.get("queue_mode", "repeat")
    is_batch = bool(group.get("batch_job_id")) or str(group.get("status", "")).startswith("batch_")
    now = datetime.now().isoformat(timespec="seconds")
    summary = group.get("batch_summary") if isinstance(group.get("batch_summary"), dict) else {}
    processed = group.get("processed_count", group.get("done_count", 0))
    succeeded = group.get("succeeded_count")
    failed = group.get("failed_count")
    missing = group.get("missing_count")

    lines = [
        f"# Queue Group Log\n",
        f"- Session: {session_path.name}",
        f"- Group ID: {group.get('id')}",
        f"- Type: {'多提示词任务包' if queue_mode == 'prompts' else '单提示词重复抽卡'} ({queue_mode})",
        f"- Execution: {'服务端 Batch' if is_batch else '普通队列'}",
        f"- Status: {group.get('status')}" + (f" (phase: {phase})" if phase else ""),
        f"- Progress: {group.get('done_count', 0)}/{group.get('total_count', 0)} (图片 {group.get('result_count', 0)} 张)",
        f"- Created: {group.get('created_at') or now}",
        f"- Updated: {now}",
    ]
    if group.get("batch_job_id"):
        lines.append(f"- Batch Local Task ID: {group['batch_job_id']}")
    if group.get("batch_remote_status"):
        lines.append(f"- Batch Remote Status: {group['batch_remote_status']}")
    if succeeded is not None or failed is not None or missing is not None:
        lines.append(f"- Reconciliation: 已处理 {processed} / 成功 {succeeded or 0} / 失败 {failed or 0} / 缺失 {missing or 0} / 图片 {group.get('result_count', 0)}")
    if summary.get("cost_scope"):
        lines.append(f"- Cost Scope: {summary['cost_scope']}")
    if group.get("error_msg"):
        lines.append(f"- Error: {group['error_msg']}")

    ref_images = [p for p in (group.get("ref_images") or []) if p and Path(p).is_file()]
    if ref_images:
        lines.append("\n## Reference Images\n")
        for r_idx, src in enumerate(ref_images, 1):
            rel = _export_media(str(src), images_dir, f"ref_{r_idx:02}", preserve_raster=True)
            lines.append(_markdown_media(rel))

    lines.append("\n## Prompt\n")
    lines.append(str(group.get("prompt", "")).strip() or "（空提示词）")
    if isinstance(params, GenerationParams):
        lines.append("\n## Base Parameters\n```text\n" + params_to_webui_text(params) + "\n```")

    items = group.get("items", [])
    if queue_mode == "repeat":
        lines.append(f"\n## Seed / Variation Group (策略: {group.get('strategy', '默认')}, 共 {len(items)} 项)\n")
        for item in items:
            idx = item.get("index", 0) + 1
            item_params = item.get("params")
            extra = item_params.extra if isinstance(item_params, GenerationParams) else {}
            tags = []
            if "seed" in extra:
                tags.append(f"seed={extra['seed']}")
            if "modifier" in extra:
                tags.append(f"modifier={extra['modifier']}")
            if isinstance(item_params, GenerationParams) and isinstance(params, GenerationParams):
                if item_params.image_size != params.image_size:
                    tags.append(f"size={item_params.image_size}")
                if item_params.aspect_ratio != params.aspect_ratio:
                    tags.append(f"aspect={item_params.aspect_ratio}")
                if item_params.nano_banana_thinking != params.nano_banana_thinking:
                    tags.append(f"thinking={item_params.nano_banana_thinking}")
            detail = ", ".join(tags) if tags else "同基础参数"
            err_part = f" · Error: {item['error']}" if item.get("error") else ""
            lines.append(f"- #{idx} [{item.get('status', 'pending')}] {detail}{err_part}")
        exported_any = False
        img_lines: list[str] = []
        for item in items:
            idx = item.get("index", 0) + 1
            for img_i, image in enumerate(item.get("images", []), 1):
                if not Path(image).is_file():
                    continue
                exported_any = True
                rel = _export_media(str(image), images_dir, f"item_{idx:02}_{img_i:02}", preserve_raster=True)
                img_lines.append(f"- #{idx}: {_markdown_media(rel)}")
        if not exported_any:
            for b_i, image in enumerate(group.get("batch_result_images") or [], 1):
                if not Path(image).is_file():
                    continue
                exported_any = True
                rel = _export_media(str(image), images_dir, f"batch_{b_i:02}", preserve_raster=True)
                img_lines.append(f"- Batch #{b_i}: {_markdown_media(rel)}")
        if exported_any:
            lines.append("\n## Generated Outputs\n")
            lines.extend(img_lines)
    else:
        lines.append("\n## Items\n")
        exported_any = False
        for item in items:
            idx = item.get("index", 0) + 1
            lines.append(f"\n### Item {idx}: {item.get('status', 'pending')}")
            if item.get("error"):
                lines.append(f"Error: {item.get('error')}")
            item_params = item.get("params")
            if isinstance(item_params, GenerationParams):
                lines.append(f"\n{item_params.prompt.strip()}\n")
                lines.append(f"- Model: `{item_params.model_name}` · Size: `{item_params.image_size}` · Aspect: `{item_params.aspect_ratio}`"
                             + (f" · Thinking: `{item_params.nano_banana_thinking}`" if item_params.model_name == NANO_BANANA_3_MODEL else ""))
            for img_i, image in enumerate(item.get("images", []), 1):
                if not Path(image).is_file():
                    continue
                exported_any = True
                rel = _export_media(str(image), images_dir, f"item_{idx:02}_{img_i:02}", preserve_raster=True)
                lines.append(_markdown_media(rel))
        if not exported_any and group.get("batch_result_images"):
            lines.append("\n## Batch Outputs\n")
            for b_i, image in enumerate(group.get("batch_result_images") or [], 1):
                if not Path(image).is_file():
                    continue
                rel = _export_media(str(image), images_dir, f"batch_{b_i:02}", preserve_raster=True)
                lines.append(_markdown_media(rel))

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return session_dir
