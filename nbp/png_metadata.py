from __future__ import annotations

import io
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
from PIL.PngImagePlugin import PngInfo

from .diagnostics import event, image_reporter
from .params import GenerationParams, params_to_webui_text, parse_webui_text
from .png_integrity import validate_png_bytes, with_parameters

PNG_PARAMETERS_KEY = 'parameters'
MIB = 1024 * 1024


class InvalidImageDataError(ValueError):
    """Deterministic corruption or truncation in provider-returned image bytes."""


def detect_format(data: bytes) -> str:
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'PNG'
    if data.startswith(b'\xff\xd8\xff'):
        return 'JPEG'
    if data.startswith(b'RIFF') and data[8:12] == b'WEBP':
        return 'WEBP'
    return 'UNKNOWN'


_MAX_FINGERPRINT_BYTES = 64 * 1024 * 1024


def _params_with_ref_fingerprints(params: GenerationParams) -> GenerationParams:
    """Attach (size, sha256) fingerprints for existing input references before writing PNG metadata."""
    raw_refs = (params.extra or {}).get('user_images') or []
    if isinstance(raw_refs, str):
        raw_refs = [raw_refs]
    if not raw_refs:
        return params
    cloned = GenerationParams.from_dict(params.public_dict())
    existing_fps = cloned.extra.get('user_image_fingerprints')
    fps: dict[str, dict[str, Any]] = dict(existing_fps) if isinstance(existing_fps, dict) else {}
    for item in raw_refs:
        text = str(item or '').strip()
        if not text or text in fps:
            continue
        p = Path(text)
        try:
            if not p.is_file():
                continue
            size = p.stat().st_size
            if size <= 0 or size > _MAX_FINGERPRINT_BYTES:
                continue
            h = hashlib.sha256()
            with p.open('rb') as handle:
                for chunk in iter(lambda: handle.read(65536), b''):
                    h.update(chunk)
            fps[text] = {'size': size, 'sha256': h.hexdigest()}
        except OSError:
            continue
    if fps:
        cloned.extra['user_image_fingerprints'] = fps
    return cloned


def _publish(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.part', delete=False) as handle:
            temp = Path(handle.name)
            if handle.write(data) != len(data):
                raise OSError('Short image write')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _recover(path: Path, raw: bytes, reason: Exception, report) -> Path:
    # A failed initial write must never overwrite a pre-existing output.
    recovered = path.with_name(path.stem + '_original' + path.suffix)
    try:
        if detect_format(raw) == 'PNG':
            validate_png_bytes(raw)
        else:
            with Image.open(io.BytesIO(raw)) as original:
                original.load()
    except (OSError, ValueError, SyntaxError, MemoryError) as error:
        report(level='L6', warning=True, recovery='invalid_data', reason=type(error).__name__)
        raise InvalidImageDataError(f'图像原始字节损坏或截断，无法解码或恢复：{error}') from error
    try:
        recovered.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=recovered.parent, suffix='.part', delete=False) as handle:
            temp = Path(handle.name)
        try:
            with temp.open('wb') as handle:
                if handle.write(raw) != len(raw):
                    raise OSError('Short recovery write')
                handle.flush()
                os.fsync(handle.fileno())
            # Link only after close and never overwrite an earlier recovery.
            os.link(temp, recovered)
        finally:
            temp.unlink(missing_ok=True)
    except (OSError, ValueError, MemoryError) as error:
        report(level='L6', warning=True, recovery='failed', reason=type(error).__name__)
        raise OSError('L6：无法保存生成图片或恢复原始数据，请检查输出目录和磁盘空间。') from error
    report(level='L6', warning=True, recovery='original bytes', recovered_file=recovered.name, reason=type(reason).__name__)
    return recovered


def save_generated_image(data: bytes, path: str | Path, params: GenerationParams, *,
                         api: str, response_mime: str | None, requested_mime: str = 'image/png') -> Path:
    # Inspect the provider bytes before Pillow, the SDK or filename extensions can reinterpret them.
    detected = detect_format(data)
    suffix = {'JPEG': '.jpg', 'PNG': '.png', 'WEBP': '.webp'}.get(detected)
    if not suffix:
        event('IMAGE', api=api, requested_mime=requested_mime, response_mime=response_mime,
              detected_format=detected, original_bytes=len(data))
        raise UnidentifiedImageError('Unrecognized provider image header')
    path = Path(path).with_suffix(suffix)
    report = image_reporter(path.name, params.model_name)
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != detected:
                raise UnidentifiedImageError('Image header and decoder disagree')
            width, height = image.size
            mode = image.mode
            if detected == 'PNG':
                image.verify()
            else:
                image.load()
    except (OSError, ValueError, SyntaxError, MemoryError) as exc:
        report(api=api, requested_mime=requested_mime, response_mime=response_mime,
               detected_format=detected, original_bytes=len(data))
        return _recover(path, data, exc, report)
    report(api=api, requested_mime=requested_mime, response_mime=response_mime or 'UNKNOWN',
           detected_format=detected, original_bytes=len(data), original_mib=round(len(data) / MIB, 3),
           resolution=f'{width}x{height}', pixel_mode=mode,
           bit_depth=data[24] if detected == 'PNG' else None)
    try:
        if detected == 'PNG':
            text = params_to_webui_text(_params_with_ref_fingerprints(params)) if params.save_png_parameters else None
            baseline = with_parameters(data, text, pending=True)
        else:
            baseline = data
        _publish(path, baseline)
    except (OSError, ValueError, TypeError, MemoryError) as exc:
        return _recover(path, data, exc, report)
    if detected != 'PNG':
        report(saved='original', optimization='skipped')
        return path

    report(baseline='original IDAT', png_bytes=len(baseline), png_mib=round(len(baseline) / MIB, 3),
           optimization='pending')
    return path


def save_png_with_parameters(image: Any, path: str | Path, params: GenerationParams, enabled: bool = True) -> Path:
    """Compatibility entry point for plugins passing Pillow or SDK images."""
    from dataclasses import replace
    if isinstance(image, Image.Image):
        buffer = io.BytesIO()
        info = PngInfo()
        for key, value in getattr(image, 'text', {}).items():
            if key != PNG_PARAMETERS_KEY:
                info.add_text(key, value)
        if 'gamma' in image.info:
            info.add(b'gAMA', round(image.info['gamma'] * 100000).to_bytes(4, 'big'))
        options = {key: image.info[key] for key in ('dpi', 'exif', 'icc_profile', 'transparency') if key in image.info}
        if image.mode == 'P' and 'bits' in image.info:
            options['bits'] = image.info['bits']
        image.save(buffer, format='PNG', pnginfo=info, **options)
        data = buffer.getvalue()
    elif isinstance(image, bytes):
        data = image
    else:
        blob = getattr(image, 'inline_data', None) or image
        data = next((getattr(blob, name) for name in ('data', 'image_bytes', 'bytes')
                     if isinstance(getattr(blob, name, None), bytes)), None)
        if data is None:
            raise TypeError(f'Unsupported image object: {type(image)!r}')
    return save_generated_image(data, path, replace(params, save_png_parameters=enabled), api='local',
                                response_mime=getattr(image, 'mime_type', None), requested_mime='AUTO')


def read_png_parameters(path: str | Path) -> tuple[GenerationParams, str]:
    with Image.open(path) as image:
        raw = image.info.get(PNG_PARAMETERS_KEY) or getattr(image, 'text', {}).get(PNG_PARAMETERS_KEY)
    if not raw:
        raise ValueError('此 PNG 不包含生成参数。')
    return parse_webui_text(raw), raw
