"""Synchronous image adapters. Credentials never enter GenerationParams."""
from __future__ import annotations

import base64
import io
import ipaddress
import json
from pathlib import Path
from urllib.parse import quote, urlsplit
from uuid import uuid4

import httpx
from PIL import Image

from .config import (GEMINI_IMAGE_MODELS, NANO_BANANA_2_LITE_MODEL,
                     NANO_BANANA_3_ASPECT_AUTO, NANO_BANANA_3_MODEL)
from .costing import get_ledger
from .nano_banana_3 import build_nano_banana_config
from .openai_images import (_reference_files, _request_prompt, is_openai_image_model,
                            openai_image_size, openai_request_options, validate_openai_mask)
from .params import GenerationParams, allowed_sizes_for_model, aspect_key
from .params import parse_explicit_aspect_ratio, save_last_params
from .png_metadata import save_generated_image
from .service_settings import PinnedTransport, validate_url

_MIB = 1024 * 1024


def _ratio(params):
    if params.aspect_ratio == NANO_BANANA_3_ASPECT_AUTO:
        return 'auto'
    return aspect_key(params.aspect_ratio)


def _grsai_options(model, params, options):
    ratio = _ratio(params)
    if not options:
        if params.image_size not in ('1K', '2K', '4K'):
            raise ValueError('Grsai Nano Banana 仅支持 1K、2K、4K。')
        if params.nano_banana_background != 'AUTO' or params.nano_banana_thinking != 'MINIMAL':
            raise ValueError('Grsai 不支持指定背景或思考等级，请选 AUTO 和 MINIMAL。')
        ratios = {'auto', '1:1', '16:9', '9:16', '4:3', '3:4', '3:2', '2:3', '5:4', '4:5', '21:9'}
        if model in ('nano-banana-2', 'nano-banana-2.1', 'nano-banana-3'):
            ratios.update(('1:4', '4:1', '1:8', '8:1'))
        if ratio not in ratios:
            raise ValueError('该 Grsai 模型不支持所选比例。')
        return {'aspectRatio': ratio, 'imageSize': params.image_size}
    if options['n'] != 1 or options['output_format'] != 'png' or params.extra.get('openai_mask_path'):
        raise ValueError('Grsai GPT Image 仅支持单张 PNG，不支持蒙版。')
    if options['background'] == 'opaque':
        raise ValueError('Grsai GPT Image 背景仅支持 auto 或 transparent。')
    if model in ('gpt-image-2', 'gpt-image-2.5') and options['quality'] != 'auto':
        raise ValueError('此 Grsai 模型质量仅支持 auto。')
    if model == 'gpt-image-2-vip' and options['quality'] in ('max', 'xhigh'):
        raise ValueError('Grsai VIP 质量最高为 high。')
    if model in ('gpt-image-2', 'gpt-image-2.5', 'gpt-image-2.6'):
        if params.image_size != '1K':
            raise ValueError('此 Grsai 模型仅支持 1K，请选择 VIP、flare 或 sunburst。')
    else:
        ratio = openai_image_size(params.aspect_ratio, params.image_size)
    payload = {'aspectRatio': ratio, 'quality': options['quality'], 'outputFormat': 'png'}
    if options['background'] == 'transparent':
        payload['background'] = 'transparent'
    return payload


def validate_custom(profile, params, refs, history=None):
    refs = refs or []
    provider, protocol = profile.get('provider'), profile.get('protocol')
    google = provider == 'Google'
    if provider not in ('Google', 'OpenAI') or protocol not in ('compatible', 'grsai'):
        raise ValueError('未知的自定义服务或协议。')
    if profile.get('local_model') != params.model_name or not (
        params.model_name in GEMINI_IMAGE_MODELS if google else is_openai_image_model(params.model_name)
    ):
        raise ValueError('自定义服务与当前 Studio 模型不匹配。')
    if not profile.get('model') or profile['model'] in ('.', '..') or not profile.get('api_key'):
        raise ValueError('请填写远端模型与 API Key。')
    validate_url(profile['base_url'])
    if params.nano_banana_task != 'GENERATE':
        raise ValueError('自定义服务仅支持 GENERATE 生图任务。')
    if params.model_name != NANO_BANANA_3_MODEL and (
        params.nano_banana_background != 'AUTO' or params.nano_banana_thinking != 'MINIMAL'
        or params.nano_banana_search_images
    ):
        raise ValueError('仅 Nano Banana 3 支持设置第三代背景、思考等级和图片搜索。')
    if params.image_size not in allowed_sizes_for_model(params.model_name):
        raise ValueError('自定义服务不支持该尺寸或 Vertex 自定义像素尺寸。')
    parse_explicit_aspect_ratio(params.aspect_ratio, params.model_name)
    if protocol == 'grsai' or not google:
        defaults = GenerationParams(model_name=params.model_name).normalize()
        if any(getattr(params, k) != getattr(defaults, k) for k in ('temperature', 'top_p', 'top_k', 'max_output_tokens')):
            raise ValueError('此协议不支持采样参数或 token 上限，请恢复默认值。')
        if params.enable_search or params.nano_banana_search_images:
            raise ValueError('此协议不支持搜索。')
        _request_prompt(params, history or [])
        _reference_files(history or [], refs)
    options = openai_request_options(params)
    if params.extra.get('openai_compression') not in (None, '') and options['output_format'] == 'png':
        raise ValueError('PNG 不支持自定义压缩率。')
    if params.extra.get('openai_mask_target') and not params.extra.get('openai_mask_path'):
        raise ValueError('请提供蒙版图片。')
    if google:
        if options != {'quality': 'auto', 'n': 1, 'output_format': 'png', 'background': 'auto'} or params.extra.get('openai_mask_path'):
            raise ValueError('Google 不支持 GPT Image 专用选项。')
        options = None
    else:
        openai_image_size(params.aspect_ratio, params.image_size)
        validate_openai_mask(params, refs)
    if protocol == 'grsai':
        _grsai_options(profile['model'], params, options)


def _png(path):
    # Re-encode pixels only. Never upload local filenames or embedded metadata.
    buffer = io.BytesIO()
    try:
        with Image.open(path) as source:
            image = source.convert('RGBA' if 'A' in source.getbands() or 'transparency' in source.info else 'RGB')
            image.info.clear()
            image.save(buffer, 'PNG')
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ValueError('请检查参考图或蒙版是否为可读取的位图。') from None
    if buffer.tell() >= 50 * _MIB:
        raise ValueError('每张参考图必须小于 50 MB。')
    return buffer.getvalue()


def _encoded(path):
    return base64.b64encode(_png(path)).decode('ascii')


def _gemini(params, refs, history):
    contents = []
    for turn in [*history, {'role': 'user', 'text': params.prompt, 'images': refs}]:
        parts = [{'text': turn['text']}] if turn.get('text') else []
        images = turn.get('images') or []
        if turn.get('nano_banana_task') == 'MASK_EDIT':
            images = images[:1] + images[2:]
        parts.extend({'inlineData': {'mimeType': 'image/png', 'data': _encoded(p)}} for p in images)
        if parts:
            contents.append({'role': 'user' if turn.get('role') == 'user' else 'model', 'parts': parts})
    config = {'responseModalities': ['TEXT', 'IMAGE'], 'temperature': params.temperature,
              'topP': params.top_p, 'topK': params.top_k, 'maxOutputTokens': params.max_output_tokens}
    body = {'contents': contents, 'generationConfig': config}
    if params.system_instruction.strip():
        body['systemInstruction'] = {'parts': [{'text': params.system_instruction}]}
    if params.model_name == NANO_BANANA_3_MODEL:
        extra = build_nano_banana_config(params, api_version='v1beta').http_options.extra_body
        config.update(extra['generationConfig'])
        if 'tools' in extra:
            body['tools'] = extra['tools']
    else:
        size = '1024px' if params.model_name == NANO_BANANA_2_LITE_MODEL else params.image_size
        config['imageConfig'] = {} if params.model_name == 'gemini-2.5-flash-image' else {'imageSize': size}
        if _ratio(params) != 'auto':
            config['imageConfig']['aspectRatio'] = _ratio(params)
        if params.enable_search:
            body['tools'] = [{'googleSearch': {}}]
    return body


def _request(profile, params, refs, history):
    model, key = profile['model'], profile['api_key']
    if profile['protocol'] == 'compatible' and profile['provider'] == 'Google':
        endpoint = f'/v1beta/models/{quote(model, safe="")}:generateContent'
        return endpoint, {'x-goog-api-key': key}, {'json': _gemini(params, refs, history)}
    headers = {'Authorization': f'Bearer {key}'}
    paths = _reference_files(history, refs)
    prompt = _request_prompt(params, history) if history or params.system_instruction or not params.prompt else params.prompt
    payload = {'model': model, 'prompt': prompt}
    options = openai_request_options(params) if profile['provider'] == 'OpenAI' else None
    if profile['protocol'] == 'grsai':
        payload.update(replyType='json', images=[_encoded(p) for p in paths], **_grsai_options(model, params, options))
        return '/v1/api/generate', headers, {'json': payload}
    payload.update(size=openai_image_size(params.aspect_ratio, params.image_size), **options)
    if not paths:
        return '/v1/images/generations', headers, {'json': payload}
    mask, target = validate_openai_mask(params, refs)
    if target:
        paths = [target] + [path for path in paths if path != target]
    files = [('image[]', (f'reference_{i}.png', _png(path), 'image/png')) for i, path in enumerate(paths)]
    if mask:
        files.append(('mask', ('mask.png', _png(mask), 'image/png')))
    return '/v1/images/edits', headers, {'data': payload, 'files': files}


def _fetch(method, url, limit, **kwargs):
    # Use a fresh cookie jar and transport for each URL, including same-host downloads.
    with httpx.Client(transport=PinnedTransport(), follow_redirects=False, trust_env=False,
                      timeout=httpx.Timeout(600, connect=15)) as client:
        with client.stream(method, validate_url(url), **kwargs) as response:
            if not response.is_success:
                raise RuntimeError(f'自定义服务请求失败（HTTP {response.status_code}）。')
            data = bytearray()
            for chunk in response.iter_bytes():
                if len(data) + len(chunk) > limit:
                    raise RuntimeError('自定义服务响应超过大小限制。')
                data.extend(chunk)
            return bytes(data)


def _download(profile, url, limit):
    # A configured loopback gateway is trusted only on its own origin.
    target = urlsplit(validate_url(url))
    try:
        local = ipaddress.ip_address(target.hostname).is_loopback
    except ValueError:
        local = target.hostname == 'localhost'
    root = urlsplit(profile['base_url'])
    if local and (root.scheme, root.netloc) != (target.scheme, target.netloc):
        raise ValueError
    return _fetch('GET', url, limit)


def _results(profile, body):
    text, images = [], []
    if body.get('error'):
        raise RuntimeError('自定义服务返回错误。')
    grsai = profile['protocol'] == 'grsai'
    if grsai or profile['provider'] == 'OpenAI':
        if grsai and body.get('status') != 'succeeded':
            raise RuntimeError('Grsai 未返回成功结果，请检查任务状态，避免重复计费。')
        results = body['results' if grsai else 'data']
        if not isinstance(results, list) or len(results) > 10:
            raise ValueError
        remaining = 128 * _MIB
        for item in results:
            if not grsai and item.get('b64_json'):
                data = base64.b64decode(item['b64_json'], validate=True)
            else:
                data = _download(profile, item['url'], remaining)
            images.append(data)
            remaining -= len(data)
    else:
        for candidate in body['candidates']:
            for part in candidate.get('content', {}).get('parts', []):
                if part.get('thought'):
                    continue
                if part.get('text'):
                    text.append(part['text'])
                inline = part.get('inlineData') or part.get('inline_data')
                if inline:
                    images.append(base64.b64decode(inline['data'], validate=True))
    if not images:
        raise RuntimeError('自定义服务未返回图片。')
    return '\n'.join(text).replace(profile['api_key'], '[REDACTED]'), images


def generate_custom(profile, params, refs, history=None):
    refs = refs or []
    validate_custom(profile, params, refs, history)
    endpoint, headers, kwargs = _request(profile, params, refs, history or [])
    url = profile['base_url'].rstrip('/') + endpoint
    save_last_params(params)
    get_ledger().charge(provider=profile['provider'], model=profile['model'], mode='standard',
                        amount=None, basis='自定义服务，待核算')
    try:
        body = json.loads(_fetch('POST', url, 192 * _MIB, headers=headers, **kwargs))
        text, images = _results(profile, body)
    except (httpx.HTTPError, httpx.InvalidURL, OSError, UnicodeError):
        raise RuntimeError('自定义服务通信异常，请先核对远端任务状态，避免重复计费。') from None
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise RuntimeError('自定义服务返回的图片数据或下载地址无效。') from None
    paths = []
    for data in images:
        try:
            path = save_generated_image(data, Path('outputs') / f'custom_{uuid4().hex}.png', params,
                                        api='custom', response_mime=None,
                                        requested_mime='image/' + (params.extra.get('openai_format') or 'png'))
        except (OSError, ValueError, Image.DecompressionBombError):
            raise RuntimeError('自定义服务图片无效或保存失败。') from None
        paths.append(str(path))
    return text or f'已生成 {len(paths)} 张图片。', paths
