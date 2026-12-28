"""Decode saved groups independently. Never include offending values in warnings."""
from __future__ import annotations

import math
import os
import re
from typing import Any

from .params import GenerationParams


def _private(name: str) -> bool:
    key = re.sub('[^a-z0-9]', '', name.lower())
    return key in {'key', 'auth', 'serviceaccount', 'serviceaccountjson'} or key.endswith((
        'apikey', 'googlekey', 'geminikey', 'openaikey', 'privatekey', 'token', 'secret', 'password',
        'authorization', 'credentials', 'credential', 'cookie', 'headers'))


def sanitized(record: Any) -> Any:
    """Strip credential fields recursively, including aliases in legacy extras."""
    secrets = {os.environ.get(k) for k in ('OPENAI_API_KEY', 'GOOGLE_CLOUD_API_KEY',
                                          'GOOGLE_API_KEY', 'GEMINI_API_KEY')}

    def collect(value, private=False):
        if isinstance(value, dict):
            for key, child in value.items():
                collect(child, private or _private(key))
        elif isinstance(value, list):
            for child in value:
                collect(child, private)
        elif private and isinstance(value, str):
            secrets.add(value)

    def scrub(value):
        if isinstance(value, dict):
            return {k: scrub(v) for k, v in value.items() if not _private(k)}
        if isinstance(value, list):
            return [scrub(v) for v in value]
        if isinstance(value, str):
            for secret in secrets:
                if secret and (len(secret) >= 4 or value == secret):
                    value = value.replace(secret, '[REDACTED]')
            return re.sub(r'(?i)Bearer\s+[^\s,]+|sk-[\w-]{12,}|AIza[\w-]{20,}|'
                          r'(?:api[_-]?key|token|key)=[^&\s]+', '[REDACTED]', value)
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value

    collect(record)
    return scrub(record)


def decode_params(data: Any, path: str) -> GenerationParams:
    if not isinstance(data, dict):
        raise ValueError(f'{path} 应为对象')
    try:
        params = GenerationParams.from_dict(data)
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        for name in GenerationParams.__dataclass_fields__:
            if name in data:
                try:
                    GenerationParams.from_dict({name: data[name], 'model_name': data.get('model_name', '')})
                except (ValueError, TypeError, AttributeError, OverflowError):
                    path += '.' + name
                    break
        raise ValueError(f'{path} 无法解析 ({type(exc).__name__})') from None
    if params.model_name.startswith('gpt-image-'):
        try:
            int(params.extra.get('openai_n') or 1)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f'{path}.extra.openai_n 应为整数') from None
    for name in ('temperature', 'top_p'):
        if not math.isfinite(getattr(params, name)):
            raise ValueError(f'{path}.{name} 必须是有限数值')
    return params


def _paths(data, field):
    values = data.get(field, [])
    if not isinstance(values, list) or not all(isinstance(v, str) and '\0' not in v for v in values):
        raise ValueError(f'{field} 应为路径数组')


def validate_group(group: dict) -> None:
    for field in ('prompt', 'status'):
        if not isinstance(group.get(field), str) or not group[field].strip():
            raise ValueError(f'{field} 缺失或无效')
    for field in ('done_count', 'total_count', 'result_count'):
        if type(group.get(field)) is not int or group[field] < 0:
            raise ValueError(f'{field} 应为非负整数')
    if not group['items'] or len(group['items']) != group['total_count']:
        raise ValueError('items 为空或与 total_count 不符')
    if 'base_params' not in group:
        raise ValueError('缺少 base_params')
    _paths(group, 'ref_images')
    _paths(group, 'batch_result_images')
    if group.get('batch_job_id') and not isinstance(group['batch_job_id'], str):
        raise ValueError('batch_job_id 应为字符串')
    try:
        int(group.get('batch_poll_attempts') or 0)
        if not math.isfinite(float(group.get('batch_next_check_at') or 0)):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise ValueError('Batch 查询次数或时间无效') from None
    for n, item in enumerate(group['items']):
        if not isinstance(item.get('status'), str) or type(item.get('index')) is not int:
            raise ValueError(f'items[{n}] 状态或序号无效')
        if not isinstance(item.get('error', ''), str):
            raise ValueError(f'items[{n}].error 应为字符串')
        _paths(item, 'images')
