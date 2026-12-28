"""Per-request console diagnostics. Never dump raw HTTP bodies or headers."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from contextvars import ContextVar
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path
from uuid import uuid4

from PIL import Image

_current = ContextVar('generation_trace', default=None)
_lock = threading.Lock()
_credentials = re.compile(r'(?i)(?:bearer\s+|(?:key|api[_-]?key|access_token|authorization)\s*[:=]\s*)[^\s&,]+|(?:sk-|AIza)[\w-]{12,}')


def exception_message(exc):
    """Timeout objects often stringify to '', so retain a useful type."""
    text = str(exc).strip()
    if text:
        return text[:600]
    name = type(exc).__name__
    if isinstance(exc, TimeoutError) or name.lower().endswith("timeout"):
        return f"网络请求超时（{name}）"
    return f"{name}（无错误文本）"


def _safe(value):
    if isinstance(value, dict):
        return {key: _safe(item) for key, item in value.items()
                if str(key).lower().replace('_', '') not in {
                    'data', 'b64json', 'thoughtsignature', 'authorization', 'apikey', 'accesstoken', 'headers',
                }}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, str):
        return re.sub(r'[A-Za-z0-9+/=_-]{256,}', '[BINARY OMITTED]', value)
    return value


def _task_line(trace, kind, info):
    """One line per milestone, with a stable task ID across polling attempts."""
    prefix = (f"{info['time'][11:19]}  #{trace['task_id'][:8]}  {trace['provider']:<6} "
              f"{trace['mode']:<10} [{kind}]")
    attempt = trace['attempt']
    if kind == 'SEND':
        detail = f"提交 {trace['model']}" + (f" · {info['batch_size']} 项" if 'batch_size' in info else '')
    elif kind == 'TASK_ID':
        detail = f"远端 ID {info['remote_id']}"
    elif kind == 'POLL_START':
        if not trace['first']:
            return None
        detail = f"第 {attempt} 次查询"
        if not trace.get('submitted'):
            detail += f" · {trace['model']} · {info.get('remote_id')}"
    elif kind == 'RECV':
        trace['stats'] = info.get('stats') or info.get('counts') or {}
        return None
    elif kind == 'POLL':
        status = info.get('status')
        label = {'completed': '完成', 'failed': '失败', 'partial': '部分完成', 'cancelled': '已停止',
                 'expired': '已过期', 'incomplete': '未完成', 'unknown': '状态未知'}.get(status)
        detail = f"第 {attempt} 次 · {label or info.get('remote_status') or status}"
        stats = trace.get('stats') or {}
        total = stats.get('requestCount', stats.get('total'))
        if total is not None and not label:
            detail += f" · 成功 {stats.get('successfulRequestCount', stats.get('completed', 0))}/{total}"
            detail += f" · 失败 {stats.get('failedRequestCount', stats.get('failed', 0))}"
        if label:
            detail += f" · {info.get('image_count', 0)} 张"
            if info.get('error'):
                detail += ' · ' + str(info['error'])
        detail += f" · 本轮 {info['elapsed_s']:.1f}s"
    elif kind == 'IMAGE':
        if info.get('resolution'):
            detail = f"{info['file']} · {info['resolution']} · {info.get('original_mib')} MiB"
        elif info.get('warning'):
            detail = f"{info['file']} · {info.get('recovery')} · {info.get('reason')}"
        elif info.get('baseline') or info.get('saved'):
            return None
        else:
            detail = f"{info.get('file', '')} · {info.get('detected_format', '未知格式')}"
    elif kind == 'DOWNLOAD':
        detail = f"下载 {info.get('file_kind') or '结果'} · {info.get('stage')}"
        if 'bytes' in info:
            detail += f" · {info['bytes'] / 1048576:.2f} MiB"
    elif kind == 'FINALIZE':
        detail = '正在核对并保存结果'
    else:
        detail = ' · '.join(str(v) for v in (info.get('phase'), info.get('exception'),
                           info.get('message') or info.get('error')) if v)
        if kind == 'POLL_WAIT_KEY':
            detail += f" · {info.get('remote_id') or '尚无远端 ID'}"
    if info.get('next_delay_s') is not None:
        detail += f" · {info['next_delay_s']:g}s 后再查"
    return f'{prefix}  {detail}'


def event(kind, **fields):
    trace = _current.get()
    if trace is None:
        return
    try:
        trace['phase'] = kind
        info = {'time': datetime.now().astimezone().isoformat(timespec='milliseconds'),
                'elapsed_s': round(time.monotonic() - trace['start'], 3), **fields}
        task = trace.get('task_id')
        compact = task and os.getenv('BANANA_TASK_LOG', '').lower() != 'json'
        if kind == 'RESUME' and os.getenv('BANANA_TASK_LOG', '').lower() != 'json':
            line = f"{info['time'][11:19]}  [RESUME] 恢复 {info['resumed']} 项 · 隔离 {info['quarantined']} 项"
        elif compact:
            line = _task_line(trace, kind, info)
            if line is None:
                return
        else:
            if task:
                info.update(task_id=task[:8], mode=trace['mode'], attempt=trace['attempt'])
            line = f"[{kind}] {trace['provider']} {trace['id']} {trace['model']} " + json.dumps(
                _safe(info), ensure_ascii=False, default=lambda value: f'<{type(value).__name__}>')
        for secret in trace['secrets']:
            if secret:
                line = line.replace(secret, '[REDACTED]')
        line = _credentials.sub('[REDACTED]', line)
        if compact:
            line = re.sub(r'[\x00-\x1f\x7f-\x9f\u2028\u2029]+', ' ', line)
            if kind != 'TASK_ID':
                line = _safe(line)
            if len(line) > 320 and kind != 'TASK_ID':
                line = line[:319] + '…'
        with _lock:
            print(line, flush=True)
    except Exception:
        # Diagnostics must not turn a successful paid request into a failure.
        pass


def image_reporter(filename, model):
    # Retain only the correlation ID for callbacks, never the request or its keys.
    parent = _current.get() or {}
    identity = {'id': parent.get('id', uuid4().hex[:10]), 'model': model,
                'provider': parent.get('provider', 'local'), 'start': parent.get('start', time.monotonic()),
                 'secrets': (), 'task_id': parent.get('task_id'), 'mode': parent.get('mode'),
                 'attempt': parent.get('attempt')}

    def report(**fields):
        token = _current.set(identity.copy())
        try:
            event('IMAGE', file=filename, **fields)
        finally:
            _current.reset(token)
    return report


@contextmanager
def operation_trace(provider, model, *secrets, task_id=None, mode='', attempt=1, first=True, submitted=False):
    """Correlation context for background/batch operations outside traced()."""
    trace = {'id': uuid4().hex[:10], 'model': str(model), 'provider': str(provider),
             'start': time.monotonic(), 'phase': 'prepare', 'task_id': task_id, 'mode': mode,
             'attempt': attempt, 'first': first, 'submitted': submitted,
             'secrets': [str(secret or '').strip() for secret in secrets]}
    token = _current.set(trace)
    try:
        yield trace['id']
    except Exception as exc:
        even = getattr(exc, 'response', None)
        event('ERROR', phase=trace['phase'], exception=type(exc).__name__,
              status=getattr(even, 'status_code', None), message=exception_message(exc))
        raise
    finally:
        _current.reset(token)


def _output(path):
    item = {'file': Path(path).name}
    try:
        item['bytes'] = Path(path).stat().st_size
        if Path(path).suffix.lower() == '.png':
            with Image.open(path) as image:
                item.update(width=image.width, height=image.height, format=image.format)
    except (OSError, ValueError, Image.DecompressionBombError):
        pass
    return item


def traced(provider):
    def decorate(fn):
        @wraps(fn)
        def call(api_key, params, history_messages, user_images, **kwargs):
            keys = [os.getenv(name, '') for name in ('OPENAI_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY', 'GOOGLE_CLOUD_API_KEY')]
            trace = {'id': uuid4().hex[:10], 'model': params.model_name, 'provider': provider,
                     'start': time.monotonic(), 'phase': 'prepare', 'secrets': [str(api_key or '').strip(), *keys]}
            token = _current.set(trace)
            try:
                result = fn(api_key, params, history_messages, user_images, **kwargs)
                event('SAVED', images=[_output(path) for path in result[1]])
                return result
            except Exception as exc:
                cause = exc.__cause__ or exc.__context__ or exc
                event('ERROR', phase=trace['phase'], exception=type(cause).__name__,
                      status=getattr(cause, 'code', None), message=exception_message(exc))
                raise
            finally:
                _current.reset(token)
        return call
    return decorate
