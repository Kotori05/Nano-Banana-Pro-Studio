"""Per-provider custom services, read-only checks and current-user key storage."""
from __future__ import annotations

import ctypes
import ipaddress
import json
import os
import re
import secrets
import socket
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from .config import GEMINI_IMAGE_MODELS, OPENAI_IMAGE_MODELS
from .task_store import state_dir

_MODELS = {'Google': GEMINI_IMAGE_MODELS, 'OpenAI': OPENAI_IMAGE_MODELS}
_TTL = 300
_OFFICIAL = {'Google': ('https://generativelanguage.googleapis.com', 'GOOGLE_CLOUD_API_KEY.txt'),
             'OpenAI': ('https://api.openai.com', 'OPENAI_API_KEY.txt')}
_PERSIST = os.name == 'nt'
_BAD_URL = '服务地址无效。仅支持公网 HTTPS 或明确的本机回环地址。'
_BAD_CHECK = '请重新检测当前配置，检测结果已失效或配置已更改。'
_MAX_RESPONSE = 2 * 1024 * 1024
GRSAI_MODELS = {
    'Google': {'nano-banana', 'nano-banana-fast', 'nano-banana-2', 'nano-banana-2-cl',
               'nano-banana-2-2k-cl', 'nano-banana-2-4k-cl', 'nano-banana-2.1', 'nano-banana-pro',
               'nano-banana-pro-vt', 'nano-banana-pro-cl', 'nano-banana-pro-vip', 'nano-banana-pro-4k-vip',
               'nano-banana-3'},
    'OpenAI': {*OPENAI_IMAGE_MODELS, 'gpt-image-2-vip', 'gpt-image-2.5', 'gpt-image-2.6'},
}


def _public_ip(ip):
    if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_link_local:
        return False
    if ip.version == 4:
        return str(ip) != '168.63.129.16' and ip not in ipaddress.ip_network('192.0.0.0/24')
    return not (ip.is_site_local or ip.ipv4_mapped or ip.sixtofour or ip.teredo)


def _address(url: str) -> tuple[str, str]:
    """Return canonical URL and a vetted numeric destination for this connection."""
    if not isinstance(url, str) or re.search(r'[\x00-\x20\x7f\\#]', url):
        raise ValueError(_BAD_URL)
    try:
        parts = urlsplit(url)
        if (parts.scheme not in ('http', 'https') or not parts.hostname or
                '@' in parts.netloc or '%' in parts.netloc or parts.port == 0 or
                parts.netloc.endswith(':') or not parts.netloc.isascii()):
            raise ValueError
        host = parts.hostname
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        if literal is None and not re.fullmatch(r'[a-z0-9._-]+', host):
            raise ValueError
        if ':' in host and not re.fullmatch(r'\[' + re.escape(host) + r'\](?::[0-9]+)?', parts.netloc.lower()):
            raise ValueError
        if host == 'localhost' or (literal and literal.is_loopback):
            target = '127.0.0.1' if host == 'localhost' else host
        else:
            if parts.scheme != 'https':
                raise ValueError
            ips = [literal] if literal else [ipaddress.ip_address(info[4][0]) for info in
                socket.getaddrinfo(host, parts.port or 443, type=socket.SOCK_STREAM)]
            if not ips or not all(map(_public_ip, ips)):
                raise ValueError
            target = str(ips[0])
        netloc = f'[{host}]' if ':' in host else host
        if parts.port:
            netloc += f':{parts.port}'
        return parts._replace(netloc=netloc).geturl(), target
    except (ValueError, OSError, UnicodeError):
        raise ValueError(_BAD_URL) from None


def validate_url(url: str) -> str:
    """Validate download URLs, retaining signed query strings. Use PinnedTransport to send."""
    return _address(url)[0]


class PinnedTransport(httpx.HTTPTransport):
    def __init__(self):
        # Distinct TLS hosts can share an IP. Do not reuse sockets keyed by numeric IP.
        super().__init__(trust_env=False, limits=httpx.Limits(max_keepalive_connections=0))

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        _, target = _address(str(request.url))
        pinned = httpx.Request(request.method, request.url.copy_with(host=target),
                               headers=request.headers, stream=request.stream,
                               extensions={**request.extensions, 'sni_hostname': request.url.raw_host.decode('ascii')})
        response = super().handle_request(pinned)
        if 300 <= response.status_code < 400:
            response.close()
            raise ValueError('自定义服务不允许重定向，请核对地址。')
        return response


def _root(value: str) -> str:
    if '?' in value:
        raise ValueError('基础地址不能含查询参数或密钥。')
    url = validate_url(value)
    parts = urlsplit(url)
    path = parts.path.rstrip('/')
    if (not re.fullmatch(r'[/a-zA-Z0-9_.:~-]*', path) or '//' in path or
            any(segment in ('.', '..') for segment in path.split('/'))):
        raise ValueError(_BAD_URL)
    path = re.sub(r'/v1(?:beta)?(?:/images/(?:generations|edits)|/api/(?:generate|result)|'
                  r'/models(?:/[^/]+:(?:streamGenerateContent|generateContent))?)?$', '', path)
    return parts._replace(path=path).geturl()


def _dpapi(data: bytes, decrypt: bool) -> bytes:
    """CryptProtectData defaults to current user. Never allow interactive prompts."""
    class Blob(ctypes.Structure):
        _fields_ = [('size', ctypes.c_uint32), ('data', ctypes.c_void_p)]

    buffer = ctypes.create_string_buffer(data)
    src = Blob(len(data), ctypes.addressof(buffer))
    dst = Blob()
    crypt = ctypes.windll.crypt32
    operation = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    if not operation(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dst)):
        raise OSError('DPAPI')
    try:
        return ctypes.string_at(dst.data, dst.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dst.data))


def _get(url, headers, params):
    try:
        with httpx.Client(transport=PinnedTransport(), follow_redirects=False, trust_env=False,
                          timeout=10, headers={'Accept-Encoding': 'identity', **headers}) as client:
            with client.stream('GET', url, params=params) as response:
                if response.status_code in (401, 403):
                    raise ValueError
                if response.status_code in (404, 405) and url.endswith('/models'):
                    return response.status_code, {}
                raw = bytearray()
                for chunk in (response.iter_raw() if not response.is_stream_consumed else (response.content,)):
                    raw.extend(chunk)
                    if len(raw) > _MAX_RESPONSE:
                        raise ValueError
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    raise ValueError
                return response.status_code, payload
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, RecursionError):
        raise ValueError('检测失败，请检查服务地址、网络、API Key 和访问权限。') from None


def _probe(profile: dict) -> bool:
    grsai = profile['protocol'] == 'grsai'
    google = profile['provider'] == 'Google' and not grsai
    root, key = profile['base_url'], profile['api_key']
    headers = {'x-goog-api-key': key} if google else {'Authorization': 'Bearer ' + key}
    if grsai:
        # A fresh random ID cannot attest to model access. Never create an image for a check.
        job = '1-' + str(uuid4())
        status, data = _get(root + '/v1/api/result', headers, {'id': job})
        message = json.dumps(data, ensure_ascii=False).lower()
        if (status in (401, 403) or str(data.get('code')) in ('401', '403') or
                re.search(r'auth|token|key|forbidden|permission|denied|密钥|权限|鉴权|余额|额度|模型|model', message)):
            raise ValueError('Grsai 检测失败，请核对密钥、权限及模型。')
        if (status in (200, 400, 404) and re.search(
                r'(task|job|record|result|id).{0,64}(not[_ ]?(found|exist)|unknown|expired)|'
                r'(任务|记录|结果).{0,32}(不存在|未找到|过期)|(?:未找到|找不到|查无|没有找到).{0,32}任务', message)):
            return False
        if status == 200 and data.get('id') == job and data.get('status') in ('running', 'succeeded', 'failed'):
            return False
        raise ValueError('Grsai 查询接口返回异常，请检查地址和 API Key。')

    url = root + ('/v1beta/models' if google else '/v1/models')
    params = {'pageSize': 1000} if google else {}
    for _ in range(5):
        status, data = _get(url, headers, params)
        if status in (404, 405) and profile['protocol'] == 'compatible':
            # Some image gateways expose only the generation route. OPTIONS is
            # explicitly non-generating and must advertise POST to qualify.
            route = ('/v1beta/models/' + profile['model'] + ':generateContent' if google
                     else '/v1/images/generations')
            with httpx.Client(transport=PinnedTransport(), follow_redirects=False, trust_env=False,
                              timeout=10) as client, client.stream('OPTIONS', root + route) as response:
                allowed = {m.strip().upper() for m in response.headers.get('allow', '').split(',')}
                if response.is_success and 'POST' in allowed:
                    return False
                raise ValueError('服务未提供模型列表，也未声明支持图像生成接口。请检查地址和协议。')
        if status != 200 or data.get('error') or data.get('success') is False or data.get('code') not in (None, 0, 200, '200'):
            raise ValueError('模型列表查询失败，请检查服务地址、密钥及权限。')
        models = data.get('models' if google else 'data')
        if not isinstance(models, list):
            raise ValueError('模型列表格式不符合所选协议。')
        for entry in models:
            if isinstance(entry, dict):
                name = entry.get('name' if google else 'id')
                if isinstance(name, str) and (name.removeprefix('models/') if google else name) == profile['model']:
                    methods = entry.get('supportedGenerationMethods')
                    if google and methods is not None and (not isinstance(methods, list) or 'generateContent' not in methods):
                        raise ValueError('指定的模型不支持 generateContent。')
                    return True
        token = data.get('nextPageToken')
        if not google or not isinstance(token, str) or not token:
            break
        params['pageToken'] = token
    raise ValueError('模型列表中找不到指定的远端模型，请检查名称和权限。')


def _provider(provider):
    if not isinstance(provider, str) or provider not in _MODELS:
        raise ValueError('无效的服务商。')
    return provider


class ServiceSettings:
    def __init__(self):
        self._lock = threading.RLock()
        self._root = Path.cwd()
        self._path = state_dir() / 'service_settings.dpapi'
        self._profiles = {}
        self._checks = {}
        if _PERSIST and self._path.exists():
            try:
                self._profiles = json.loads(_dpapi(self._path.read_bytes(), True))
                if not isinstance(self._profiles, dict):
                    raise ValueError
                for provider, profile in self._profiles.items():
                    if profile['provider'] != _provider(provider) or not profile['revision'] or not profile['api_key']:
                        raise ValueError
            except (OSError, ValueError, KeyError, TypeError):
                raise ValueError('无法解密服务配置，请使用原 Windows 账户或移走损坏的 service_settings.dpapi。') from None

    def public(self):
        with self._lock:
            result = {}
            for provider in _MODELS:
                item = self._profiles.get(provider, {})
                result[provider] = dict(custom=bool(item), has_key=bool(item.get('api_key')),
                                        official_url=_OFFICIAL[provider][0] + ('/v1beta' if provider == 'Google' else '/v1'),
                                        api_name=item.get('api_name') or (urlsplit(item['base_url']).netloc if item else provider + ' 官方'),
                                        official_file=(self._root / _OFFICIAL[provider][1]).is_file(),
                                        revision=item.get('revision', 'official'), protocol=item.get('protocol', 'compatible'),
                                        base_url=item.get('base_url', ''), model=item.get('model', ''),
                                        local_model=item.get('local_model', ''))
            return result

    def profile(self, provider):
        with self._lock:
            item = self._profiles.get(_provider(provider))
            return dict(item) if item else None

    def _candidate(self, provider, body):
        _provider(provider)
        if not isinstance(body, dict):
            raise ValueError('配置格式错误。')
        fields = ('protocol', 'base_url', 'model', 'local_model', 'api_key')
        if any(not isinstance(body.get(k, ''), str) for k in fields):
            raise ValueError('配置字段须为文本。')
        protocol, url, model, local, key = (body.get(k, '').strip() for k in fields)
        if protocol not in ('compatible', 'grsai') or local not in _MODELS[provider]:
            raise ValueError('请选择有效的协议和本地模型。')
        if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9._:/-]{0,255}', model) or '..' in model or '//' in model:
            raise ValueError('远端模型名称无效。')
        root = _root(url)
        if protocol == 'grsai' and model not in GRSAI_MODELS[provider]:
            raise ValueError('该远端模型不在此类 Grsai 图像接口的支持列表中。')
        previous = self._profiles.get(provider, {})
        if not key and previous.get('base_url') == root:
            key = previous['api_key']
        if not re.fullmatch(r'[!-~]{1,4096}', key):
            raise ValueError('请填写有效的 API Key，更换地址时须重新填写。')
        if key == model or (len(key) >= 6 and (key in root or key in model)):
            raise ValueError('请勿在地址或模型中包含 API Key。')
        label = body.get('api_name', '')
        if not isinstance(label, str) or len(label) > 48 or not label.isprintable() or (len(key) >= 6 and key in label):
            raise ValueError('API 名称限 48 个可见字符，请勿包含密钥。')
        return dict(provider=provider, protocol=protocol, base_url=root, model=model, local_model=local,
                    api_name=label.strip() or urlsplit(root).netloc, api_key=key)

    def _official(self, provider, body):
        root, _ = _OFFICIAL[_provider(provider)]
        model = body.get('local_model')
        key = body.get('api_key')
        if model not in _MODELS[provider] or not isinstance(key, str) or not re.fullmatch(r'[!-~]{1,4096}', key.strip()):
            raise ValueError('请选择官方图像模型并填写有效的官方 API Key。')
        return dict(provider=provider, protocol='official', base_url=root, local_model=model,
                    model=model, api_key=key.strip())

    def check(self, provider, body, *, official=False):
        with self._lock:
            self._checks.pop(_provider(provider), None)
            candidate = self._official(provider, body) if official else self._candidate(provider, body)
            token = secrets.token_urlsafe(32)
            self._checks[provider] = (token, None, False, 0)
        verified = _probe(candidate)
        with self._lock:
            if self._checks.get(provider, (None,))[0] != token:
                raise ValueError(_BAD_CHECK)
            self._checks[provider] = (token, candidate, verified, time.monotonic() + _TTL)
        message = ('只读模型列表包含指定模型，未发起生图请求。' if verified else
                   ('Grsai 查询接口可达' if candidate['protocol'] == 'grsai' else '生成接口声明支持 POST，未提供模型列表') +
                   '，但无法验证密钥和模型权限。未发起生图请求，是否仍要保存？')
        if not _PERSIST and not official:
            message += ' 当前系统仅在本次运行中保存。'
        return dict(ok=True, verified=verified, requires_confirmation=not verified, message=message,
                    check_token=token, expires_in=_TTL)

    def _commit(self, provider, profile):
        updated = dict(self._profiles)
        if profile:
            updated[provider] = profile
        else:
            updated.pop(provider, None)
        if _PERSIST:
            try:
                encrypted = _dpapi(json.dumps(updated).encode(), False)
                self._path.parent.mkdir(parents=True, exist_ok=True)
                fp = tempfile.NamedTemporaryFile(dir=self._path.parent, delete=False)
                try:
                    with fp:
                        fp.write(encrypted)
                        fp.flush()
                        os.fsync(fp.fileno())
                    os.replace(fp.name, self._path)
                finally:
                    if os.path.exists(fp.name):
                        os.unlink(fp.name)
            except OSError:
                raise ValueError('服务配置加密或写入失败，原配置保持不变。') from None
        self._profiles = updated
        self._checks.pop(provider, None)
        return self.public()

    def _write_key(self, path, data):
        fd, tmp = tempfile.mkstemp(prefix='.studio-key-', suffix='.part', dir=self._root)
        try:
            with os.fdopen(fd, 'wb') as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def save(self, provider, body, *, official=False):
        with self._lock:
            candidate = self._official(provider, body) if official else self._candidate(provider, body)
            token, checked, verified, deadline = self._checks.get(provider, (None, None, False, 0))
            if (not token or token != body.get('check_token') or candidate != checked or time.monotonic() >= deadline):
                raise ValueError(_BAD_CHECK)
            if not verified and (official or body.get('confirm_unverified') is not True):
                raise ValueError('请明确确认未经验证的密钥和模型。')
            if official:
                path = self._root / _OFFICIAL[provider][1]
                if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
                    raise ValueError('密钥文件须为独立的普通文件。')
                try:
                    old = path.read_bytes() if path.exists() else None
                    self._write_key(path, (candidate['api_key'] + '\n').encode('ascii'))
                    try:
                        if provider in self._profiles:
                            self._commit(provider, None)
                    except Exception:
                        if old is None:
                            path.unlink()
                        else:
                            self._write_key(path, old)
                        raise
                except OSError:
                    raise ValueError('无法写入官方密钥 TXT，请检查项目目录权限。') from None
                self._checks.pop(provider, None)
                return self.public()
            return self._commit(provider, dict(candidate, revision=uuid4().hex))

    def reset(self, provider):
        with self._lock:
            return self._commit(_provider(provider), None)
