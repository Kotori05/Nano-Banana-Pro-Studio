"""Small versioned PNG header record shared by Studio and the offline optimizer."""
from __future__ import annotations

import json
import os
import stat
import struct
import time
import zlib
from pathlib import Path

SIGNATURE = b'\x89PNG\r\n\x1a\n'
KEY = b'StudioOptimization\0'
HEADER = struct.Struct('>I4s')
STATES = ('pending', 'optimized', 'no_gain')


def marker(state='pending', level=None, engine=''):
    if state not in STATES or (level is not None and (type(level) is not int or not 0 <= level <= 6)):
        raise ValueError('Invalid optimization state or level')
    record = {'v': 1, 'state': state, 'level': level, 'engine': engine}
    payload = KEY + json.dumps(record, separators=(',', ':'), ensure_ascii=True).encode('ascii')
    if len(payload) > 1024:
        raise ValueError('Optimization record too large')
    return HEADER.pack(len(payload), b'tEXt') + payload + struct.pack('>I', zlib.crc32(b'tEXt' + payload))


def is_marker(kind, prefix):
    return kind == b'tEXt' and prefix.startswith(KEY)


def _exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise ValueError('Incomplete PNG')
    return data


def _read_header_once(path: Path) -> str | None:
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or _exact(stream, 8) != SIGNATURE:
            raise ValueError('Not a regular PNG')
        if _exact(stream, 8) != HEADER.pack(13, b'IHDR'):
            raise ValueError('Missing PNG IHDR')
        ihdr = _exact(stream, 13)
        if _exact(stream, 4) != struct.pack('>I', zlib.crc32(b'IHDR' + ihdr)):
            raise ValueError('Corrupt PNG header')
        state = None
        while True:
            length, kind = HEADER.unpack(_exact(stream, 8))
            if length > 0x7fffffff or stream.tell() + length + 4 > info.st_size:
                raise ValueError('Incomplete chunk')
            if kind == b'IDAT':
                return state
            if kind in (b'acTL', b'fcTL', b'fdAT'):
                return 'apng'
            if kind in (b'IHDR', b'IEND'):
                raise ValueError('Invalid PNG chunk order')
            if kind == b'tEXt' and length >= len(KEY):
                prefix = _exact(stream, len(KEY))
                if prefix == KEY:
                    if length > 1024 or state is not None:
                        raise ValueError('Invalid or duplicate optimization record')
                    value = _exact(stream, length - len(KEY))
                    if _exact(stream, 4) != struct.pack('>I', zlib.crc32(kind + prefix + value)):
                        raise ValueError('Optimization record CRC mismatch')
                    record = json.loads(value.decode('ascii'))
                    if not isinstance(record, dict) or record.get('v') != 1 or record.get('state') not in STATES:
                        raise ValueError('Unsupported optimization record')
                    state = record['state']
                    continue
                length -= len(KEY)
            stream.seek(length + 4, os.SEEK_CUR)


def read_header(path: Path) -> str | None:
    """Read the PNG header up to IDAT, retrying transient Windows PermissionError across open and read."""
    for attempt in range(5):
        try:
            return _read_header_once(path)
        except PermissionError:
            if os.name != 'nt' or attempt >= 4:
                raise
            time.sleep(0.03 * (attempt + 1))
    raise PermissionError(f'Unable to read {path}')
