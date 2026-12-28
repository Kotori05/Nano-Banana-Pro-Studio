"""Snapshot-only trials with protected PNG metadata and conditional publication."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
import shutil
import tempfile
import time
import zlib
from pathlib import Path

from nbp.png_integrity import _chunks, validate_png_file, verify_png
from nbp.png_marker import SIGNATURE as _SIGNATURE, is_marker, marker, read_header
from . import guard, watchdog


def _binary(executable):
    configured = executable if executable is not None else os.getenv('OXIPNG_BIN')
    if configured:
        return shutil.which(os.fspath(configured))
    tools = Path(__file__).resolve().parents[2] / 'tools'
    binary = tools / ('oxipng.exe' if os.name == 'nt' else 'oxipng')
    if binary.is_file() and os.access(binary, os.X_OK):
        return str(binary)
    return shutil.which('oxipng')


def _read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError('Truncated PNG')
    return data


def _scan(stream):
    """Check the IDAT span and pixel interpretation before transferring compressed data."""
    layout = {}
    pos = len(_SIGNATURE)
    start = end = None
    for kind, length, first, block in _chunks(stream):
        if not first:
            continue
        if kind == b'IDAT':
            if start is None:
                start = pos
            end = pos + length + 12
        elif kind in (b'IHDR', b'PLTE', b'tRNS'):
            if length > 768 or kind in layout or start is not None:
                raise ValueError('Invalid pixel interpretation chunk')
            layout[kind] = block
        pos += length + 12
    return layout, start, end


def _copy_bytes(src, dest, count):
    while count:
        block = _read(src, min(count, 1024 * 1024))
        dest.write(block)
        count -= len(block)


@dataclass
class Outcome:
    state: str = 'failed'
    digest: str = ''
    level: int | None = None
    engine: str = ''
    saved: int = 0
    reason: str = ''
    retries: int = 0
    final_version: str = ''
    peak: int = 0


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def assemble(source, trial, dest, level, engine):
    """Copy the verified interpretation and every protected chunk from the snapshot."""
    with source.open('rb') as original, trial.open('rb') as candidate:
        old, _, _ = _scan(original)
        new, start, end = _scan(candidate)
        if old != new:
            raise ValueError('IHDR / PLTE / tRNS changed')
        original.seek(0)
        with dest.open('xb') as out:
            out.write(_SIGNATURE)
            inserted = False
            for kind, length, first, block in _chunks(original):
                if first:
                    skip = is_marker(kind, block) or kind == b'IDAT'
                    if kind == b'IDAT' and not inserted:
                        candidate.seek(start)
                        _copy_bytes(candidate, out, end - start)
                        inserted = True
                    if not skip:
                        out.write(length.to_bytes(4, 'big') + kind)
                        crc = zlib.crc32(kind)
                        remaining = length
                if not skip:
                    out.write(block)
                    crc = zlib.crc32(block, crc)
                    remaining -= len(block)
                    if not remaining:
                        out.write(crc.to_bytes(4, 'big'))
                        if kind == b'IHDR':
                            out.write(marker('optimized', level, engine))
            out.flush()
            os.fsync(out.fileno())
    fingerprint = sha256(dest)
    expected_marker = marker('optimized', level, engine)
    with dest.open('rb') as stream:
        stream.seek(33)  # Signature + complete IHDR
        if stream.read(len(expected_marker)) != expected_marker or read_header(dest) != 'optimized':
            raise ValueError('Incorrect final optimization marker')
    verify_png(source, dest, ignore_marker=True)
    if sha256(dest) != fingerprint:
        raise guard.UnsafeFile('候选文件在校验期间发生变化')
    return fingerprint


class SourceMonitor:
    """Check the cheap path identity during long trials, not just at publication."""
    def __init__(self, path, expected, cancel):
        self.path, self.expected, self.cancel = path, expected, cancel
        self.next_check = 0.0

    def is_set(self):
        if self.cancel.is_set():
            return True
        now = time.monotonic()
        if now >= self.next_check:
            if guard.version(self.path) != self.expected:
                raise guard.UnsafeFile('源文件在压缩中发生变化')
            self.next_check = now + 5
        return False

    def wait(self, seconds):
        return self.cancel.wait(seconds)


def check_cancel(cancel):
    if cancel.is_set():
        raise watchdog.Cancelled('已终止')


def optimize(path, expected, executable, engine, *, cancel, notify, level=2, threshold=30,
             hard_limit=None, retry_delay=5, memory_gate=None):
    path = Path(path).absolute()
    result = Outcome(engine=engine)
    try:
        for attempt in range(2):
            result.retries = attempt
            try:
                check_cancel(cancel)
                if memory_gate:
                    memory_gate()
                if guard.version(path) != expected:
                    raise guard.UnsafeFile('文件版本已变更')
                with tempfile.TemporaryDirectory(prefix='.oxipng-', dir=path.parent) as folder:
                    root = Path(folder)
                    source = root / 'snapshot.png'
                    digest = guard.snapshot(path, source, expected)
                    if result.digest and digest != result.digest:
                        raise guard.UnsafeFile('重试时文件内容发生改变')
                    result.digest = digest
                    validate_png_file(source)
                    before = source.stat().st_size
                    best, best_size = None, before
                    start = time.monotonic()
                    for current in range(level, 7):
                        check_cancel(cancel)
                        if guard.version(path) != expected:
                            raise guard.UnsafeFile('源文件在压缩期间已变化')
                        if current > level and (time.monotonic() - start >= threshold or watchdog.available_gib() < 4):
                            break
                        if current == level and memory_gate:
                            memory_gate()
                        remaining = threshold - (time.monotonic() - start) if current > level else None
                        if remaining is not None and remaining <= 0:
                            break
                        raw = root / f'raw-{current}.png'
                        final = root / f'final-{current}.png'
                        notify(f'{path.name} · 等级 {current} 开始')
                        try:
                            peak = watchdog.run_trial(executable, source, raw, current,
                                                      cancel=SourceMonitor(path, expected, cancel),
                                                      notify=notify, budget=remaining, hard_limit=hard_limit)
                        except watchdog.BudgetExceeded as exc:
                            if current == level:
                                raise
                            notify(str(exc))
                            break
                        result.peak = max(result.peak, peak)
                        check_cancel(cancel)
                        fingerprint = assemble(source, raw, final, current, engine)
                        size = final.stat().st_size
                        notify(f'{path.name} · 等级 {current} · {size:,} 字节 · 峰值 {peak / 1048576:.1f} MiB')
                        raw.unlink()
                        if size < best_size:
                            if best:
                                best.unlink()
                            best, best_size, result.level = final, size, current
                            best_digest = fingerprint
                        else:
                            final.unlink()
                    check_cancel(cancel)
                    if guard.version(path) != expected or sha256(source) != digest:
                        raise guard.UnsafeFile('原文件或快照已变化')
                    if best is None:
                        if sha256(path) != digest or guard.version(path) != expected:
                            raise guard.UnsafeFile('文件内容已变化')
                        result.state, result.reason = 'no_gain', '含标记后未缩小，原文件保持不变'
                        return result
                    check_cancel(cancel)
                    guard.publish(path, best, expected, digest, candidate_digest=best_digest)
                    result.state, result.saved = 'optimized', before - best_size
                    result.final_version = guard.version(path)
                    result.digest = best_digest
                    return result
            except watchdog.Stalled as exc:
                if attempt:
                    raise
                notify(f'{path.name} · {exc}，清理后延迟重试一次')
                result.level = None
                if cancel.wait(retry_delay):
                    raise watchdog.Cancelled('已终止')
    except watchdog.Cancelled as exc:
        result.state, result.reason = 'cancelled', str(exc)
    except (guard.UnsafeFile, FileNotFoundError, PermissionError, ValueError) as exc:
        result.state, result.reason = 'skipped', str(exc)
    except Exception as exc:
        result.state, result.reason = 'failed', f'{type(exc).__name__}: {exc}'
    return result


