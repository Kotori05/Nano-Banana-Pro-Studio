"""Monitor one standalone OxiPNG trial. Scheduling and retries belong to the caller."""
from __future__ import annotations

import atexit
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Callable

try:
    import psutil
except ModuleNotFoundError as exc:
    if exc.name != 'psutil':
        raise
    import sys
    vendor = Path(__file__).resolve().parent / '_vendor'
    if not vendor.is_dir():
        raise SystemExit('PNG 优化插件需要 psutil，请运行 python -m pip install psutil==7.2.2') from None
    sys.path.insert(0, str(vendor))
    try:
        import psutil
    finally:
        sys.path.remove(str(vendor))


_SAMPLE = 5.0
_POLL = 0.25
_WARN_IDLE = 120.0
_STOP_IDLE = 300.0
_LONG_RUNNING = 1800.0
_LOW_GIB = 2.0
_FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
_live: set[subprocess.Popen] = set()
_lock = threading.Lock()


class TrialError(RuntimeError):
    """A single compression attempt failed."""


class Stalled(TrialError):
    """No measured CPU time or I/O progress for five active minutes."""


class Cancelled(TrialError):
    """The owner requested shutdown."""


class BudgetExceeded(TrialError):
    """The extra-level budget or the explicit wall-clock limit was reached."""


def available_gib() -> float:
    return psutil.virtual_memory().available / (1024 ** 3)


def _stop(child: subprocess.Popen) -> None:
    if child.poll() is not None:
        return
    try:
        child.terminate()
        child.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)


@atexit.register
def _shutdown() -> None:
    with _lock:
        children = tuple(_live)
    for child in children:
        try:
            _stop(child)
        except (OSError, subprocess.SubprocessError):
            pass


def engine_version(executable: str) -> str:
    """Read a bounded banner without relying on Windows subprocess pipes."""
    try:
        with tempfile.TemporaryFile() as banner:
            result = subprocess.run([executable, '--version'], stdin=subprocess.DEVNULL,
                                    stdout=banner, stderr=subprocess.DEVNULL,
                                    timeout=5, creationflags=_FLAGS)
            if result.returncode == 0:
                banner.seek(0)
                return banner.readline(256).decode('utf-8', 'replace').strip() or 'unknown'
    except (OSError, subprocess.SubprocessError):
        pass
    return 'unknown'


def _sample(process: psutil.Process) -> tuple[tuple | None, int]:
    """A missing counter is not evidence of a stalled process."""
    peak = 0
    try:
        mem = process.memory_info()
        peak = max(mem.rss, getattr(mem, 'peak_wset', 0))
        cpu = process.cpu_times()
        io = process.io_counters()
        return (cpu.user, cpu.system, io.read_bytes, io.write_bytes, io.read_count, io.write_count), peak
    except (psutil.Error, OSError, AttributeError, NotImplementedError):
        return None, peak


def _monitor(child: subprocess.Popen, cancel: threading.Event, notify: Callable[[str], None],
             budget: float | None, hard_limit: float | None) -> int:
    start = last = time.monotonic()
    try:
        process = psutil.Process(child.pid)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        process = None  # Short trials may exit before the first inspection.
    counters, peak = _sample(process) if process else (None, 0)
    waiting = available_gib() < _LOW_GIB
    if waiting:
        notify('可用内存低于 2 GiB，暂停预算及停滞计时，当前压缩继续。')
    active = idle = 0.0
    warned = long_running = False
    while True:
        if cancel.is_set() or not threading.main_thread().is_alive():
            raise Cancelled('压缩已取消')
        rc = child.poll()
        if rc is not None:
            if rc:
                raise TrialError(f'OxiPNG exited with code {rc}')
            return peak
        now = time.monotonic()
        if hard_limit is not None and now - start >= hard_limit:
            raise BudgetExceeded(f'OxiPNG 达到极端时限 {hard_limit:g} 秒')
        elapsed = now - last
        # A budget boundary forces a fresh memory check even between samples.
        if elapsed >= _SAMPLE or (not waiting and budget is not None and active + elapsed >= budget):
            low = available_gib() < _LOW_GIB
            current, rss = _sample(process) if process else (None, 0)
            peak = max(peak, rss)
            if low != waiting:
                notify('可用内存低于 2 GiB，暂停预算及停滞计时，当前压缩继续。' if low else '内存恢复，继续计时。')
            # Exclude both transition intervals so low-memory time cannot cause a kill.
            if not low and not waiting:
                active += elapsed
                if current is not None and counters == current:
                    idle += elapsed
                else:
                    idle = 0.0
                    warned = False
            elif current is None or counters != current:
                idle = 0.0
                warned = False
            last, counters, waiting = now, current, low
            if budget is not None and active >= budget:
                raise BudgetExceeded(f'OxiPNG 额外等级预算已用完（{budget:g} 秒）')
            if idle >= _STOP_IDLE:
                raise Stalled(f'OxiPNG 连续 {idle:.0f} 秒无 CPU 或 I/O 进展')
            if idle >= _WARN_IDLE and not warned:
                notify(f'OxiPNG 连续 {idle:.0f} 秒无 CPU 或 I/O 进展，继续观察。')
                warned = True
            if active >= _LONG_RUNNING and not long_running:
                notify(f'OxiPNG 已运行 {active:.0f} 秒，继续监控，采样峰值 RSS {peak} 字节。')
                long_running = True
        delay = _POLL
        if hard_limit is not None:
            delay = min(delay, hard_limit - (now - start))
        if budget is not None and not waiting:
            delay = min(delay, budget - active - (now - last))
        cancel.wait(max(0.001, delay))


def run_trial(executable: str, source: Path, output: Path, level: int, *,
              cancel: threading.Event, notify: Callable[[str], None],
              budget: float | None = None, hard_limit: float | None = None) -> int:
    """Return sampled peak RSS in bytes. The caller owns validation and promotion.

    ``output`` must be a fresh candidate path in a caller-owned working directory.
    Low-memory intervals pause active time only. An explicit hard limit always applies.
    """
    if cancel.is_set():
        raise Cancelled('压缩已取消')
    if type(level) is not int or not 0 <= level <= 6:
        raise TrialError('OxiPNG level must be an integer from 0 to 6')
    for limit in (budget, hard_limit):
        if limit is not None and (not math.isfinite(limit) or limit <= 0):
            raise BudgetExceeded('OxiPNG 时间预算无效或已用完')
    source, output = Path(source).absolute(), Path(output).absolute()
    if not source.is_file() or os.path.lexists(output) or source == output:
        raise TrialError('Expected a regular source and a new output path')
    args = [executable, '-o', str(level), '--nx', '-i', 'keep', '-t', '1',
            '--force', '--out', str(output), '--', str(source)]
    try:
        child = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, creationflags=_FLAGS)
    except OSError as exc:
        raise TrialError(f'无法启动 OxiPNG: {exc}') from exc
    with _lock:
        _live.add(child)
    complete = False
    try:
        peak = _monitor(child, cancel, notify, budget, hard_limit)
        if not output.is_file() or not output.stat().st_size:
            raise TrialError('OxiPNG did not produce an output file')
        complete = True
        return peak
    except (OSError, psutil.Error, subprocess.SubprocessError) as exc:
        raise TrialError(f'OxiPNG 监管异常: {exc}') from exc
    finally:
        try:
            _stop(child)
        finally:
            with _lock:
                _live.discard(child)
            if not complete:
                try:
                    output.unlink(missing_ok=True)
                except OSError as exc:
                    notify(f'无法清理未完成的压缩候选文件: {exc}')
