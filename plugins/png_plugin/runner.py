"""Shared manual GUI / command-line scheduler. No model or Gradio imports."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path
import csv
import math
import os
import threading
import time

from .catalog import Catalog
from . import engine, watchdog

ROOT = Path(__file__).resolve().parents[2]
_STATE_OVERRIDE = os.environ.get('BANANA_STUDIO_STATE_DIR', '').strip()
DEFAULT_DB = (
    Path(_STATE_OVERRIDE) / 'png.sqlite3'
    if _STATE_OVERRIDE
    else Path(os.environ.get('LOCALAPPDATA') or os.environ.get('XDG_STATE_HOME') or
              (Path.home() / '.local' / 'state')) / 'BananaStudio' / 'png.sqlite3'
)


@dataclass(frozen=True)
class Settings:
    roots: tuple[Path, ...] = (ROOT / 'outputs',)
    recursive: bool = True
    unmarked: bool = False
    reoptimize: bool = False
    jobs: int = 1
    level: int = 2
    threshold: float = 30.0
    hard_limit: float | None = None
    interval: float = 0
    db: Path = DEFAULT_DB
    executable: str | None = None

    def __post_init__(self):
        if not self.roots or any(not p.is_dir() for p in self.roots):
            raise ValueError('请添加现有目录，或先在 Studio 中生成图片。')
        if not 1 <= self.jobs <= 3 or not 0 <= self.level <= 6:
            raise ValueError('并行图片数为 1–3，起始等级为 0–6。')
        for value in (self.threshold, self.interval):
            if not math.isfinite(value) or value < 0:
                raise ValueError('时间设置必须是非负数。')
        if self.hard_limit is not None and (not math.isfinite(self.hard_limit) or self.hard_limit <= 0):
            raise ValueError('极端时限必须为正数，或设为 0 关闭。')


@contextmanager
def instance_lock(db):
    db.parent.mkdir(exist_ok=True, parents=True)
    with db.with_suffix(db.suffix + '.lock').open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('另一个优化器正在使用此数据库或当前无法加锁。') from exc
        yield


def run(options, cancel, notify=print, update=lambda stats, recent: None, csv_path=None):
    binary = engine._binary(options.executable)
    if not binary:
        raise RuntimeError('未找到 OxiPNG，请检查 tools 目录或 OXIPNG_BIN。')
    banner = watchdog.engine_version(binary)
    if not banner.lower().startswith('oxipng '):
        raise RuntimeError('无法确认 OxiPNG 版本，未开始处理。')
    notify(f'{banner} · 并发 {options.jobs} · 起始等级 {options.level} · 探测 {options.threshold:g} 秒')
    with instance_lock(options.db):
        csv_lock = threading.Lock()
        if csv_path:
            with csv_path.open('x', encoding='utf-8-sig', newline='') as stream:
                csv.writer(stream).writerow(['file','state','level','engine','saved_bytes','peak_bytes','retries','reason'])
        db = Catalog(options.db)
        memory_lock = threading.Lock()
        last_mode = None

        def ready():
            nonlocal last_mode
            with memory_lock:
                gib = watchdog.available_gib()
                mode = '资源保护' if gib < 2 else '等待内存' if gib < 4 else '内存正常'
                if mode != last_mode:
                    notify(f'{mode} · 可用 {gib:.2f} GiB')
                    last_mode = mode
                return gib >= 4

        def gate():
            while not ready():
                if cancel.wait(2):
                    raise watchdog.Cancelled('等待内存时停止')
            engine.check_cancel(cancel)

        def process(path, version):
            result = engine.optimize(path, version, binary, banner, cancel=cancel, notify=notify,
                                     level=options.level, threshold=options.threshold,
                                     hard_limit=options.hard_limit, memory_gate=gate)
            fields = asdict(result)
            fields.pop('peak')
            db.finish(path, **fields)
            if csv_path:
                with csv_lock, csv_path.open('a', encoding='utf-8', newline='') as stream:
                    csv.writer(stream).writerow([str(path), result.state, result.level, result.engine,
                                                 result.saved, result.peak, result.retries, result.reason])
            notify(f'{path.name} · {result.state} · 节省 {result.saved:,} 字节 · {result.reason}')

        pool = ThreadPoolExecutor(max_workers=options.jobs, thread_name_prefix='png-file')
        active = set()
        try:
            next_scan = 0
            rescan_on_drain = False
            while not cancel.is_set():
                if time.monotonic() >= next_scan:
                    added = db.scan(list(options.roots), recursive=options.recursive,
                                    unmarked=options.unmarked, reoptimize=options.reoptimize, cancel=cancel)
                    notify(f'扫描完成 · 新增 {added} 张')
                    next_scan = time.monotonic() + max(2, options.interval) if options.interval else math.inf
                while not cancel.is_set() and len(active) < options.jobs and ready():
                    job = db.claim()
                    if not job:
                        break
                    active.add(pool.submit(process, *job))
                    rescan_on_drain = True
                stats = db.stats()
                update(stats, db.recent())
                if active:
                    done, active = wait(active, timeout=1, return_when=FIRST_COMPLETED)
                    for task in done:
                        task.result()
                elif stats['queued']:
                    cancel.wait(2)
                elif options.interval:
                    cancel.wait(min(2, max(0, next_scan - time.monotonic())))
                elif rescan_on_drain:
                    # Catch new arrivals during a long batch even in one-shot mode.
                    next_scan = 0
                    rescan_on_drain = False
                else:
                    break
        finally:
            if active:
                cancel.set()
            pool.shutdown(wait=True)
            try:
                stats = db.stats()
                update(stats, db.recent())
            finally:
                db.close()
        return stats
