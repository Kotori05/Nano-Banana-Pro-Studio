"""Discover complete PNGs and track work across scans and process restarts."""
from __future__ import annotations

import os
import sqlite3
import stat
import threading
import time
from pathlib import Path
from uuid import uuid4

from nbp.png_marker import read_header
from .guard import UnsafeFile, version

_IEND = b'\x00\x00\x00\x00IEND\xaeB`\x82'
_FINAL = ('optimized', 'no_gain', 'failed', 'cancelled', 'skipped')


def _key(path: Path) -> str:
    return os.path.normcase(os.fspath(path))


def _directory(path: Path) -> bool:
    info = path.lstat()
    return (stat.S_ISDIR(info.st_mode) and not path.name.lower().startswith('.oxipng-')
            and not getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _walk(roots, recursive, stopped):
    # Never resolve links: reject even an explicitly selected root beneath a link.
    visited = set()
    stack = []
    for root in roots:
        if stopped():
            return
        try:
            if all(_directory(parent) for parent in reversed(root.parents)):
                stack.append(root)
        except OSError:
            continue
    while stack and not stopped():
        directory = stack.pop()
        key = _key(directory)
        if key in visited:
            continue
        visited.add(key)
        try:
            if not _directory(directory):
                continue
            with os.scandir(directory) as entries:
                for entry in entries:
                    if stopped():
                        return
                    try:
                        if recursive and entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.name.lower().endswith('.png') and entry.is_file(follow_symlinks=False):
                            yield Path(entry.path)
                    except OSError:
                        continue
        except OSError:
            continue


def _has_iend_once(path: Path) -> bool:
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            return False
        stream.seek(-len(_IEND), os.SEEK_END)
        return stream.read(len(_IEND)) == _IEND


def _eligible(path, unmarked, reoptimize):
    marker = read_header(path)
    if not (marker == 'pending' or (marker is None and unmarked)
            or (marker in ('optimized', 'no_gain') and reoptimize)):
        return False
    # A writer may already have emitted IHDR and IDAT but not the complete file.
    for attempt in range(5):
        try:
            return _has_iend_once(path)
        except PermissionError:
            if os.name != 'nt' or attempt >= 4:
                raise
            time.sleep(0.03 * (attempt + 1))
    raise PermissionError(f'Unable to inspect {path}')


class Catalog:
    """One instance per run. The application owns the cross-process instance lock."""

    def __init__(self, db_path: Path):
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._scanning = threading.Lock()
        self._closing = threading.Event()
        self._run = uuid4().hex
        self._scope = None
        self._db = sqlite3.connect(db_path, check_same_thread=False, timeout=10)
        self._db.row_factory = sqlite3.Row
        self._db.executescript('''
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL,
                version TEXT NOT NULL, run TEXT NOT NULL, state TEXT NOT NULL,
                digest TEXT DEFAULT '', level INTEGER, engine TEXT DEFAULT '',
                saved INTEGER DEFAULT 0, reason TEXT DEFAULT '', retries INTEGER DEFAULT 0,
                updated INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS fingerprint ON tasks(name, version, id);
            CREATE INDEX IF NOT EXISTS work ON tasks(run, state, id);
            CREATE INDEX IF NOT EXISTS active_by_name ON tasks(name, state);
            CREATE INDEX IF NOT EXISTS recent_tasks ON tasks(updated, id);
            CREATE TABLE IF NOT EXISTS totals (id INTEGER PRIMARY KEY, saved INTEGER NOT NULL);
            INSERT OR IGNORE INTO totals VALUES (1, 0);
        ''')
        # Recovered work must pass *this* run's root, policy and stability checks.
        with self._db:
            self._db.execute("UPDATE tasks SET state='interrupted' WHERE state IN ('running','queued')")

    def _known(self, name, stamp, reoptimize):
        active = self._db.execute("SELECT state,version FROM tasks WHERE name=? AND state IN ('queued','running') LIMIT 1",
                                  (name,)).fetchone()
        if active and (active['state'] == 'running' or active['version'] == stamp):
            return True
        row = self._db.execute('SELECT run, state FROM tasks WHERE name=? AND version=? ORDER BY id DESC LIMIT 1',
                               (name, stamp)).fetchone()
        if not row or row['state'] == 'interrupted':
            return False
        return row['run'] == self._run or (not reoptimize and row['state'] in ('optimized', 'no_gain'))

    def scan(self, roots: list[Path], *, recursive=True, unmarked=False, reoptimize=False,
             stable_seconds=1.0, cancel=None) -> int:
        def stopped():
            return self._closing.is_set() or (cancel is not None and
                    (cancel.is_set() if hasattr(cancel, 'is_set') else cancel()))

        roots = [Path(os.path.abspath(root)) for root in roots]
        scope = (frozenset(map(_key, roots)), recursive, unmarked, reoptimize)
        with self._scanning:
            if self._closing.is_set():
                return 0
            with self._lock, self._db:
                if self._scope != scope:
                    self._db.execute("UPDATE tasks SET state='interrupted' WHERE run=? AND state='queued'", (self._run,))
                    self._scope = scope
            candidates = {}
            for path in _walk(roots, recursive, stopped):
                name = _key(path)
                try:
                    stamp = version(path)
                    with self._lock:
                        if self._known(name, stamp, reoptimize):
                            continue
                    if _eligible(path, unmarked, reoptimize):
                        candidates[name] = (path, stamp)
                except (UnsafeFile, OSError, ValueError):
                    continue
            if not candidates or stopped():
                return 0
            # One common wait, measured from the last first-pass observation.
            deadline = time.monotonic() + max(0.0, stable_seconds)
            while (remaining := deadline - time.monotonic()) > 0:
                if stopped():
                    return 0
                self._closing.wait(min(0.05, remaining))
            added = 0
            batch = []
            for name, (path, stamp) in candidates.items():
                if stopped():
                    return added
                try:
                    if version(path) == stamp:
                        batch.append((name, str(path), stamp))
                except (UnsafeFile, OSError, ValueError):
                    continue
                if len(batch) >= 128:
                    added += self._enqueue(batch, reoptimize)
                    batch.clear()
            return added + self._enqueue(batch, reoptimize)

    def _enqueue(self, batch, reoptimize):
        count = 0
        with self._lock, self._db:
            for name, path, stamp in batch:
                if self._known(name, stamp, reoptimize):
                    continue
                self._db.execute("UPDATE tasks SET state='skipped',reason='Superseded',updated=? WHERE name=? AND state='queued'",
                                 (time.time_ns(), name))
                self._db.execute('''INSERT INTO tasks(name,path,version,run,state,updated)
                                    VALUES (?,?,?,?,'queued',?)''', (name, path, stamp, self._run, time.time_ns()))
                count += 1
        return count

    def claim(self) -> tuple[Path, str] | None:
        while not self._closing.is_set():
            with self._lock, self._db:
                row = self._db.execute("SELECT id,path,version FROM tasks WHERE run=? AND state='queued' ORDER BY id LIMIT 1",
                                       (self._run,)).fetchone()
                if not row:
                    return None
                path = Path(row['path'])
                try:
                    unchanged = version(path) == row['version']
                except (UnsafeFile, OSError, ValueError):
                    unchanged = False
                if not unchanged:
                    self._db.execute("UPDATE tasks SET state='skipped', reason='Changed or unavailable', updated=? WHERE id=?",
                                     (time.time_ns(), row['id']))
                    continue
                self._db.execute("UPDATE tasks SET state='running', updated=? WHERE id=?", (time.time_ns(), row['id']))
                return path, row['version']
        return None

    def finish(self, path, state, *, digest='', level=None, engine='', saved=0,
               reason='', retries=0, final_version='') -> None:
        if state not in _FINAL:
            raise ValueError(f'Unsupported task state: {state}')
        saved = max(0, int(saved)) if state == 'optimized' else 0
        with self._lock, self._db:
            cursor = self._db.execute('''UPDATE tasks SET state=?, digest=?, level=?, engine=?, saved=?,
                                    reason=?, retries=?, version=COALESCE(NULLIF(?, ''), version), updated=?
                                    WHERE run=? AND name=? AND state='running' ''',
                                    (state, digest, level, engine, saved, reason, retries, final_version,
                                     time.time_ns(), self._run, _key(Path(os.path.abspath(path)))))
            if cursor.rowcount and saved:
                self._db.execute('UPDATE totals SET saved=saved+? WHERE id=1', (saved,))

    def stats(self) -> dict:
        with self._lock:
            result = dict.fromkeys(('queued', 'running', *_FINAL), 0)
            for row in self._db.execute("SELECT state, count(*) FROM tasks WHERE run=? AND state!='interrupted' GROUP BY state",
                                        (self._run,)):
                result[row[0]] = row[1]
            result['total'] = sum(result.values())
            result['saved'] = result['saved_bytes'] = self._db.execute('SELECT saved FROM totals WHERE id=1').fetchone()[0]
            return result

    def recent(self, limit=20) -> list[dict]:
        with self._lock:
            rows = self._db.execute('''SELECT path,state,reason,saved,level,retries,digest,engine,version,updated
                                     FROM tasks ORDER BY updated DESC, id DESC LIMIT ?''', (max(0, int(limit)),))
            return [dict(row) for row in rows]

    def close(self) -> None:
        self._closing.set()
        with self._scanning, self._lock:
            self._db.close()
