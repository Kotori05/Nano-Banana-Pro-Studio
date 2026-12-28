"""SQLite persistence for remotely executed image jobs. No secrets are stored."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Callable
from uuid import uuid4

TERMINAL = frozenset({"completed", "failed", "cancelled", "expired", "incomplete", "partial", "unknown"})


def state_dir() -> Path:
    override = os.environ.get("BANANA_STUDIO_STATE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "BananaStudio"
    if os.environ.get("XDG_STATE_HOME"):
        return Path(os.environ["XDG_STATE_HOME"]) / "BananaStudio"
    return Path.home() / ".local" / "state" / "BananaStudio"


def default_task_db() -> Path:
    return state_dir() / "tasks.sqlite3"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class OperationConflict(ValueError):
    """An existing operation ID was reused for different inputs."""


class TaskStore:
    # Never materialize inline image data or JSONL when refreshing the UI.
    _public_columns = ("id,provider,mode,model,status,remote_id,result_json,error,created_at,"
                       "updated_at,finished_at,poll_attempts,next_check_at,estimate_usd,actual_usd,"
                       "cost_basis,remote_status,source,stop_requested,summary_json,prompt_preview,item_count")
    _fields = {"provider", "mode", "model", "status", "remote_id", "request_json", "result_json",
               "error", "updated_at", "finished_at", "poll_attempts", "next_check_at",
               "estimate_usd", "actual_usd", "cost_basis", "remote_status", "source",
               "ledger_key", "stop_requested", "summary_json"}

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_task_db()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, provider TEXT NOT NULL, mode TEXT NOT NULL,
                model TEXT NOT NULL, status TEXT NOT NULL, remote_id TEXT,
                request_json TEXT NOT NULL DEFAULT '{}', result_json TEXT NOT NULL DEFAULT '[]',
                error TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                finished_at TEXT, poll_attempts INTEGER NOT NULL DEFAULT 0,
                next_check_at REAL NOT NULL DEFAULT 0, estimate_usd REAL, actual_usd REAL,
                cost_basis TEXT NOT NULL DEFAULT '', remote_status TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'local', ledger_key TEXT NOT NULL DEFAULT '',
                stop_requested INTEGER NOT NULL DEFAULT 0,
                summary_json TEXT NOT NULL DEFAULT '{}'
                )""")
                columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
                if "stop_requested" not in columns:
                    conn.execute("ALTER TABLE jobs ADD COLUMN stop_requested INTEGER NOT NULL DEFAULT 0")
                if "summary_json" not in columns:
                    conn.execute("ALTER TABLE jobs ADD COLUMN summary_json TEXT NOT NULL DEFAULT '{}'")
                # Leave historical rows untouched. Their full parameters remain available by ID.
                if "prompt_preview" not in columns:
                    conn.execute("ALTER TABLE jobs ADD COLUMN prompt_preview TEXT")
                if "item_count" not in columns:
                    conn.execute("ALTER TABLE jobs ADD COLUMN item_count INTEGER")
                conn.execute("CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created_at)")
                conn.execute("CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status)")
                conn.execute("CREATE INDEX IF NOT EXISTS jobs_remote ON jobs(provider, mode, remote_id)")
                conn.execute("""CREATE TABLE IF NOT EXISTS submit_operations (
                    operation_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, job_id TEXT NOT NULL
                )""")
                conn.execute("CREATE TABLE IF NOT EXISTS workspace_kv (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")
                conn.commit()
            finally:
                conn.close()

    def _connect(self) -> sqlite3.Connection:
        # Short-lived connections avoid Windows file locks after app/test close.
        conn = sqlite3.connect(str(self.path), timeout=20, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=20000")
        return conn

    def close(self) -> None:
        # Kept for lifecycle compatibility; no persistent connection is held.
        return None

    def set_workspace_value(self, key: str, value: Any) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("INSERT INTO workspace_kv(key,value_json) VALUES(?,?) "
                             "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                             (key, json.dumps(value, ensure_ascii=False)))
                conn.commit()
            finally:
                conn.close()

    def get_workspace_value(self, key: str, default: Any = None, *, strict: bool = False) -> Any:
        conn = self._connect()
        try:
            row = conn.execute("SELECT value_json FROM workspace_kv WHERE key=?", (key,)).fetchone()
            if row is None:
                return default
            return json.loads(row[0])
        except (sqlite3.Error, ValueError, TypeError):
            if strict:
                raise
            return default
        finally:
            conn.close()

    @staticmethod
    def decode(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        result = dict(row)
        for key, default in (("request_json", {}), ("result_json", []), ("summary_json", {})):
            if key not in result:
                continue
            try:
                result[key] = json.loads(result.get(key) or ("[]" if key == "result_json" else "{}"))
            except (ValueError, TypeError):
                result[key] = default
        return result

    @staticmethod
    def _preview(request: dict[str, Any]) -> tuple[str, int]:
        items = request.get('items') or []
        first = items[0] if isinstance(items, list) and items else None
        params = first.get('params') if isinstance(first, dict) else None
        prompt = str(params.get('prompt') or '') if isinstance(params, dict) else ''
        return prompt[:80], len(items) if isinstance(items, list) else 0

    def create(self, provider: str, mode: str, model: str, request: dict[str, Any],
               *, estimate_usd: float | None = None, cost_basis: str = "", ledger_key: str = "",
               status: str = "creating", remote_id: str | None = None,
               source: str = "local", job_id: str | None = None,
               operation: tuple[str, str] | None = None,
               before_insert: Callable[[], None] | None = None) -> dict[str, Any]:
        job_id = job_id or uuid4().hex
        now = _now()
        with self._lock:
            conn = self._connect()
            try:
                if operation is not None:
                    # The claim and job commit together, even across separate app processes.
                    operation_id, fingerprint = operation
                    claim = conn.execute(
                        "INSERT INTO submit_operations(operation_id,fingerprint,job_id) VALUES(?,?,?) "
                        "ON CONFLICT(operation_id) DO NOTHING", (operation_id, fingerprint, job_id))
                    if not claim.rowcount:
                        prior = conn.execute("SELECT fingerprint,job_id FROM submit_operations WHERE operation_id=?",
                                             (operation_id,)).fetchone()
                        if prior["fingerprint"] != fingerprint:
                            raise OperationConflict("operation_id 已用于不同的提交参数，请为新操作分配新 ID。")
                        existing = self.decode(conn.execute("SELECT * FROM jobs WHERE id=?", (prior["job_id"],)).fetchone())
                        if existing is None:
                            raise OperationConflict("原任务记录缺失，请核对任务状态，未重新派发。")
                        return existing
                if before_insert is not None:
                    before_insert()
                conn.execute(
                    "INSERT INTO jobs(id,provider,mode,model,status,remote_id,request_json,created_at,updated_at,"
                    "estimate_usd,cost_basis,ledger_key,source,next_check_at,prompt_preview,item_count) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (job_id, provider, mode, model, status, remote_id,
                     json.dumps(request, ensure_ascii=False), now, now, estimate_usd, cost_basis,
                     ledger_key, source, time.time() + 2, *self._preview(request)),
                )
                conn.commit()
            finally:
                conn.close()
        return self.get(job_id)  # type: ignore[return-value]

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                return self.decode(conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
            finally:
                conn.close()

    def get_public(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                return self.decode(conn.execute(
                    f"SELECT {self._public_columns} FROM jobs WHERE id=?", (job_id,)).fetchone())
            finally:
                conn.close()

    def list_public(self, limit: int = 100) -> list[dict[str, Any]]:
        return self._recent(self._public_columns, limit)

    def list(self, limit: int = 200) -> list[dict[str, Any]]:
        return self._recent('*', limit)

    def _recent(self, columns: str, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(f"SELECT {columns} FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))
                return [job for row in rows if (job := self.decode(row)) is not None]
            finally:
                conn.close()

    def update(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        clean = {key: value for key, value in fields.items() if key in self._fields}
        if not clean:
            return self.get(job_id)
        if "request_json" in clean:
            request = clean["request_json"]
            if isinstance(request, str):
                request = json.loads(request)
            else:
                clean["request_json"] = json.dumps(request, ensure_ascii=False)
            clean['prompt_preview'], clean['item_count'] = self._preview(request)
        if "result_json" in clean and not isinstance(clean["result_json"], str):
            clean["result_json"] = json.dumps(clean["result_json"], ensure_ascii=False)
        if "summary_json" in clean and not isinstance(clean["summary_json"], str):
            clean["summary_json"] = json.dumps(clean["summary_json"], ensure_ascii=False)
        clean.setdefault("updated_at", _now())
        columns = ",".join(f"{key}=?" for key in clean)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(f"UPDATE jobs SET {columns} WHERE id=?", (*clean.values(), job_id))
                conn.commit()
            finally:
                conn.close()
        return self.get(job_id)

    def finish(self, job_id: str, status: str, *, result: list[str] | None = None,
               error: str = "", actual_usd: float | None = None, cost_basis: str | None = None,
               remote_status: str | None = None, summary: dict[str, Any] | None = None) -> dict[str, Any] | None:
        current = self.get(job_id)
        if (current and current.get("stop_requested") and current.get("status") == "cancelled"
                and status != "cancelled"):
            # A late create/poll response must not reopen a locally stopped job.
            return current
        fields: dict[str, Any] = {"status": status, "finished_at": _now(), "error": error,
                                  "next_check_at": 0}
        if result is not None:
            fields["result_json"] = result
        if actual_usd is not None:
            fields["actual_usd"] = actual_usd
        if cost_basis is not None:
            fields["cost_basis"] = cost_basis
        if remote_status is not None:
            fields["remote_status"] = remote_status
        if summary is not None:
            fields["summary_json"] = summary
        return self.update(job_id, **fields)

    def pending(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id,provider,mode,model,status,remote_id,finished_at FROM jobs "
                    "WHERE status NOT IN (%s) ORDER BY created_at" % ",".join("?" * len(TERMINAL)),
                    tuple(TERMINAL),
                ).fetchall()
            finally:
                conn.close()
        return [self.decode(row) for row in rows if row is not None]  # type: ignore[misc]

    def by_remote(self, provider: str, mode: str, remote_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE provider=? AND mode=? AND remote_id=? ORDER BY created_at DESC LIMIT 1",
                    (provider, mode, remote_id),
                ).fetchone()
            finally:
                conn.close()
        return self.decode(row)

    def due(self, now: float | None = None) -> list[dict[str, Any]]:
        now = time.time() if now is None else now
        active = ("submitted", "running", "queued")
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status IN ('submitted','running') "
                    "AND remote_id IS NOT NULL AND remote_id != '' AND next_check_at<=? "
                    "ORDER BY next_check_at LIMIT 20", (now,),
                ).fetchall()
            finally:
                conn.close()
        return [self.decode(row) for row in rows if row is not None]  # type: ignore[misc]

    def next_wait(self) -> float:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT MIN(next_check_at) AS t FROM jobs WHERE status IN ('submitted','running') "
                    "AND remote_id IS NOT NULL AND remote_id != ''"
                ).fetchone()
            finally:
                conn.close()
        if row is None or row["t"] is None:
            return 5.0
        return max(0.05, min(5.0, float(row["t"]) - time.time()))
