"""Gradio-free subprocess controller for the offline PNG lossless optimizer."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
WORKER_SCRIPT = ROOT / "plugins" / "png_optimizer.py"
ENGINE_MISSING_HINT = (
    "未找到 OxiPNG 引擎：请将对应平台的可执行文件放到 tools/oxipng"
    "（Windows 为 tools/oxipng.exe），或设置环境变量 OXIPNG_BIN，或将 oxipng 加入系统 PATH。"
)


def find_engine() -> str | None:
    from . import engine
    return engine._binary(None)


class PngOptimizerService:
    """Manages an opt-in offline OxiPNG worker process for the FastAPI workbench."""

    def __init__(self, app_root: Path | None = None) -> None:
        self.app_root = (app_root or Path.cwd()).resolve()
        self.lock = threading.RLock()
        self.process: subprocess.Popen[bytes] | None = None
        self.temp: tempfile.TemporaryDirectory[str] | None = None

    def active(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(
        self,
        *,
        folders: str | list[str],
        recursive: bool = True,
        unmarked: bool = False,
        reoptimize: bool = False,
        watch: bool = False,
        jobs: int = 1,
        level: int = 2,
        threshold: float = 30.0,
        hard_limit: float = 0.0,
    ) -> dict[str, Any]:
        with self.lock:
            if self.active():
                raise ValueError("已有优化任务在运行。请先终止本轮，再应用新设置。")
            if not find_engine():
                raise ValueError(ENGINE_MISSING_HINT)
            raw_lines = folders.splitlines() if isinstance(folders, str) else [str(x) for x in folders]
            roots: list[str] = []
            for line in raw_lines:
                text = line.strip().strip('"')
                if not text:
                    continue
                p = Path(text).expanduser()
                resolved = str((self.app_root / p).absolute()) if not p.is_absolute() else str(p.absolute())
                if resolved not in roots:
                    roots.append(resolved)
            if not roots or not all(Path(p).is_dir() for p in roots):
                raise ValueError("请填写存在的目录，每行一个。相对路径从 Studio 根目录开始。")
            jobs_i = int(jobs)
            level_i = int(level)
            threshold_f = float(threshold)
            hard_f = float(hard_limit) if hard_limit else 0.0
            if not 1 <= jobs_i <= 3 or not 0 <= level_i <= 6:
                raise ValueError("并行图片数为 1–3，起始等级为 0–6。")
            if threshold_f < 0 or hard_f < 0:
                raise ValueError("时间设置必须是非负数。")
            config = {
                "roots": roots,
                "recursive": bool(recursive),
                "unmarked": bool(unmarked),
                "reoptimize": bool(reoptimize),
                "interval": 30 if watch else 0,
                "jobs": jobs_i,
                "level": level_i,
                "threshold": threshold_f,
                "hard_limit": hard_f or None,
                "parent": os.getpid(),
            }
            if self.temp:
                self.temp.cleanup()
            self.temp = tempfile.TemporaryDirectory(prefix="studio-png-", ignore_cleanup_errors=True)
            folder = Path(self.temp.name)
            (folder / "settings.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
            with (folder / "worker.log").open("wb") as log:
                self.process = subprocess.Popen(
                    [sys.executable, "-B", "-X", "utf8", "-u", str(WORKER_SCRIPT.resolve()), "--worker", str(folder)],
                    cwd=self.app_root,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            return self.snapshot()

    def stop(self) -> dict[str, Any]:
        with self.lock:
            if self.active() and self.temp:
                (Path(self.temp.name) / "stop").touch()
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            default_folder = str(self.app_root / "outputs")
            eng = find_engine()
            if self.process is None or self.temp is None:
                return {
                    "active": False,
                    "state": "等待手动启动",
                    "stats": None,
                    "recent": [],
                    "log": "",
                    "default_folder": default_folder,
                    "engine_available": bool(eng),
                    "engine_hint": "" if eng else ENGINE_MISSING_HINT,
                }
            folder = Path(self.temp.name)
            rc = self.process.poll()
            stopping = (folder / "stop").exists()
            state = (
                ("正在终止" if stopping else "运行中")
                if rc is None
                else ("已终止" if stopping else "已完成" if rc == 0 else "执行异常，请查看日志")
            )
            stats: dict[str, Any] | None = None
            recent: list[dict[str, Any]] = []
            try:
                stats = json.loads((folder / "stats.json").read_text(encoding="utf-8"))
                state += (
                    " · 等待 {queued} · 运行 {running} · 优化 {optimized} · 无收益 {no_gain} · 跳过 {skipped} · 失败 {failed}"
                    .format(**stats)
                    + f" · 累计节省 {stats['saved'] / 1048576:.2f} MiB"
                )
            except (OSError, ValueError, KeyError):
                pass
            try:
                raw_recent = json.loads((folder / "recent.json").read_text(encoding="utf-8"))
                if isinstance(raw_recent, list):
                    recent = [
                        {
                            "name": Path(str(item.get("path", ""))).name,
                            "state": item.get("state", ""),
                            "level": item.get("level"),
                            "saved_mib": round(float(item.get("saved") or 0) / 1048576, 3),
                            "retries": int(item.get("retries") or 0),
                            "reason": item.get("reason", ""),
                        }
                        for item in raw_recent[:30]
                    ]
            except (OSError, ValueError):
                pass
            log_text = ""
            try:
                with (folder / "worker.log").open("rb") as log:
                    log.seek(max(0, os.fstat(log.fileno()).st_size - 16384))
                    log_text = log.read().decode("utf-8", "replace")
            except OSError:
                pass
            return {
                "active": rc is None,
                "state": state,
                "stats": stats,
                "recent": recent,
                "log": log_text,
                "default_folder": default_folder,
                "engine_available": bool(eng),
                "engine_hint": "" if eng else ENGINE_MISSING_HINT,
            }

    def close(self) -> None:
        with self.lock:
            if self.active() and self.temp:
                (Path(self.temp.name) / "stop").touch()
                try:
                    assert self.process is not None
                    self.process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    return
            if self.temp:
                self.temp.cleanup()
                self.temp = None
                self.process = None
