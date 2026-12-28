"""Process-owned locks for the task database directory and local session files."""
from __future__ import annotations

from contextlib import ExitStack
import errno
import os
from pathlib import Path
import stat

from .task_store import default_task_db


class StudioBusy(RuntimeError):
    pass


def _lock(fd: int) -> None:
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


class StudioLock(ExitStack):
    """Never unlink a lock file. Its handle, not its contents, owns the lock."""

    def __init__(self, root: Path, port: int | None = None) -> None:
        super().__init__()
        state = default_task_db().resolve().parent
        state.mkdir(parents=True, exist_ok=True)
        try:
            for directory in dict.fromkeys((state, root.resolve())):
                path = directory / '.banana-studio.lock'
                flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
                fd = os.open(path, flags, 0o600)
                self.callback(os.close, fd)
                metadata = os.fstat(fd)
                if path.is_symlink() or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink > 1:
                    raise OSError(f'锁文件必须是独立的普通文件 ({path})')
                try:
                    _lock(fd)
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    # Byte zero is mandatory-locked on Windows. The remaining
                    # bytes only suggest a loopback port, never an arbitrary URL.
                    os.lseek(fd, 1, os.SEEK_SET)
                    hint = os.read(fd, 6)
                    url = (f' http://127.0.0.1:{int(hint)}' if hint.isdigit()
                           and 0 < int(hint) <= 65535 else '')
                    raise StudioBusy(f'目录已由 Banana Studio 占用 ({directory})。'
                                     f'请打开已运行的服务{url}，或先退出旧实例。') from None
                os.lseek(fd, 1, os.SEEK_SET)
                os.write(fd, str(port or 0).encode('ascii'))
                os.ftruncate(fd, os.lseek(fd, 0, os.SEEK_CUR))
        except BaseException:
            self.close()
            raise
