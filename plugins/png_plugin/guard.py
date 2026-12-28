"""Fail-closed file guards for snapshots and verified PNG candidates.

The caller owns the candidate and verifies its PNG contents. There is no
portable compare-and-rename syscall: recheck the names immediately before
replacement while keeping the actual files and directory handles pinned.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import hmac
import os
from pathlib import Path
import stat
import sys


class UnsafeFile(Exception):
    """An object changed, was busy, or could not be protected safely."""


@contextmanager
def _checked():
    try:
        yield
    except (OSError, ValueError, OverflowError, NotImplementedError) as exc:
        raise UnsafeFile(str(exc)) from exc


def _absolute(path):
    path = Path(path)
    if '..' in path.parts:
        raise UnsafeFile('Parent traversal is not allowed')
    path = path.absolute()  # Never resolve through a link before checking it.
    if not path.name:
        raise UnsafeFile('Expected a file')
    if os.name == 'nt':
        if len(path.drive) != 2 or path.drive[1] != ':' or path.is_reserved():
            raise UnsafeFile('Expected a local disk path')
        if any(':' in part or part.endswith((' ', '.')) for part in path.parts[1:]):
            raise UnsafeFile('Ambiguous Windows path')
    return path


def _identity(info, directory=False):
    if not info.st_ino or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise UnsafeFile('Missing file identity or reparse point')
    if directory:
        if not stat.S_ISDIR(info.st_mode):
            raise UnsafeFile('Non-directory or symbolic link in parent path')
    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise UnsafeFile('Expected a single-link regular file')
    return info.st_dev, info.st_ino


def _stamp(info):
    return (*_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _parents(path):
    return tuple((_dir, _identity(_dir.lstat(), True)) for _dir in reversed(path.parents))


def _version(parents, info):
    return '/'.join(f'{dev:x}:{ino:x}' for _, (dev, ino) in parents) + '/' + ':'.join(map(str, _stamp(info)))


def version(path: Path) -> str:
    """Cheap scan token. Not a content fingerprint and never sufficient to publish."""
    with _checked():
        path = _absolute(path)
        return _version(_parents(path), path.lstat())


if os.name == 'nt':
    import ctypes as ct
    from ctypes import wintypes as wt
    import msvcrt

    _kernel = ct.WinDLL('kernel32', use_last_error=True)
    _create = _kernel.CreateFileW
    _create.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE]
    _create.restype = wt.HANDLE
    _lock = _kernel.LockFileEx
    _lock.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.LPVOID]
    _lock.restype = wt.BOOL
    _set_info = _kernel.SetFileInformationByHandle
    _set_info.argtypes = [wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD]
    _set_info.restype = wt.BOOL
    _set_time = _kernel.SetFileTime
    _set_time.argtypes = [wt.HANDLE] + [ct.POINTER(wt.FILETIME)] * 3
    _set_time.restype = wt.BOOL
    _kernel.CloseHandle.argtypes = [wt.HANDLE]
    _kernel.CloseHandle.restype = wt.BOOL

    class _Rename(ct.Structure):
        _fields_ = [('flags', wt.DWORD), ('root', wt.HANDLE), ('length', wt.DWORD), ('name', wt.WCHAR * 1)]

    def _win_open(path, mode):
        # Directories deny delete sharing. Sources deny write sharing, and
        # permit delete sharing only when replacing that open target.
        access, share, disposition, flags = {
            'dir': (0x80, 3, 3, 0x02000000),
            'read': (0x80000000, 1, 3, 0),
            'replace': (0x80000000, 5, 3, 0),
            'candidate': (0x80010100, 1, 3, 0),
            'new': (0x40000000, 0, 1, 0),
        }[mode]
        handle = _create(str(path), access, share, None, disposition, flags | 0x00200000, None)
        if handle == wt.HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, os.O_BINARY | (os.O_WRONLY if mode == 'new' else os.O_RDONLY))
        except BaseException:
            _kernel.CloseHandle(handle)
            raise

    def _protect(fd):
        # LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY. Close releases it.
        overlapped = ct.create_string_buffer(32)
        if not _lock(msvcrt.get_osfhandle(fd), 3, 0, 0xffffffff, 0xffffffff, overlapped):
            raise ct.WinError(ct.get_last_error())

    def _check_protection(fd):
        pass  # Mandatory Windows sharing mode is in force until close.

    def _times(fd, info):
        def filetime(ns):
            ticks = ns // 100 + 116444736000000000
            return wt.FILETIME(ticks & 0xffffffff, ticks >> 32)
        stamps = [filetime(ns) for ns in (getattr(info, 'st_birthtime_ns', info.st_ctime_ns),
                                         info.st_atime_ns, info.st_mtime_ns)]
        if not _set_time(msvcrt.get_osfhandle(fd), *(ct.byref(t) for t in stamps)):
            raise ct.WinError(ct.get_last_error())

    def _rename(fd, src, dst, src_dir, dst_dir):
        # FileRenameInfoEx, REPLACE_IF_EXISTS | POSIX_SEMANTICS. This permits
        # the destination to stay open under our lock. Never retry unlocked.
        name = str(dst).encode('utf-16-le')
        buf = ct.create_string_buffer(ct.sizeof(_Rename) + len(name))
        header = _Rename.from_buffer(buf)
        header.flags = 3
        header.length = len(name)
        ct.memmove(ct.addressof(buf) + _Rename.name.offset, name, len(name))
        if not _set_info(msvcrt.get_osfhandle(fd), 22, buf, len(buf)):
            raise ct.WinError(ct.get_last_error())

elif sys.platform.startswith('linux'):
    import fcntl
    import subprocess

    def _protect(fd):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A read lease also rejects writers that ignore advisory locks. Acquire
        # on the same open file description in a short-lived isolated process:
        # any lease-break SIGIO targets only the helper, never the host process.
        code = ('import fcntl,os,signal,sys; fd=int(sys.argv[1]); '
                'signal.signal(signal.SIGIO,signal.SIG_IGN); '
                'fcntl.fcntl(fd,fcntl.F_SETOWN,os.getpid()); '
                'fcntl.fcntl(fd,fcntl.F_SETLEASE,fcntl.F_RDLCK)')
        try:
            subprocess.run([sys.executable, '-I', '-B', '-S', '-c', code, str(fd)],
                           pass_fds=(fd,), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5, check=True)
        except subprocess.SubprocessError as exc:
            raise UnsafeFile('Linux read lease unavailable or file busy') from exc
        _check_protection(fd)

    def _check_protection(fd):
        if fcntl.fcntl(fd, fcntl.F_GETLEASE) != fcntl.F_RDLCK:
            raise UnsafeFile('Linux read lease broken')

    def _times(fd, info):
        os.fchmod(fd, stat.S_IMODE(info.st_mode) & 0o777)
        os.utime(fd, ns=(info.st_atime_ns, info.st_mtime_ns))

    def _rename(fd, src, dst, src_dir, dst_dir):
        os.replace(src.name, dst.name, src_dir_fd=src_dir, dst_dir_fd=dst_dir)


def _directory(stack, parents):
    parent_fd = None
    for directory, identity in parents:
        if os.name == 'nt':
            fd = _win_open(directory, 'dir')
        elif sys.platform.startswith('linux'):
            fd = os.open(directory.name if parent_fd is not None else directory,
                         os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        else:
            raise UnsafeFile('Unsupported file locking platform')
        stack.callback(os.close, fd)
        if identity != _identity(os.fstat(fd), True):
            raise UnsafeFile('Parent directory changed')
        parent_fd = fd
    return parent_fd


def _open(stack, path, parent_fd, mode):
    if os.name == 'nt':
        fd = _win_open(path, mode)
    else:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL if mode == 'new' else os.O_RDONLY
        fd = os.open(path.name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=parent_fd)
    stack.callback(os.close, fd)
    _identity(os.fstat(fd))
    if mode != 'new':
        _protect(fd)
    return fd


def _confirm(path, fd, expected):
    if version(path) != expected or _stamp(os.fstat(fd)) != _stamp(path.lstat()):
        raise UnsafeFile('File or parent changed')
    _check_protection(fd)


def _stream(fd, dest=None):
    result = hashlib.sha256()
    while block := os.read(fd, 1024 * 1024):
        result.update(block)
        if dest is not None:
            pending = memoryview(block)
            while pending:
                written = os.write(dest, pending)
                if written <= 0:
                    raise UnsafeFile('Short snapshot write')
                pending = pending[written:]
    return result.hexdigest()


def snapshot(path: Path, dest: Path, expected: str) -> str:
    """Copy a locked source into a new, caller-owned temporary file."""
    with _checked(), ExitStack() as stack:
        path, dest = _absolute(path), _absolute(dest)
        source_dir = _directory(stack, _parents(path))
        dest_parents = _parents(dest)
        dest_dir = _directory(stack, dest_parents)
        if version(path) != expected:
            raise UnsafeFile('Source changed before snapshot')
        source = _open(stack, path, source_dir, 'read')
        _confirm(path, source, expected)
        output = _open(stack, dest, dest_dir, 'new')
        digest = _stream(source, output)
        os.fsync(output)
        if (_parents(dest) != dest_parents or _identity(os.fstat(output)) != _identity(dest.lstat())
                or os.fstat(output).st_size != os.fstat(source).st_size):
            raise UnsafeFile('Snapshot target changed')
        _confirm(path, source, expected)
        return digest


def publish(path: Path, candidate: Path, expected: str, digest: str, *,
            candidate_digest: str | None = None) -> None:
    """Publish a verified smaller candidate only if the locked source still matches."""
    with _checked(), ExitStack() as stack:
        path, candidate = _absolute(path), _absolute(candidate)
        source_dir = _directory(stack, _parents(path))
        candidate_parents = _parents(candidate)
        candidate_dir = _directory(stack, candidate_parents)
        candidate_version = version(candidate)
        if version(path) != expected:
            raise UnsafeFile('Source changed before publish')
        source = _open(stack, path, source_dir, 'replace')
        output = _open(stack, candidate, candidate_dir, 'candidate')
        _confirm(path, source, expected)
        _confirm(candidate, output, candidate_version)
        info, new = os.fstat(source), os.fstat(output)
        if info.st_dev != new.st_dev or not 0 < new.st_size < info.st_size:
            raise UnsafeFile('Expected smaller nonempty candidate on same device')
        if not info.st_mode & stat.S_IWUSR:
            raise UnsafeFile('Read-only source')
        if candidate_digest is not None and not hmac.compare_digest(_stream(output), candidate_digest):
            raise UnsafeFile('Candidate fingerprint changed')
        if not hmac.compare_digest(_stream(source), digest):
            raise UnsafeFile('Source fingerprint changed')
        _times(output, info)
        _confirm(candidate, output, _version(candidate_parents, os.fstat(output)))
        _confirm(path, source, expected)
        _rename(output, candidate, path, candidate_dir, source_dir)
