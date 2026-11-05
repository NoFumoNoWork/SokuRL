"""Serialize owned telemetry publication/read; never substitute game data."""
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path

from soku_rl.rl.source_stream import atomic_json


@contextmanager
def progress_lock(path):
    path = Path(path).resolve()
    if os.name != 'nt':
        import fcntl
        with path.with_suffix(path.suffix + '.lock').open('a+b') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)
        return
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    name = 'Local\\SokuRLFeatureProgress_' + hashlib.sha256(str(path).casefold().encode()).hexdigest()
    handle = kernel.CreateMutexW(None, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    acquired = False
    try:
        result = kernel.WaitForSingleObject(handle, 10000)
        acquired = result in (0, 0x80)
        if result == 0x80:
            raise RuntimeError(f'Abandoned telemetry writer mutex: {path}')
        if result == 0x102:
            raise TimeoutError(f'Telemetry mutex timeout: {path}')
        if result != 0:
            raise ctypes.WinError(ctypes.get_last_error())
        yield
    finally:
        if acquired:
            kernel.ReleaseMutex(handle)
        kernel.CloseHandle(handle)


def read_progress(path):
    with progress_lock(path):
        path = Path(path)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding='utf-8-sig'))


def write_progress(path, value):
    with progress_lock(path):
        atomic_json(path, value)
