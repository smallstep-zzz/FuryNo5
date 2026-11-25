"""Retain CLI identity for an unchanged executable, SDK and launch environment."""
import os
from pathlib import Path
import shutil
import subprocess
from threading import RLock

_cache = {}
_lock = RLock()
_ENV = ('PATH', 'LD_LIBRARY_PATH', 'LD_PRELOAD', 'PYTHONPATH', 'PYTHONHOME')


def _file_identity(path):
    stat = path.stat()
    return (str(path), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns, stat.st_mode)


def compiler_version_text(sdk_versions):
    """Skip only repeated --version subprocesses, never artifact/ABI validation.

    The process-local cache is bounded. Replacing/updating the executable,
    selecting another PATH target, changing SDK package versions or the launch
    environment queries the compiler again. A missing executable is not cached.
    """
    command = shutil.which('furiosa-tcc')
    if command is None:
        return subprocess.check_output(['furiosa-tcc', '--version'], text=True, timeout=15).strip()
    path = Path(command).resolve(strict=True)
    identity = _file_identity(path)
    runner = subprocess.check_output
    key = (identity, tuple(sorted(sdk_versions.items())),
           tuple(os.environ.get(name) for name in _ENV), runner)
    with _lock:
        if key in _cache:
            return _cache[key]
        value = runner([str(path), '--version'], text=True, timeout=15).strip()
        if _file_identity(path) != identity:
            raise RuntimeError('Compiler executable changed during identity query; retry with a stable installation')
        if len(_cache) >= 16:
            _cache.pop(next(iter(_cache)))
        _cache[key] = value
        return value
