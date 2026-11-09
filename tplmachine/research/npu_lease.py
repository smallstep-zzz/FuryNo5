"""Kernel-blocking lease for queued research, using the runtime's canonical lock."""
from contextlib import contextmanager
import fcntl,os,time


def canonical_path():
    from fxbex.settings import lock_path
    return lock_path()


@contextmanager
def npu_lease():
    start=time.monotonic()
    if os.environ.get('FXBEX_NPU_LOCK_FD') is not None:
        fd=os.dup(int(os.environ['FXBEX_NPU_LOCK_FD']))
        try:
            actual,expected=os.fstat(fd),canonical_path().stat()
            if (actual.st_dev,actual.st_ino)!=(expected.st_dev,expected.st_ino):
                raise RuntimeError('inherited NPU lease differs from canonical lock')
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield {'fd':fd,'wait_s':time.monotonic()-start,'source':'inherited scheduler lease'}
        finally:os.close(fd)
        return
    path=canonical_path();path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as handle:
        # Blocking flock is a kernel completion wait, not a polling/retry loop.
        fcntl.flock(handle,fcntl.LOCK_EX)
        yield {'fd':handle.fileno(),'wait_s':time.monotonic()-start,'source':'canonical kernel lease'}
