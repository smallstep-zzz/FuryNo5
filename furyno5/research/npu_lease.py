"""Kernel-blocking lease for queued research, using the runtime's canonical lock."""
from contextlib import contextmanager
import fcntl,os,time,re,subprocess,errno


def process_owners(text):
    """Parse the public SMI table conservatively, including an empty table."""
    if 'PID' not in text or 'NPU core' not in text:
        raise BlockingIOError(errno.EBUSY,'unrecognized SMI process mapping; exclusivity unknown')
    owners=set()
    for row in text.splitlines():
        if not row.startswith('|') or re.match(r'^\|\s*PID\s*\|',row):
            continue
        match=re.match(r'^\|\s*(\d+)\s*\|\s*npu\d+:',row)
        if not match:
            raise BlockingIOError(errno.EBUSY,'unrecognized SMI process row; exclusivity unknown')
        owners.add(int(match.group(1)))
    return sorted(owners-{os.getpid()})


def external_owners():
    """Conservative host-wide check: native servers may ignore our file lock."""
    try:
        text=subprocess.check_output(['furiosa-smi','ps'],text=True,timeout=10)
    except (OSError,subprocess.SubprocessError) as exc:
        raise BlockingIOError(errno.EBUSY,'SMI process mapping unavailable; exclusivity unknown') from exc
    return process_owners(text)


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
        owners=external_owners()
        if owners:raise BlockingIOError(errno.EBUSY,'external NPU owners bypass canonical lease: '+','.join(map(str,owners)))
        yield {'fd':handle.fileno(),'wait_s':time.monotonic()-start,'source':'canonical kernel lease'}
