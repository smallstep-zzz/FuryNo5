"""Event-driven handoff from owned background work; no LLM/status polling."""
import contextlib
import ctypes
import os
from pathlib import Path
import select
import time
from tplmachine.io import read_json, InputError


def ready(state):
    state=Path(state);active=read_json(state).get('active')
    activity=state.parent/'activity.json'
    idle=activity.exists() and read_json(activity).get('phase')=='waiting_for_new_catalog_or_rules'
    return active, idle


def wait_ready(state, deadline):
    active,idle=ready(state)
    if active or idle:return
    if os.name!='posix' or not Path('/proc').exists():raise InputError('Linux event handoff required')
    libc=ctypes.CDLL(None,use_errno=True);fd=libc.inotify_init1(os.O_CLOEXEC)
    if fd<0:raise OSError('inotify unavailable')
    try:
        if libc.inotify_add_watch(fd,os.fsencode(Path(state).parent),0x100|0x80|0x8)<0:raise OSError('cannot watch state')
        while True:
            active,idle=ready(state)
            if active or idle:return
            remaining=deadline-time.monotonic()
            if remaining<=0 or not select.select([fd],[],[],remaining)[0]:raise InputError('background handoff deadline; no device test started')
            os.read(fd,65536)
    finally:os.close(fd)


@contextlib.contextmanager
def owned_window(job,state):
    from tplmachine.research.isolation import pause_background
    from tplmachine.research.jobs import wait
    if (Path(job)/'result.json').exists():
        yield {'paused':False,'reason':'owned supervisor already completed'}
        return
    deadline=time.monotonic()+900
    for _ in range(3):
        wait_ready(state,deadline)
        with pause_background(job) as paused:
            active,idle=ready(state)
            if not active and not idle:continue  # Producer crossed an atomic phase boundary; resume first.
            if active:wait(Path(active)/'job')
            yield dict(paused,drained_wave=active,background_resumes_after_exit=True)
            return
    raise InputError('background changed phase three times; no performance window entered')
