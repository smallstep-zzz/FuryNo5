"""Keep the best verified whole-model trial and stop between trials."""
from datetime import datetime
import errno
from math import isfinite
from pathlib import Path
import time

from .io import write_json


class _AdmissionCancelled(Exception):
    pass


def request_stop(directory):
    """Cancel this campaign, including its deadline, after the current trial."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    (directory / 'stop').touch()


def tune(directory, *, baseline, measure, propose, build, ready, until=None,
         patience=2, min_gain=0.02, poll_seconds=5):
    """Watch a baseline build, then measure and try proposals sequentially.

    ready returns False while building, True when ready, and raises on failure.
    measure returns verified latency in seconds or raises to reject the trial.
    propose receives the current winner and immutable history and returns an
    untried configuration or None. An active trial always finishes on stop.
    """
    if until is not None and until.utcoffset() is None:
        raise ValueError('until requires an explicit timezone')
    if (type(patience) is not int or patience < 1 or not 0 <= min_gain < 1
            or not isfinite(poll_seconds) or poll_seconds <= 0):
        raise ValueError('invalid campaign limits')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # One writer and a separate directory for each campaign.
    with (directory / 'started').open('x'):
        pass
    state = {'status': 'waiting', 'until': until.isoformat() if until else None,
             'best': None, 'history': []}

    def save(status):
        state['status'] = status
        write_json(directory / 'progress.json', state)
        return state

    def stop_reason():
        if (directory / 'stop').exists():
            state['until'] = None
            return 'stopped'
        if until is not None and datetime.now(until.tzinfo) >= until:
            return 'deadline'
        return None

    def seconds(artifact):
        value = float(measure(artifact))
        if not isfinite(value) or value <= 0:
            raise ValueError('measurement must be a finite positive latency')
        return value

    def when_available(operation, status, *args):
        while True:
            try:
                return operation(*args)
            except BlockingIOError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                reason = stop_reason()
                if reason:
                    raise _AdmissionCancelled(reason) from exc
                save('waiting_for_npu')
                time.sleep(poll_seconds)
                reason = stop_reason()
                if reason:
                    raise _AdmissionCancelled(reason) from exc
                save(status)

    save('waiting')
    try:
        while True:
            reason = stop_reason()
            if reason:
                return save(reason)
            if ready():
                break
            time.sleep(poll_seconds)
        save('baseline')
        state['best'] = {'config': None, 'artifact': str(baseline),
                         'seconds': when_available(seconds, 'baseline', baseline)}
        save('baseline_done')
        misses = 0
        while True:
            reason = stop_reason()
            if reason:
                return save(reason)
            if misses >= patience:
                return save('no_improvement')
            config = propose(dict(state['best']), tuple(dict(row) for row in state['history']))
            if config is None:
                return save('candidates_exhausted')
            if any(row['config'] == config for row in state['history']):
                raise ValueError('propose repeated an earlier configuration')
            trial = {'config': config}
            state['history'].append(trial)
            save('building')
            try:
                artifact = when_available(build, 'building', config, len(state['history']))
                trial['artifact'] = str(artifact)
                save('measuring')
                trial['seconds'] = when_available(seconds, 'measuring', artifact)
            except _AdmissionCancelled as exc:
                trial['status'] = 'cancelled_before_measurement'
                return save(str(exc))
            except Exception as exc:
                trial['error'] = f'{type(exc).__name__}: {exc}'[:1500]
            best = state['best']
            if 'seconds' in trial and trial['seconds'] < best['seconds'] * (1 - min_gain):
                state['best'] = dict(trial)
                misses = 0
            else:
                misses += 1
            save('round_done')
    except _AdmissionCancelled as exc:
        return save(str(exc))
    except Exception as exc:
        state['error'] = f'{type(exc).__name__}: {exc}'[:1500]
        save('failed')
        raise
