"""Server-side five-minute completion gate; never treat a safe stop as success."""
import argparse, fcntl, json, os, sys, time
from pathlib import Path
from ..io import read_json, write_json, InputError
from .jobs import launch


def completion(root):
    root = Path(root)
    if not (root/'collection_manifest.json').exists():
        return {'ready': False, 'reason': 'manifest_missing'}
    if (root/'STOP.json').exists() and read_json(root/'STOP.json').get('stop') is True:
        return {'ready': False, 'reason': 'manual_or_handoff_stop'}
    result = read_json(root/'result.json') if (root/'result.json').exists() else {}
    models = [m for m in read_json(root/'collection_manifest.json')['models']
              if m.get('admission') == 'allowed' and m.get('split') != 'final_test']
    missing = []
    for item in models:
        path = root/'dataset/models'/item['repo'].replace('/', '--')/'complete.json'
        row = read_json(path) if path.exists() else {}
        if (row.get('model') != item['repo'] or row.get('status') != 'processed'
                or row.get('remaining_candidates') != 0):
            missing.append(item['repo'])
    summary = {'ready': False, 'total': len(models), 'completed': len(models)-len(missing),
               'remaining': len(missing), 'first_incomplete': missing[:3],
               'collection_status': result.get('status')}
    if not models or missing or result.get('status') != 'queue_exhausted':
        return dict(summary, reason='not_all_models_finished')
    lock = root/'campaign.lock'
    if not lock.exists():
        return dict(summary, reason='campaign_lock_missing')
    with lock.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(summary, reason='collector_still_running')
    return dict(summary, ready=True, reason='all_models_complete_and_collector_exited')


def tick(predecessor, output, command):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'handoff.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        job = output/'jobs/pretrained26'
        if (job/'request.json').exists():
            return {'status': 'already_dispatched', 'job': str(job)}
        if (output/'STOP.json').exists() and read_json(output/'STOP.json').get('stop'):
            return {'status': 'stopped_by_request'}
        state = completion(predecessor)
        report = {'status': 'waiting', 'checked_unix': time.time(), **state}
        if state['ready']:
            receipt = launch(job, command)
            report.update(status='dispatched', command=command, **receipt)
        write_json(output/'handoff.json', report)
        return report


def run(predecessor, output, command, interval=300):
    if interval < 1 or not command:
        raise InputError('positive interval and explicit command required')
    while True:
        try:
            state = tick(predecessor, output, command)
        except Exception as exc:
            # Preserve diagnostics and wait for repair; never launch after a bad read.
            state = {'status': 'waiting_for_repair', 'error': type(exc).__name__,
                     'message': str(exc)[:1500], 'checked_unix': time.time()}
            write_json(Path(output)/'handoff.json', state)
        if state['status'] in ('dispatched', 'already_dispatched', 'stopped_by_request'):
            return state
        time.sleep(interval)  # machine-side timer, survives SSH disconnect


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predecessor'); p.add_argument('output')
    p.add_argument('--interval', type=int, default=300)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    print(json.dumps(run(a.predecessor, a.output, command, a.interval)))


if __name__ == '__main__':
    main()
