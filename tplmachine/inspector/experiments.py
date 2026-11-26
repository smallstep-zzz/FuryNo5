"""Bounded projections of host-registered background experiments, never raw logs."""
import hashlib
import json
from pathlib import Path


def read_small(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError('Experiment receipt must be a regular JSON file <=64 KiB')
    value = json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    if not isinstance(value, dict):
        raise ValueError('Experiment receipt must be a JSON object')
    return value


def snapshot(data, model_path=None, since=None):
    rows = []
    for path in sorted((Path(data)/'experiments').glob('*-registration.json'))[:40]:
        try:
            registration = read_small(path)
            if registration.get('schema') != 'furyfast.experiment.v1':
                continue
            if model_path and model_path not in registration.get('packages', []):
                continue
            status_path = Path(registration['status_path'])
            if not status_path.is_absolute():
                continue
            status = read_small(status_path)
            row = {key: str(status[key])[:400] for key in
                   ('phase', 'updated_at', 'deadline_utc', 'error', 'finished_at') if key in status}
            row.update(id=str(registration['id'])[:80], label=str(registration['label'])[:120],
                       scope=str(registration['scope'])[:400], acceptance='Pending explicit evidence review; incumbent retained')
            row['variants'] = [{key: str(item[key])[:120] for key in ('units', 'status')
                                if key in item and isinstance(item[key], (str, int, bool))}
                               for item in status.get('variants', [])[:12] if isinstance(item, dict)]
            rows.append(row)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    revision = hashlib.sha256(raw.encode()).hexdigest()[:20]
    if since == revision:
        return {'rev': revision, 'unchanged': True}
    return {'schema': 'furyfast.experiments.v1', 'rev': revision, 'experiments': rows}
