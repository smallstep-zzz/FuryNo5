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
            paths = registration.get('status_paths')
            if paths is None:
                paths = [registration['status_path']]
            if not isinstance(paths, list) or not 1 <= len(paths) <= 3:
                raise ValueError('Register one to three local stage receipts')
            candidates = []
            for index, value in enumerate(paths):
                if not isinstance(value, str) or not Path(value).is_absolute():
                    raise ValueError('Absolute stage receipt required')
                candidate = Path(value)
                try:
                    candidates.append((candidate.lstat().st_mtime_ns, -index, candidate))
                except FileNotFoundError:
                    continue
            if not candidates:
                continue
            status_path = max(candidates)[2]
            status = read_small(status_path)
            row = {key: None if status[key] is None else str(status[key])[:400] for key in
                   ('phase', 'updated_at', 'deadline_utc', 'error', 'finished_at') if key in status}
            row.update(id=str(registration['id'])[:80], label=str(registration['label'])[:120],
                       scope=str(registration['scope'])[:400], acceptance='Pending explicit evidence review; incumbent retained')
            row['variants'] = [{key: str(item[key])[:120] for key in ('units', 'status')
                                if key in item and isinstance(item[key], (str, int, bool))}
                               for item in status.get('variants', [])[:12] if isinstance(item, dict)]
            profile = {}
            for name, keys in (('native_capacity', ('configured_total_tokens',)),
                               ('target', ('service_target_total_tokens', 'target_total_tokens')),
                               ('compiled_length', ('compiled_sequence_length',))):
                value = next((status[key] for key in keys if key in status), None)
                if type(value) is int and 0 < value <= 10**9:
                    profile[name] = value
            for name, key in (('cpu_validated', 'validated_cpu_total_tokens'),
                              ('npu_validated', 'validated_npu_total_tokens')):
                if isinstance(status.get(key), list):
                    profile[name] = sorted({value for value in status[key][:32]
                                            if type(value) is int and 0 < value <= 10**9})[:8]
            if profile:
                row['input_profile'] = profile
            rows.append(row)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    revision = hashlib.sha256(raw.encode()).hexdigest()[:20]
    if since == revision:
        return {'rev': revision, 'unchanged': True}
    return {'schema': 'furyfast.experiments.v1', 'rev': revision, 'experiments': rows}
