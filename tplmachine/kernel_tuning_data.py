"""Train a proposal-ordering prior from paired, measured EDF replays."""

from collections import defaultdict
from math import isfinite, log, log1p, prod
from pathlib import Path
import hashlib
import json
import re
import socket
import sqlite3
from statistics import median
import tempfile

from .io import canonical, digest, file_digest, read_json, write_json


PROTOCOL = 'isolated-edf-pair-v1'
MODEL_SCHEMA = 'furyno5.kernel-pair-prior.v2'
_KINDS = ('fp32_contraction', 'pointwise', 'layout')
_LABELS = ('fp32_fused', 'fp32_materialized', 'flat_fp32_pointwise', 'simplified_layout')
_OPERATIONS = ('add', 'sub', 'mul')
_MIN_TRAIN_GROUPS = 16
_MIN_HELDOUT_GROUPS = 8
_FEATURE_COUNT = len(_KINDS) + len(_LABELS) + len(_OPERATIONS) + 11
_CATEGORY_FEATURES = _FEATURE_COUNT - 11


def measurement_scope(plan):
    """Distinguish SDK, compiler, board/clock configuration, and protocol."""
    from .torch_backend import environment

    observed = environment()
    devices = observed['devices']
    if not devices or any(not device.get('device_uuid') for device in devices):
        raise ValueError('device identity unavailable for kernel timing data')
    return {
        'protocol': PROTOCOL,
        'host': socket.gethostname(),
        'visible_devices': devices,
        'sdk_packages': observed['packages'],
        'plan_compatibility': plan['compatibility'],
        'compiler_identity': plan['compiler_identity'],
        'device_config': plan['device_config'],
        'screen_source_sha256': file_digest(Path(__file__).with_name('kernel_tuning.py')),
        'scope': 'resident inputs to synchronized resident outputs; paired alternating order',
    }


def _features(recipe, proposal):
    kind = recipe['kind']
    label = proposal['label']
    if kind not in _KINDS or label not in _LABELS:
        raise ValueError('unsupported kernel pair feature')
    shapes = [spec['shape'] for spec in recipe['specs']]
    x = shapes[0]
    attrs = recipe['attrs']
    operations = attrs.get('operations', ())
    candidate_ops = proposal['attrs'].get('operations', ())
    m, k = x[-2:] if kind == 'fp32_contraction' else (0, 0)
    n = shapes[1][-1] if kind == 'fp32_contraction' else 0
    batch = prod(x[:-2]) if kind == 'fp32_contraction' else 0
    return [
        *(int(kind == value) for value in _KINDS),
        *(int(label == value) for value in _LABELS),
        *(int(attrs.get('operation') == value) for value in _OPERATIONS),
        *(log1p(value) for value in (
            len(x), sum(prod(shape) for shape in shapes), x[-1], m, n, k, batch,
            len(operations), len(candidate_ops), sum(op['op'] == 'permute' for op in operations),
            sum(op['op'] in ('clone', 'contiguous') for op in operations),
        )),
    ]


def _samples(values):
    values = list(values)
    if not 5 <= len(values) <= 128 or any(
        type(value) not in (int, float) or not 0 < value < 86400 for value in values
    ):
        raise ValueError('expected 5–128 finite, positive kernel latency samples in seconds')
    return values


def pair_trace_digest(raw):
    """Require an official completed NPU task for every numeric check."""
    events = json.loads(raw).get('traceEvents')
    if not isinstance(events, list):
        raise ValueError('official NPU trace has no events')
    markers = {'kernel_tuning::baseline', 'kernel_tuning::candidate'}
    indexed = {f'{marker}::{index}' for marker in markers for index in range(2)}
    spans, tasks = defaultdict(list), defaultdict(list)
    for event in events:
        name = event.get('name', '')
        if not isinstance(name, str):
            continue
        if 'run_by_cpu' in name:
            raise ValueError('CPU fallback observed in isolated pair')
        if event.get('ph') != 'X':
            continue
        ts, duration = event.get('ts'), event.get('dur')
        if (type(ts) not in (int, float) or not isfinite(ts)
                or type(duration) not in (int, float) or not 0 < duration < 2**53):
            continue
        if name in markers | indexed:
            spans[name].append((ts, ts + duration))
        _, separator, marker = name.partition('::Task::')
        if separator and marker in markers | indexed:
            tasks[marker].append(ts)
    if indexed & (spans.keys() | tasks.keys()):
        # Unique propagated labels correlate calls without comparing host and
        # device clocks. Each call still needs its own completed SDK Task.
        valid = all(len(spans[marker]) == 1 and tasks[marker] for marker in indexed)
    else:
        # Keep existing receipts readable under their original evidence rules.
        valid = all(len(spans[marker]) == 2 and all(
            any(start <= ts <= end for ts in tasks[marker]) for start, end in spans[marker]
        ) for marker in markers)
    if not valid:
        raise ValueError('official NPU trace is missing an isolated validation call')
    return hashlib.sha256(raw).hexdigest()


def _target(baseline, candidate):
    if len(baseline) != len(candidate):
        raise ValueError('the baseline and candidate need equally sized timing sets')
    for samples in (baseline, candidate):
        center = median(samples)
        if median(abs(value - center) for value in samples) > .20 * center:
            raise ValueError('unstable timing bracket')
    return median(log(left) - log(right) for left, right in zip(baseline, candidate))


def _domain_key(features):
    return ''.join(str(value) for value in features[:_CATEGORY_FEATURES])


def _training_domains(train):
    domains = defaultdict(list)
    for features, _ in train:
        domains[_domain_key(features)].append(features[_CATEGORY_FEATURES:])
    return {key: [[min(column), max(column)] for column in zip(*rows)]
            for key, rows in domains.items() if len(rows) >= 3}


def _in_domain(features, domains):
    domain = domains.get(_domain_key(features))
    return domain is not None and all(low <= value <= high for (low, high), value in
                                      zip(domain, features[_CATEGORY_FEATURES:], strict=True))


def _db(directory):
    conn = sqlite3.connect(Path(directory) / 'kernel-pairs.sqlite3', timeout=30)
    try:
        with conn:
            conn.execute('CREATE TABLE IF NOT EXISTS kernel_pairs (id TEXT PRIMARY KEY, '
                         'scope_id TEXT NOT NULL, payload TEXT NOT NULL)')
            conn.execute('CREATE INDEX IF NOT EXISTS kernel_pair_scope ON kernel_pairs(scope_id)')
    except BaseException:
        conn.close()
        raise
    return conn


def _save_trace(directory, raw, fingerprint):
    proof = Path('proofs') / (fingerprint + '.json')
    output = Path(directory) / proof
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.is_file() or file_digest(output) != fingerprint:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(raw)
                stream.close()
                temp.replace(output)
            finally:
                temp.unlink(missing_ok=True)
    return proof.as_posix()


def record_pair(directory, *, scope, recipe, proposal, baseline_sha256, candidate_sha256,
                baseline_samples_s, candidate_samples_s, trace_path):
    """Append one successful numerical/timing screen. Duplicate receipts are ignored.

    Call after numeric, output ABI, and no-fallback validation. Preserve the
    original trace beside its measurements so labels can be re-admitted.
    """
    if scope.get('protocol') != PROTOCOL:
        raise ValueError('incompatible measurement protocol')
    hashes = (baseline_sha256, candidate_sha256)
    if (any(not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None for value in hashes)
            or baseline_sha256 == candidate_sha256 or recipe['edf_sha256'] != baseline_sha256):
        raise ValueError('baseline and candidate require distinct, recipe-bound EDF hashes')
    baseline = _samples(baseline_samples_s)
    candidate = _samples(candidate_samples_s)
    if len(baseline) != len(candidate):
        raise ValueError('the baseline and candidate need equally sized timing sets')
    raw = Path(trace_path).read_bytes()
    trace_sha256 = pair_trace_digest(raw)
    features = _features(recipe, proposal)
    group = digest({'kind': recipe['kind'], 'specs': recipe['specs'],
                    'operation': recipe['attrs'].get('operation')})
    exact_pair = digest({'recipe': recipe, 'proposal': proposal, 'candidate_sha256': candidate_sha256})
    scope_id = digest(scope)
    identifier = digest({'scope': scope_id, 'pair': exact_pair, 'trace': trace_sha256,
                         'baseline_samples_s': baseline, 'candidate_samples_s': candidate})
    payload = {
        'scope': scope, 'group': group, 'pair': exact_pair, 'recipe': recipe, 'proposal': proposal,
        'features': features, 'baseline_sha256': baseline_sha256, 'candidate_sha256': candidate_sha256,
        'baseline_samples_s': baseline, 'candidate_samples_s': candidate,
        'trace': _save_trace(directory, raw, trace_sha256), 'trace_sha256': trace_sha256,
    }
    conn = _db(directory)
    try:
        with conn:
            conn.execute('INSERT OR IGNORE INTO kernel_pairs VALUES (?, ?, ?)',
                         (identifier, scope_id, canonical(payload)))
    finally:
        conn.close()
    return identifier


def train_pairs(directory, output, *, scope):
    """Fit FuryBoost on CPU and save a model only if held-out MAE improves."""
    if scope.get('protocol') != PROTOCOL:
        raise ValueError('incompatible measurement protocol')
    if not (Path(directory) / 'kernel-pairs.sqlite3').is_file():
        raise FileNotFoundError(f'No measured kernel data in {directory}')
    pairs = defaultdict(list)
    excluded = 0
    conn = _db(directory)
    try:
        for receipt_id, raw in conn.execute('SELECT id, payload FROM kernel_pairs WHERE scope_id = ? ORDER BY id',
                                             (digest(scope),)):
            row = json.loads(raw)
            try:
                trace_path = Path(directory) / row['trace']
                if pair_trace_digest(trace_path.read_bytes()) != row['trace_sha256']:
                    raise ValueError('trace changed')
                baseline = _samples(row['baseline_samples_s'])
                candidate = _samples(row['candidate_samples_s'])
                target = _target(baseline, candidate)
                features = _features(row['recipe'], row['proposal'])
            except (OSError, KeyError, ValueError, TypeError):
                excluded += 1
                continue
            pairs[row['group'], row['pair']].append((features, target, receipt_id))
    finally:
        conn.close()

    train, heldout = [], []
    train_groups, heldout_groups = set(), set()
    for (group, _), rows in sorted(pairs.items()):
        vector = rows[0][0]
        label = median(row[1] for row in rows)
        # Group IDs are content hashes. Stable buckets keep a group in the same split across fits.
        if int(group[:8], 16) % 4 == 0:
            heldout.append((group, vector, label))
            heldout_groups.add(group)
        else:
            train.append((vector, label))
            train_groups.add(group)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    result = {
        'schema': MODEL_SCHEMA, 'scope': scope, 'feature_count': _FEATURE_COUNT,
        'train_groups': len(train_groups), 'heldout_groups': len(heldout_groups),
        'train_pairs': len(train), 'heldout_pairs': len(heldout), 'excluded_receipts': excluded,
        'dataset_sha256': digest(sorted(row[2] for rows in pairs.values() for row in rows)),
    }
    if len(train_groups) < _MIN_TRAIN_GROUPS or len(heldout_groups) < _MIN_HELDOUT_GROUPS:
        result['status'] = 'insufficient_data'
    else:
        try:
            from furyboost import FuryBoostRegressor, __version__
        except ImportError:
            result['status'] = 'furyboost_unavailable'
        else:
            train_x, train_y = zip(*train)
            domains = _training_domains(train)
            covered = [(group, x, y) for group, x, y in heldout if _in_domain(x, domains)]
            covered_groups = len({group for group, _, _ in covered})
            result.update(furyboost_version=__version__, scored_heldout_pairs=len(covered),
                          scored_heldout_groups=covered_groups, status='no_heldout_gain')
            if covered:
                _, test_x, test_y = zip(*covered)
                model = FuryBoostRegressor(n_estimators=32, max_depth=3, backend='numpy')
                model.fit(train_x, train_y)
                predictions = model.predict(test_x)
                error = sum(abs(float(a) - b) for a, b in zip(predictions, test_y)) / len(test_y)
                constant = median(train_y)
                constant_error = sum(abs(constant - value) for value in test_y) / len(test_y)
                if isfinite(error):
                    result.update(heldout_mae=error, constant_mae=constant_error)
                    if covered_groups >= _MIN_HELDOUT_GROUPS and error < constant_error:
                        model_path = output / 'furyboost.json'
                        model.save(model_path)
                        result.update(status='fitted', model_sha256=file_digest(model_path), domains=domains)
    write_json(output / 'prior.json', result)
    return result


def load_ranker(output, *, scope):
    """Return the compatible optional prior, or None for normal heuristic ranking."""
    output = Path(output)
    try:
        result = read_json(output / 'prior.json')
        if (result['schema'] != MODEL_SCHEMA or result['status'] != 'fitted'
                or result['feature_count'] != _FEATURE_COUNT
                or digest(result['scope']) != digest(scope)):
            return None
        from furyboost import FuryBoostRegressor, __version__

        path = output / 'furyboost.json'
        if result['furyboost_version'] != __version__ or file_digest(path) != result['model_sha256']:
            return None
        domains = result['domains']
        model = FuryBoostRegressor.load(path)
    except (OSError, KeyError, TypeError, ValueError, ImportError):
        return None

    def rank(recipe, proposal):
        features = _features(recipe, proposal)
        if not _in_domain(features, domains):
            return None
        score = float(model.predict([features])[0])
        return score if isfinite(score) else None

    return rank
