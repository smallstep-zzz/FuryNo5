import json
from pathlib import Path
import sqlite3

import pytest

from tplmachine.kernel_tuning_data import PROTOCOL, _target, record_pair, train_pairs


def test_receipt_survives_moving_training_directory(tmp_path):
    source = tmp_path / 'run.trace.json'
    source.write_text(json.dumps({'traceEvents': [
        {'name': f'{prefix}kernel_tuning::{side}', 'ph': 'X', 'ts': offset, 'dur': 10}
        for side in ('baseline', 'candidate') for offset in (0, 20) for prefix in ('', 'NPU::Task::')
    ]}))
    shape = {'shape': [8, 32], 'stride': [32, 1], 'dtype': 'float32'}
    baseline = 'a' * 64
    scope = {'protocol': PROTOCOL}
    recipe = {'kind': 'pointwise', 'specs': [shape, shape], 'edf_sha256': baseline,
              'attrs': {'operation': 'add'}}
    proposal = {'label': 'flat_fp32_pointwise', 'attrs': recipe['attrs']}
    training = tmp_path / 'data'
    kwargs = dict(scope=scope, recipe=recipe, proposal=proposal, trace_path=source,
                  baseline_sha256=baseline, candidate_sha256='b' * 64,
                  baseline_samples_s=[.001] * 6, candidate_samples_s=[.0012] * 6)
    receipt = record_pair(training, **kwargs)
    assert record_pair(training, **kwargs) == receipt
    with sqlite3.connect(training / 'kernel-pairs.sqlite3') as conn:
        rows = conn.execute('SELECT payload FROM kernel_pairs').fetchall()
    row, = rows
    proof = Path(json.loads(row[0])['trace'])
    assert not proof.is_absolute()
    assert (training / proof).read_bytes() == source.read_bytes()

    source.unlink()
    moved = training.rename(tmp_path / 'moved')
    status = train_pairs(moved, tmp_path / 'prior', scope=scope)
    assert status['status'] == 'insufficient_data'
    assert status['train_pairs'] + status['heldout_pairs'] == 1
    assert status['excluded_receipts'] == 0


def test_label_uses_paired_timings_and_rejects_unstable_samples():
    assert _target([1, 1, 1, 1, 1, 7], [2, 2, 2, 2, 2, 1]) == pytest.approx(-.69314718056)
    with pytest.raises(ValueError, match='unstable'):
        _target([1, 1, 1, 10, 10, 10], [1] * 6)


def test_indexed_trace_correlates_each_call_across_clock_domains():
    from tplmachine.kernel_tuning_data import pair_trace_digest

    events = []
    for side in ('baseline', 'candidate'):
        for index in range(2):
            marker = f'kernel_tuning::{side}::{index}'
            events.append(dict(name=marker, ph='X', ts=2000, dur=10))
            events.append(dict(name=f'npu0::Task::{marker}', ph='X', ts=100, dur=2))

    def raw():
        return json.dumps({'traceEvents': events}).encode()

    assert pair_trace_digest(raw())
    events.pop()
    with pytest.raises(ValueError, match='missing an isolated validation call'):
        pair_trace_digest(raw())
