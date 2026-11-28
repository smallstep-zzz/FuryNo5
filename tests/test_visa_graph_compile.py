import subprocess
from types import SimpleNamespace

import pytest

from tplmachine import visa_graph_cli as cli
from tplmachine.io import read_json, write_json


@pytest.fixture
def generated(tmp_path, monkeypatch):
    (tmp_path/'project').mkdir()
    entry = {'step': 'kernel_0', 'entry': 'fury_visa_graph::kernel_0::lookup', 'image': 'kernel_0.bin'}
    report = {'schema': 'furyno5.visa-graph-build.v1', 'status': 'generated', 'sources': {},
              'generated': {'kernels': [entry]}}
    write_json(tmp_path/'build.json', report)

    def invoke(command, **kwargs):
        if command[-1] == '--version':
            return SimpleNamespace(stdout='cargo-furiosa-opt 0.10.0')
        output = tmp_path/'compiled/registry'
        write_json(output/'registry.json', {'entries': [entry]})
        (output/'kernel_0.bin').write_bytes(b'linked image')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, 'run', invoke)
    return tmp_path, report


def write_runner(project):
    runner = project/'target/release/fury-visa-graph'
    runner.parent.mkdir(parents=True)
    runner.write_bytes(b'linked runner')


def test_link_timeout_records_failure_and_retry_preserves_evidence(generated, monkeypatch):
    root, report = generated

    def timed_out(command, log_path, project, **kwargs):
        write_runner(project)
        log_path.write_text('initial compiler log')
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(cli, '_compile', timed_out)
    result = cli.compile_graph(root, report, timeout=1)
    assert result['status'] == 'compile_failed'
    assert result['failure_kind'] == 'timeout'
    assert read_json(root/'build.json') == result

    def succeeds(command, log_path, project, **kwargs):
        write_runner(project)
        return 0

    monkeypatch.setattr(cli, '_compile', succeeds)
    assert cli.main(['compile', str(root)]) == 0
    result = read_json(root/'build.json')
    assert result['status'] == 'linked_not_executed'
    assert 'failure_kind' not in result
    previous, = (root/'compile-attempts').iterdir()
    assert read_json(previous/'build.json')['failure_kind'] == 'timeout'
    assert (previous/'compiled/link.log').read_text() == 'initial compiler log'
    assert (previous/'target/release/fury-visa-graph').is_file()


@pytest.mark.parametrize('dump', ['{', '{}', None])
def test_optional_schedule_cannot_invalidate_a_link(generated, monkeypatch, dump):
    root, report = generated

    def link_then_dump(command, log_path, project, **kwargs):
        if '--dump-schedule' not in command:
            write_runner(project)
            return 0
        if dump is None:
            raise subprocess.TimeoutExpired(command, 1)
        (log_path.parent/'schedule.json').write_text(dump)
        (log_path.parent/'kernel.visa').write_text('vISA dump')
        return 0

    monkeypatch.setattr(cli, '_compile', link_then_dump)
    result = cli.compile_graph(root, report, schedules=True)
    assert result['status'] == 'linked_not_executed'
    assert result['kernel_schedules']['kernel_0']['status'] == 'unavailable'
    assert 'error' in result['kernel_schedules']['kernel_0']
    assert set(result['compiled_files']) == {
        'project/target/release/fury-visa-graph', 'compiled/registry/registry.json', 'compiled/registry/kernel_0.bin',
    }
