"""Selection gates for exact crossed reference measurements."""

from copy import deepcopy

import pytest

from tplmachine.io import InputError, file_digest, write_json
from tplmachine.visa_graph_selection import GRAPH_ABBA_SCHEMA, RESIDENT_SCOPE, select_graph


def measurements(root):
    entry = 'model::kernel_0::gemm_kernel'
    build = {'schema': 'furyno5.visa-graph-build.v1', 'status': 'linked_not_executed',
             'generated': {'runner': 'target/release/graph', 'kernels': [{'entry': entry}]},
             'compiled_files': {'project/target/release/graph': '1'*64}, 'export_sha256': '2'*64,
             'tcl_comparison': {'status': 'available', 'source_sha256': '3'*64, 'semantic_digest': '4'*64}}
    common = {'first_us': 220.0, 'first_excluded': True, 'warmups_excluded': 8,
              'numerical_fixtures': 2, 'cpu_fallback_count': 0}
    sdk = dict(common, warm_us=[100]*20, trace_sha256='5'*64, task_events=2,
               versions={'torch': 'v1', 'furiosa-torch': 'v2', 'furiosa-tcc': 'v2'})
    tcl = dict(sdk, tcl_source_sha256='3'*64, tcl_semantic_sha256='4'*64)
    visa = dict(common, warm_us=[80]*20, traces=[
        {'seed': seed, 'sha256': '6'*64, 'max_cluster_cycles': {entry: 100}} for seed in (0, 1)])
    evidence = {'schema': GRAPH_ABBA_SCHEMA, 'status': 'passed', 'failures': [],
                'scope': RESIDENT_SCOPE, 'runner_sha256': '1'*64, 'export_sha256': '2'*64,
                'exclusive_npu': True, 'server': '9',
                'device': {'arch': 'rngd', 'dev_name': 'npu6', 'firmware': 'v1', 'core_clock': '2000 MHz'},
                'run_order': ['sdk', 'tcl', 'visa', 'visa', 'tcl', 'sdk'],
                'runs': {route: [deepcopy(row), deepcopy(row)] for route, row in
                         [('sdk', sdk), ('tcl', tcl), ('visa', visa)]}}
    write_measurements(root, build, evidence)
    return build, evidence


def write_measurements(root, build, evidence):
    positions = {'sdk': 0, 'tcl': 0, 'visa': 0}
    paths = []
    for index, route in enumerate(evidence['run_order']):
        folder = root/f'{index}-{route}'
        folder.mkdir(exist_ok=True)
        row = evidence['runs'][route][positions[route]]
        positions[route] += 1
        if route == 'visa':
            warm = folder/'warm.out'
            write_json(warm, {'backend': 'furiosa-opt-rt', 'completed': True, 'kernels': 1,
                              'warmups_excluded': 8, 'first_resident_launch_us': row['first_us'],
                              'warm_us': row['warm_us']})
            paths.append(warm)
            for trace in row['traces']:
                official = folder/f"official-{trace['seed']}.jsonl"
                official.write_bytes(f'{folder.name} seed {trace["seed"]}'.encode())
                trace['sha256'] = file_digest(official)
                paths.append(official)
        else:
            official = folder/'official.json'
            official.write_bytes(folder.name.encode())
            row['trace_sha256'] = file_digest(official)
            paths.append(official)
            if route == 'tcl':
                baseline = folder/'baseline.tc'
                baseline.write_bytes(b'the same TCL source')
                row['tcl_source_sha256'] = file_digest(baseline)
                build['tcl_comparison']['source_sha256'] = row['tcl_source_sha256']
                paths.append(baseline)
        measurement = folder/'measurement.json'
        write_json(measurement, row)
        paths.append(measurement)
    evidence['source_files'] = {str(path.relative_to(root)): file_digest(path) for path in paths}


def test_graph_selection_checks_each_baseline_and_each_timing_tail(tmp_path):
    build, evidence = measurements(tmp_path)
    assert select_graph(build, evidence, evidence_root=tmp_path)['decision'] == 'prefer_visa'
    evidence['runs']['tcl'][1]['warm_us'] = [81]*20
    write_measurements(tmp_path, build, evidence)
    assert select_graph(build, evidence, evidence_root=tmp_path)['decision'] == 'keep_existing'
    evidence['runs']['tcl'][1]['warm_us'] = [100]*20
    evidence['runs']['visa'][0]['warm_us'] = [80]*18 + [120, 120]
    write_measurements(tmp_path, build, evidence)
    result = select_graph(build, evidence, evidence_root=tmp_path)
    assert result['decision'] == 'keep_existing'
    assert result['summary']['visa']['p95_us'] == 80
    assert not result['vs_baselines']['sdk']['p95_pass']


def test_graph_selection_requires_exact_artifact_and_full_official_trace(tmp_path):
    build, evidence = measurements(tmp_path)
    with pytest.raises(InputError, match='exact linked runner'):
        select_graph(build, dict(evidence, runner_sha256='7'*64), evidence_root=tmp_path)
    with pytest.raises(InputError, match='complete, successful crossed'):
        select_graph(build, dict(evidence, status='partial'), evidence_root=tmp_path)
    evidence['runs']['visa'][0]['traces'][0]['max_cluster_cycles'] = {}
    with pytest.raises(InputError, match='each linked graph entry'):
        select_graph(build, evidence, evidence_root=tmp_path)


def test_graph_selection_rejects_relabeled_scope_and_rewritten_timings(tmp_path):
    build, evidence = measurements(tmp_path)
    with pytest.raises(InputError, match='resident completion boundary'):
        select_graph(build, dict(evidence, scope='public package requests'), evidence_root=tmp_path)
    row = evidence['runs']['visa'][0]
    row['warm_us'] = [60]*20
    with pytest.raises(InputError, match='recorded measurement'):
        select_graph(build, evidence, evidence_root=tmp_path)
    write_json(tmp_path/'2-visa/measurement.json', row)
    with pytest.raises(InputError, match='raw vISA timings'):
        select_graph(build, evidence, evidence_root=tmp_path)


def test_graph_selection_verifies_raw_trace_file_bytes(tmp_path):
    build, evidence = measurements(tmp_path)
    (tmp_path/'0-sdk/official.json').write_bytes(b'another trace')
    with pytest.raises(InputError, match='recorded SHA-256'):
        select_graph(build, evidence, evidence_root=tmp_path)
