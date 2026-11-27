"""Selection gates for exact crossed reference measurements."""

from copy import deepcopy

import pytest

from tplmachine.io import InputError
from tplmachine.visa_graph_selection import select_graph


def measurements():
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
    evidence = {'schema': 'furyno5.visa-graph-abba.v1', 'status': 'passed', 'failures': [],
                'scope': 'resident completed graph', 'runner_sha256': '1'*64, 'export_sha256': '2'*64,
                'exclusive_npu': True, 'server': '9',
                'device': {'arch': 'rngd', 'dev_name': 'npu6', 'firmware': 'v1', 'core_clock': '2000 MHz'},
                'run_order': ['sdk', 'tcl', 'visa', 'visa', 'tcl', 'sdk'],
                'runs': {route: [deepcopy(row), deepcopy(row)] for route, row in
                         [('sdk', sdk), ('tcl', tcl), ('visa', visa)]}}
    return build, evidence


def test_graph_selection_checks_each_baseline_and_each_timing_tail():
    build, evidence = measurements()
    assert select_graph(build, evidence)['decision'] == 'prefer_visa'
    evidence['runs']['tcl'][1]['warm_us'] = [81]*20
    assert select_graph(build, evidence)['decision'] == 'keep_existing'
    evidence['runs']['tcl'][1]['warm_us'] = [100]*20
    evidence['runs']['visa'][0]['warm_us'] = [80]*18 + [120, 120]
    result = select_graph(build, evidence)
    assert result['decision'] == 'keep_existing'
    assert result['summary']['visa']['p95_us'] == 80
    assert not result['vs_baselines']['sdk']['p95_pass']


def test_graph_selection_requires_exact_artifact_and_full_official_trace():
    build, evidence = measurements()
    with pytest.raises(InputError, match='exact linked runner'):
        select_graph(build, dict(evidence, runner_sha256='7'*64))
    with pytest.raises(InputError, match='complete, successful crossed'):
        select_graph(build, dict(evidence, status='partial'))
    evidence['runs']['visa'][0]['traces'][0]['max_cluster_cycles'] = {}
    with pytest.raises(InputError, match='each linked graph entry'):
        select_graph(build, evidence)
