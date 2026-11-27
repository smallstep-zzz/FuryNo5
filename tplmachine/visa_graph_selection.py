"""Select a candidate only from exact, crossed RNGD graph measurements."""

from math import ceil, isfinite
import re
from statistics import median

from .io import InputError, digest


def _hash(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def _positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1]


def select_graph(build, evidence, *, minimum_gain=3.0):
    if type(minimum_gain) not in (int, float) or not isfinite(minimum_gain) or not 0 <= minimum_gain < 100:
        raise InputError('Graph minimum gain must be in [0, 100) percent')
    if (not isinstance(build, dict) or build.get('schema') != 'furyno5.visa-graph-build.v1'
            or build.get('status') != 'linked_not_executed'):
        raise InputError('Expected a linked FuryNo5vISA graph build')
    if (not isinstance(evidence, dict) or evidence.get('schema') != 'furyno5.visa-graph-abba.v1'
            or evidence.get('status') != 'passed' or evidence.get('failures') != []
            or not isinstance(evidence.get('scope'), str) or not evidence['scope']):
        raise InputError('Graph selection requires complete, successful crossed evidence')

    try:
        runner = build['compiled_files']['project/' + build['generated']['runner']]
        entries = [row['entry'] for row in build['generated']['kernels']]
        export = build['export_sha256']
    except (KeyError, TypeError) as error:
        raise InputError('The build is missing its graph runner, entries or capture seal') from error
    if (not all(_hash(value) for value in (runner, export)) or not entries
            or any(not isinstance(name, str) or not name for name in entries)
            or len(entries) != len(set(entries)) or evidence.get('runner_sha256') != runner
            or evidence.get('export_sha256') != export):
        raise InputError('Crossed measurements must identify the exact linked runner and export')

    order = evidence.get('run_order')
    routes = ('sdk', 'tcl', 'visa')
    if not isinstance(order, (tuple, list)) or tuple(order) not in (
            ('sdk', 'tcl', 'visa', 'visa', 'tcl', 'sdk'),
            ('tcl', 'sdk', 'visa', 'visa', 'sdk', 'tcl')):
        raise InputError('Both baselines must bracket the two ordered vISA repeats')
    device = evidence.get('device')
    if (evidence.get('exclusive_npu') is not True or not isinstance(evidence.get('server'), str)
            or not evidence['server'] or not isinstance(device, dict) or device.get('arch') != 'rngd'
            or any(not isinstance(device.get(key), str) or not device[key]
                   for key in ('dev_name', 'firmware', 'core_clock'))):
        raise InputError('Expected a matched configuration on one exclusive RNGD')

    runs = evidence.get('runs')
    if not isinstance(runs, dict) or set(runs) != set(routes) or any(
            not isinstance(runs[route], list) or len(runs[route]) != 2 for route in routes):
        raise InputError('Graph selection requires two repeats of both baselines and vISA')
    sample_counts = set()
    metrics = {}
    tcl_hashes = set()
    sdk_versions = []
    for route in routes:
        measurements = []
        pooled = []
        for run in runs[route]:
            if (not isinstance(run, dict) or run.get('first_excluded') is not True
                    or run.get('warmups_excluded') != 8 or not _positive(run.get('first_us'))
                    or type(run.get('numerical_fixtures')) is not int or run['numerical_fixtures'] < 2
                    or type(run.get('cpu_fallback_count')) is not int or run['cpu_fallback_count'] != 0):
                raise InputError(f'{route} requires independent numerics, first exclusion, 8 warmups and no fallback')
            times = run.get('warm_us')
            if not isinstance(times, list) or not 20 <= len(times) <= 10000 or not all(map(_positive, times)):
                raise InputError(f'{route} needs 20..10000 positive completed timings per repeat')
            sample_counts.add(len(times))
            pooled.extend(times)
            measurements.append({'median_us': median(times), 'p95_us': _p95(times)})
            if route != 'visa':
                if (not _hash(run.get('trace_sha256')) or type(run.get('task_events')) is not int
                        or run['task_events'] < 1 or not isinstance(run.get('versions'), dict)
                        or any(not isinstance(run['versions'].get(key), str) or not run['versions'][key]
                               for key in ('torch', 'furiosa-torch', 'furiosa-tcc'))):
                    raise InputError(f'{route} requires official SDK task evidence and version identity')
                sdk_versions.append(run['versions'])
                if route == 'tcl':
                    if not all(_hash(run.get(key)) for key in ('tcl_source_sha256', 'tcl_semantic_sha256')):
                        raise InputError('Literal TCL runs must identify the exact source and semantic digest')
                    tcl_hashes.add((run['tcl_source_sha256'], run['tcl_semantic_sha256']))
            else:
                traces = run.get('traces')
                if (not isinstance(traces, list) or len(traces) != run['numerical_fixtures']
                        or any(not isinstance(trace, dict) or trace.get('seed') != seed
                               or not _hash(trace.get('sha256')) or not isinstance(trace.get('max_cluster_cycles'), dict)
                               or set(trace['max_cluster_cycles']) != set(entries)
                               or any(type(cycles) is not int or cycles <= 0 for cycles in trace['max_cluster_cycles'].values())
                               for seed, trace in enumerate(traces))):
                    raise InputError('Each vISA fixture needs official completion cycles for each linked graph entry')
        metrics[route] = {'median_us': median(pooled), 'p95_us': _p95(pooled), 'repeats': measurements,
                          'samples': len(pooled), 'first_us': [run['first_us'] for run in runs[route]]}

    if len(sample_counts) != 1 or len(tcl_hashes) != 1 or any(row != sdk_versions[0] for row in sdk_versions):
        raise InputError('Crossed graph baselines must keep sample count, TCL source and SDK version fixed')
    tcl_source, tcl_semantics = next(iter(tcl_hashes))
    expected_tcl = build.get('tcl_comparison', {})
    if expected_tcl.get('status') == 'available' and (tcl_source, tcl_semantics) != (
            expected_tcl.get('source_sha256'), expected_tcl.get('semantic_digest')):
        raise InputError('Literal TCL baseline differs from the graph build comparison source')

    candidate = metrics['visa']
    comparisons = {}
    for route in ('sdk', 'tcl'):
        baseline = metrics[route]
        pairs = list(zip(baseline['repeats'], candidate['repeats'], strict=True))
        gain = (1 - candidate['median_us']/baseline['median_us']) * 100
        beats_medians = all(b['median_us'] > v['median_us']
                            and (1 - v['median_us']/b['median_us'])*100 >= minimum_gain for b, v in pairs)
        keeps_tail = candidate['p95_us'] <= baseline['p95_us'] and all(v['p95_us'] <= b['p95_us'] for b, v in pairs)
        comparisons[route] = {'pooled_median_gain_percent': gain, 'paired_medians_pass': beats_medians,
                              'p95_pass': keeps_tail, 'passed': gain >= minimum_gain and beats_medians and keeps_tail}
    return {'schema': 'furyno5.visa-graph-selection.v1',
            'decision': 'prefer_visa' if all(row['passed'] for row in comparisons.values()) else 'keep_existing',
            'scope': evidence['scope'], 'minimum_gain_percent': minimum_gain, 'summary': metrics,
            'vs_baselines': comparisons, 'runner_sha256': runner, 'export_sha256': export,
            'tcl_source_sha256': tcl_source, 'environment_sha256': digest({'server': evidence['server'],
                                                                        'device': device, 'sdk': sdk_versions[0]})}
