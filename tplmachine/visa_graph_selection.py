"""Select a candidate only from exact, crossed RNGD graph measurements."""

from math import ceil, isfinite
from pathlib import Path
import re
from statistics import median

from .io import InputError, digest, file_digest, read_json


LEGACY_GRAPH_ABBA_SCHEMA = 'furyno5.visa-graph-abba.v1'
GRAPH_ABBA_SCHEMA = 'furyno5.visa-graph-abba.v2'
RESIDENT_SCOPE = 'resident inputs and outputs, awaited whole graph, first and 8 warmups excluded'


def _hash(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def _positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1]


def _verify_sources(root, evidence, entries):
    """Verify the producer's local files as well as the comparison envelope."""
    root = Path(root).resolve(strict=True)
    positions = {'sdk': 0, 'tcl': 0, 'visa': 0}
    hashes = {}
    checked_tcl_source = False

    def source(relative, expected=None):
        path = root/relative
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise InputError(f'Missing or unsafe graph evidence file: {relative}')
        sha = file_digest(path)
        if expected is not None and sha != expected:
            raise InputError(f'Graph evidence file does not match its recorded SHA-256: {relative}')
        hashes[relative] = sha
        return path

    for index, route in enumerate(evidence['run_order']):
        directory = f'{index}-{route}'
        run = evidence['runs'][route][positions[route]]
        positions[route] += 1
        if read_json(source(f'{directory}/measurement.json')) != run:
            raise InputError(f'Comparison differs from the recorded measurement: {directory}')
        if route in ('sdk', 'tcl'):
            source(f'{directory}/official.json', run['trace_sha256'])
            if route == 'tcl':
                baseline = f'{directory}/baseline.tc'
                # Earlier archives sometimes retained one copy of the identical baseline source.
                if evidence['schema'] == GRAPH_ABBA_SCHEMA or (root/baseline).exists():
                    source(baseline, run['tcl_source_sha256'])
                    checked_tcl_source = True
        else:
            for trace in run['traces']:
                source(f"{directory}/official-{trace['seed']}.jsonl", trace['sha256'])
            if evidence['schema'] == GRAPH_ABBA_SCHEMA:
                timing = read_json(source(f'{directory}/warm.out'))
                if (not isinstance(timing, dict) or timing.get('completed') is not True
                        or timing.get('backend') != 'furiosa-opt-rt' or timing.get('kernels') != len(entries)
                        or timing.get('warmups_excluded') != run['warmups_excluded']
                        or timing.get('first_resident_launch_us') != run['first_us']
                        or timing.get('warm_us') != run['warm_us']):
                    raise InputError(f'Comparison differs from raw vISA timings: {directory}')
    if not checked_tcl_source:
        raise InputError('Missing the measured TCL baseline source')
    if evidence['schema'] == GRAPH_ABBA_SCHEMA and evidence.get('source_files') != hashes:
        raise InputError('Comparison does not seal the exact set of measured files')
    return hashes


def select_graph(build, evidence, *, evidence_root, minimum_gain=3.0):
    if type(minimum_gain) not in (int, float) or not isfinite(minimum_gain) or not 0 <= minimum_gain < 100:
        raise InputError('Graph minimum gain must be in [0, 100) percent')
    if (not isinstance(build, dict) or build.get('schema') != 'furyno5.visa-graph-build.v1'
            or build.get('status') != 'linked_not_executed'):
        raise InputError('Expected a linked FuryNo5vISA graph build')
    if (not isinstance(evidence, dict)
            or evidence.get('schema') not in (LEGACY_GRAPH_ABBA_SCHEMA, GRAPH_ABBA_SCHEMA)
            or evidence.get('status') != 'passed' or evidence.get('failures') != []):
        raise InputError('Graph selection requires complete, successful crossed evidence')
    if evidence.get('scope') != RESIDENT_SCOPE:
        raise InputError('Graph selection requires the recorded resident completion boundary')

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
    source_hashes = _verify_sources(evidence_root, evidence, entries)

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
            'tcl_source_sha256': tcl_source, 'source_files_sha256': digest(source_hashes),
            'environment_sha256': digest({'server': evidence['server'],
                                                                        'device': device, 'sdk': sdk_versions[0]})}
