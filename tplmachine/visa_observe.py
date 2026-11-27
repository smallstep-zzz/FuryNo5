"""FuryNo5vISA observations of trusted TCL compiler outputs and REA archive metadata."""

from collections import Counter, defaultdict
import os
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

from .compile_job import run_compiler
from .io import InputError, file_digest, read_json, write_json
from .official_tools import capabilities, parse_cycles


TARGET_NPU = 'renegade-8pe'
REA_SCOPE = 'Static archive identity and members. Optimizer pass order and runtime execution are unknown.'


def summarize_tcl_plot(plot):
    """Summarize the official evaluator's observed LIR plot format."""
    instructions = plot.get('instructions') if isinstance(plot, dict) else None
    if (not isinstance(instructions, list) or not instructions or len(instructions) > 100_000
            or plot.get('title') != 'Schedule'):
        raise InputError('Unrecognized official TCC LIR plot')
    contexts, names, history = Counter(), Counter(), Counter()
    timing = defaultdict(list)
    first, last = None, 0
    longest = []
    for row in instructions:
        if not isinstance(row, dict):
            raise InputError('Expected LIR instruction object')
        lifetime, tags, origins = row.get('lifetime'), row.get('contexts'), row.get('history')
        if (not isinstance(lifetime, dict) or any(type(lifetime.get(k)) is not int for k in ('begin', 'end'))
                or not 0 <= lifetime['begin'] <= lifetime['end']
                or not isinstance(tags, list) or any(not isinstance(t, str) or len(t) > 120 for t in tags)
                or not isinstance(origins, dict) or any(not isinstance(k, str) or len(k) > 120 for k in origins)):
            raise InputError('Unrecognized TCC instruction lifetime, context or origin')
        start, end = lifetime['begin'], lifetime['end']
        first = start if first is None else min(first, start)
        last = max(last, end)
        contexts.update(set(tags))
        for tag in set(tags) & {'DmaEngine', 'MainContext'}:
            timing[tag].append((start, end))
        history.update(origins.keys())
        description = row.get('description')
        match = re.search(r'^name: ([^"\n]{1,120})', description, flags=re.M) if isinstance(description, str) else None
        name = match[1].strip() if match else 'unknown'
        names[name] += 1
        longest.append((end - start, len(longest), name, tags))
    longest.sort(key=lambda item: (-item[0], item[1]))
    dma, main = timing['DmaEngine'], timing['MainContext']
    return {
        'scope': 'official TCC static evaluator LIR; labels expose origins, not a pass log',
        'scheduled_span_cycles': last - first, 'instruction_count': len(instructions),
        'dma_main_context_overlap_cycles': _occupied(dma) + _occupied(main) - _occupied(dma+main),
        'instruction_counts_by_context': dict(contexts), 'instruction_counts_by_name': dict(names),
        'origin_label_counts': dict(history),
        'tensor_allocations': _tensor_allocations(plot.get('tensors')),
        'longest_instructions': [{'cycles': cycles, 'name': name, 'contexts': tags}
                                 for cycles, _, name, tags in longest[:5]],
    }


def _occupied(spans):
    total, end = 0, 0
    for first, last in sorted(spans):
        total += max(0, last-max(end, first))
        end = max(end, last)
    return total


def _tensor_allocations(rows):
    if not isinstance(rows, list):
        return None
    counts = Counter()
    locations = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('buffer_type'), str):
            continue
        region = row['buffer_type']
        counts[region] += 1
        name, address, size, pages, lifetime = (row.get(key) for key in
                                                ('name', 'address', 'size', 'physical_pages', 'lifetime'))
        if (not isinstance(name, str) or len(name) > 120
                or type(address) is not int or address < 0 or type(size) is not int or size <= 0
                or not isinstance(pages, list) or any(type(page) is not int for page in pages)
                or not isinstance(lifetime, dict)):
            continue
        start, end = lifetime.get('block_begin'), lifetime.get('block_end')
        if type(start) is int and type(end) is int and 0 <= start < end:
            locations[(region, address, size, tuple(pages))].append((start, end, name))
    examples = []
    for (region, address, size, _), spans in sorted(locations.items()):
        spans.sort()
        for earlier, later in zip(spans, spans[1:]):
            if earlier[1] <= later[0] and earlier[2] != later[2]:
                examples.append({'buffer_type': region, 'address': address, 'size': size,
                                 'previous': earlier[2], 'previous_end': earlier[1],
                                 'next': later[2], 'next_begin': later[0]})
    return {'reported_buffers': dict(counts), 'same_location_nonoverlap': examples[:8],
            'scope': 'matching buffer, address, size and pages with disjoint static allocation intervals'}


def _file_record(path):
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': file_digest(path)}


def _progress(log):
    with log.open('rb') as stream:
        text = stream.read(1 << 20).decode(errors='replace')
    headings = list(re.finditer(r'^\[(\d{1,3})/(\d{1,3})\] ([^\n]{1,180})$', text, flags=re.M))
    stages = []
    for index, stage in enumerate(headings):
        stop = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        duration = re.search(r'^Done in ([0-9]+(?:\.[0-9]+)?)(ns|µs|us|ms|s)$',
                             text[stage.end():stop], flags=re.M)
        stages.append({'step': int(stage[1]), 'declared_steps': int(stage[2]), 'label': stage[3].strip(),
                       'reported_duration': duration[0].removeprefix('Done in ') if duration else None})
    return stages


def _rea_inventory(document, expected_sha):
    """Accept only an archive inventory for the same bytes."""
    try:
        normalized = document['normalized_result']
        inventory, = [step for step in normalized['substeps'] if step['operation'] == 'inventory_artifact']
        inventory = inventory['evidence']['normalized_result']
        manifest = inventory['manifest']
        if (document['operation'] != 'inspect_artifact' or document['subject']['digest']['sha256'] != expected_sha
                or manifest['root_sha256'] != expected_sha or inventory['integrity_contradictions']):
            raise InputError('REA evidence does not verify the inspected artifact')
        by_id = {node['artifact_id']: node for node in inventory['nodes']}
        members = []
        for occurrence in inventory['occurrences']:
            name = occurrence['logical_path']
            if occurrence['parent_occurrence_id'] is None or occurrence['hash_status'] != 'verified':
                continue
            node = by_id[occurrence['artifact_id']]
            if not isinstance(node['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', node['sha256']):
                raise InputError('A verified archive member is missing its SHA-256')
            members.append({'path': name, 'sha256': node['sha256'], 'kind': node['kind'], 'bytes': node['size']})
        return {'evidence_id': document['evidence_id'], 'format': manifest['root_format'],
                'node_count': manifest['node_count'], 'graph_sha256': manifest['graph_sha256'],
                'verified_member_count': len(members), 'members': sorted(members, key=lambda x: x['path'])[:32],
                'scope': REA_SCOPE}
    except (KeyError, TypeError, ValueError) as exc:
        raise InputError(f'Unrecognized REA archive inventory: {exc}') from exc


def inspect_rea(rea_script, targets, output, *, timeout=60):
    """Capture original REA JSON alongside compact, hash-bound archive facts."""
    script = Path(rea_script).expanduser().resolve(strict=True)
    node = shutil.which('node')
    if not node or not script.is_file():
        raise InputError('An installed Node executable and explicit REA CLI script are required')
    targets = tuple(Path(target).expanduser().resolve(strict=True) for target in targets)
    if not 1 <= len(targets) <= 8 or any(not path.is_file() or path.stat().st_size > 256 << 20 for path in targets):
        raise InputError('REA accepts 1–8 regular files of at most 256 MiB for this observation')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    version = subprocess.run([node, str(script), '--version'], capture_output=True, timeout=10, check=True)
    result = {'tool': {'version': version.stdout.decode().strip(), 'script_sha256': file_digest(script)},
              'targets': [], 'scope': REA_SCOPE}
    for index, artifact in enumerate(targets):
        raw = output/f'{index}.json'
        errors = output/f'{index}.stderr.log'
        args = [node, str(script), 'inspect-artifact', str(artifact), '--format', 'json']
        row = {'artifact': _file_record(artifact), 'argv': args, 'status': 'failed'}
        try:
            with raw.open('xb') as stdout, errors.open('xb') as stderr:
                proc = subprocess.run(args, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL, timeout=timeout)
            row['returncode'] = proc.returncode
            if proc.returncode == 0:
                if file_digest(artifact) != row['artifact']['sha256']:
                    raise InputError('REA target changed during inspection')
                row.update(_rea_inventory(read_json(raw), row['artifact']['sha256']), status='observed')
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            row['error'] = str(exc)
        if raw.is_file():
            row['raw'] = _file_record(raw)
        result['targets'].append(row)
    write_json(output/'inspection.json', result)
    return result


def _run_tcc(argv, output, stem, *, timeout, memory_limit):
    log = output/(stem + '.log')
    result = {'argv': argv, 'status': 'failed'}
    try:
        with log.open('xb') as stream:
            code = run_compiler(argv, log=stream, env=dict(os.environ, OMP_NUM_THREADS='1', RAYON_NUM_THREADS='2'),
                                timeout=timeout, memory_limit=0, split_seconds=0,
                                cgroup_memory_limit=memory_limit, cwd=output)
        result['returncode'] = code
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        result['error'] = str(exc)
    if log.is_file():
        result['log'] = _file_record(log)
    return result


def observe_tcl(source, output, *, compiler='furiosa-tcc', rea_script=None, rea_targets=(),
                memory_limit=77_000_000_000, timeout=None):
    """Evaluate and compile one trusted TCL contract, with optional REA artifact evidence."""
    if timeout is not None and (type(timeout) is not int or timeout <= 0):
        raise InputError('Observation timeout must be a positive integer')
    source = Path(source).expanduser().resolve(strict=True)
    if not source.is_file() or not 0 < source.stat().st_size <= 1 << 20:
        raise InputError('Expected a nonempty regular TCL source of at most 1 MiB')
    if rea_targets and not rea_script:
        raise InputError('REA targets require an explicit REA CLI script')
    tool = capabilities(compiler)
    if not tool.get('available'):
        raise InputError('An installed furiosa-tcc compiler is required')
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output/'source.tc'
    shutil.copyfile(source, snapshot)
    result = {'schema': 'furyno5.visa-tcl-observation.v1', 'target': TARGET_NPU,
              'source': _file_record(snapshot), 'compiler': tool,
              'npu_execution': 'not_requested', 'pass_order': 'public progress stages only',
              'internal_transformations': 'unknown',
              'resource_policy': {'cgroup_memory_limit_bytes': memory_limit, 'timeout_seconds': timeout}}
    prefix = [tool['executable'], '--target-npu', TARGET_NPU]
    plot = output/'plot.json'
    estimate = result['estimate'] = {'status': 'unavailable', 'cycles': None}
    if tool.get('evaluate_tcl'):
        argv = [*prefix, '--evaluate-tcl']
        if tool.get('tcl_plot'):
            argv += ['--tcl-plot', str(plot)]
        estimate.update(_run_tcc([*argv, str(snapshot)], output, 'evaluate',
                                 timeout=timeout, memory_limit=memory_limit))
    if estimate.get('returncode') == 0:
        with (output/'evaluate.log').open('rb') as stream:
            text = stream.read((1 << 20) + 1).decode(errors='replace')
        try:
            if text.strip() == '0':
                estimate['status'] = 'unmodeled'
            else:
                estimate.update(status='estimated', cycles=parse_cycles(text))
        except InputError:
            estimate['status'] = 'unrecognized_output'
        if plot.is_file():
            estimate['plot'] = _file_record(plot)
            try:
                estimate['static_schedule'] = summarize_tcl_plot(read_json(plot))
            except InputError as exc:
                estimate['plot_error'] = str(exc)
    edf = output/'compiled.edf'
    compilation = result['compilation'] = _run_tcc(
        [*prefix, '--no-compiler-cache', '--output', str(edf), str(snapshot)], output,
        'compile', timeout=timeout, memory_limit=memory_limit,
    )
    if (output/'compile.log').is_file():
        compilation['public_progress'] = _progress(output/'compile.log')
    if compilation.get('returncode') == 0 and edf.is_file() and edf.stat().st_size:
        compilation.update(status='compiled_not_executed', edf=_file_record(edf))
    write_json(output/'observation.json', result)
    if rea_script:
        targets = tuple(rea_targets)
        if not targets:
            # REA's archive provider inventories an EDF member even when it lacks a raw EDF parser.
            evidence = output/'tcc-observation.zip'
            artifacts = (snapshot, output/'observation.json', plot)
            if 'edf' in compilation:
                artifacts += (edf,)
            with ZipFile(evidence, 'x') as archive:
                for artifact in artifacts:
                    if artifact.is_file() and artifact.stat().st_size <= 64 << 20:
                        archive.write(artifact, artifact.name)
            result['rea_evidence_bundle'] = _file_record(evidence)
            targets = (evidence,)
        result['rea'] = inspect_rea(rea_script, targets, output/'rea', timeout=timeout or 60)
        write_json(output/'observation.json', result)
    return result
