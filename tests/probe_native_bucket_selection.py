"""Opt-in native FXB manifest ablation; prep is CPU-only, run opens the NPU.

No SDK patches, compilation, downloads, EDF substitutions or source overwrites.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

SOURCE = Path('/root/qwen3-8b-fp8.fxb')
EXTRACTED = Path('/root/FXBEX/reports/native-fxb-v1/native-source')
WEIGHTS = Path('/root/TPLMachine/reports/native-fxb-v1/weights.json')
REVISION = '7cf451930f6022204fcea071cfaeaf8aa22d570e'
CASES = ('baseline', 'remove_unused_1024', 'remove_requested_1')


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def ablate(manifest, size):
    changed = copy.deepcopy(manifest)
    entries = changed['kernels']['first_tokenwise']
    removed = [x for x in entries if x['bucket'] == {'tokenwise': {'input_size': size}}]
    if len(removed) != 1:
        raise ValueError(f'Expected exactly one first_tokenwise size={size} entry')
    changed['kernels']['first_tokenwise'] = [x for x in entries if x != removed[0]]
    assert len(entries) - len(changed['kernels']['first_tokenwise']) == 1
    return changed, removed[0]


def prepare(args):
    root = args.work_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    weights = json.loads(args.weights.read_text())
    model = Path(weights['path']).resolve(strict=True)
    if model.name != REVISION or weights['model'] != 'furiosa-ai/Qwen3-8B-FP8':
        raise ValueError('Use the existing pinned Qwen3-8B-FP8 snapshot; no downloads')
    with zipfile.ZipFile(args.source) as archive:
        original = archive.read('manifest.json')
        if original != (args.extracted / 'manifest.json').read_bytes():
            raise ValueError('Extracted manifest differs from original FXB')
        manifest = json.loads(original)
        if manifest['model']['architecture'] != 'Qwen3ForCausalLM':
            raise ValueError('This bounded probe is only for the existing Qwen3-8B')
        refs = {x['file'] for entries in manifest['kernels'].values() for x in entries}
        # Compare all EDF bytes with the independently extracted source while copying.
        cases = {'baseline': {'fxb': str(args.source.resolve()), 'removed': None}}
        for name, size in (('remove_unused_1024', 1024), ('remove_requested_1', 1)):
            changed, removed = ablate(manifest, size)
            output = root / (name + '.fxb')
            with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_STORED) as target:
                target.writestr('manifest.json', json.dumps(changed).encode())
                for member in archive.infolist():
                    if member.filename == 'manifest.json':
                        continue
                    digest = hashlib.sha256()
                    # ZipFile.open(..., 'w') mutates ZipInfo, including source offsets.
                    with archive.open(member) as source, target.open(copy.copy(member), 'w') as dest:
                        for block in iter(lambda: source.read(1024**2), b''):
                            digest.update(block)
                            dest.write(block)
                    if member.filename in refs:
                        extracted = args.extracted / member.filename
                        if digest.hexdigest() != sha(extracted):
                            raise ValueError(f'EDF changed: {member.filename}')
            cases[name] = {'fxb': str(output), 'sha256': sha(output), 'removed': removed,
                           'edf_bytes_preserved': True}
        source_sha = sha(args.source)
    cases['baseline']['sha256'] = source_sha
    plan = {'scope': 'native first_tokenwise manifest ablation; not artifact-cache selection',
            'model': str(model), 'revision': REVISION, 'source': str(args.source.resolve()),
            'source_sha256': source_sha, 'cases': cases, 'npu_execution': 'not_run',
            'requested_bucket_status': 'size=1 is a decode hypothesis until trace confirms it',
            'unused_bucket_status': 'size=1024 is an unused hypothesis for this tiny request',
            'profile_guided_decode_batching': False, 'max_model_len': 512,
            'prompt': 'What is 2 + 2? Answer briefly.', 'max_tokens': 2,
            'limitations': ['Removal can fail loader completeness checks before routing.',
                            'Returned text or load alone does not prove the chosen bucket.',
                            'CPU tokenization and default CPU sampling are host work.']}
    write(root / 'plan.json', plan)
    print(json.dumps({'status': 'prepared', 'plan': str(root / 'plan.json'),
                      'npu_execution': 'not_run'}))


def request_tasks(events, request_window):
    """Read installed SDK task metadata, never infer an EDF filename from a task."""
    result = {'status': 'request_window_missing', 'tasks': 0, 'tokenwise_sizes': {},
              'tokenwise_by_device': [], 'attention_tuples': [], 'devices': {}}
    if request_window is None or any(x is None for x in request_window):
        return result
    begin, end = request_window
    if not isinstance(begin, int) or not isinstance(end, int) or begin >= end:
        return dict(result, status='request_window_invalid')
    tokenwise, tokenwise_device, attention, devices = Counter(), Counter(), Counter(), Counter()
    eligible = outside = invalid = 0
    for event in events:
        if event.get('cat') != 'NPU' or event.get('ph') != 'X':
            continue
        args = event.get('args', {})
        try:
            device = args['device_name']
            if (not re.search(r'\bnpu\d+pe\d+', device)
                    or not float(event.get('dur', 0)) > 0 or int(args['cycle_actual']) <= 0):
                raise ValueError('Missing positive device execution evidence')
            start_sec, start_nsec = int(args['span_start_sec']), int(args['span_start_nsec'])
            end_sec, end_nsec = int(args['span_end_sec']), int(args['span_end_nsec'])
            if not 0 <= start_nsec < 10**9 or not 0 <= end_nsec < 10**9:
                raise ValueError('Invalid absolute span timestamp')
            start_ns, end_ns = start_sec * 10**9 + start_nsec, end_sec * 10**9 + end_nsec
            if end_ns <= start_ns:
                raise ValueError('Nonpositive device span')
        except (KeyError, TypeError, ValueError, OverflowError):
            invalid += 1
            continue
        eligible += 1
        if not begin <= start_ns < end_ns <= end:
            outside += 1
            continue
        devices[device] += 1
        name = str(event.get('name', ''))
        tw = re.fullmatch(r'Tokenwise \{ input_size: (\d+) \} #\d+', name)
        attn = re.fullmatch(r'Attention \{ batch_size: (\d+), attention_size: (\d+), '
                            r'kv_cache_size: (\d+) \} #\d+', name)
        try:
            if tw and int(args['input_size']) == int(tw[1]) > 0:
                tokenwise[str(int(tw[1]))] += 1
                tokenwise_device[(int(tw[1]), device)] += 1
            if attn:
                bucket = tuple(int(args[key]) for key in ('batch_size', 'attn_size', 'kv_cache_size'))
                if bucket == tuple(map(int, attn.groups())) and bucket[0] > 0 and bucket[1] > 0:
                    attention[(*bucket, device)] += 1
        except (KeyError, TypeError, ValueError, OverflowError):
            continue  # It is a device task, but its bucket fields are not established.
    return dict(result, status='request_window_applied', window_unix_ns=[begin, end],
                tasks=sum(devices.values()), eligible_device_tasks=eligible,
                outside_request_tasks=outside, invalid_device_metadata=invalid,
                tokenwise_sizes=dict(sorted(tokenwise.items(), key=lambda item: int(item[0]))),
                tokenwise_by_device=[{'input_size': size, 'device_name': device, 'tasks': count}
                                     for (size, device), count in sorted(tokenwise_device.items())],
                attention_tuples=[{'batch_size': b, 'attention_size': a, 'kv_cache_size': kv,
                                   'device_name': device, 'tasks': count}
                                  for (b, a, kv, device), count in sorted(attention.items())],
                devices=dict(sorted(devices.items())))


def trace_summary(path, request_window=None):
    result = {'path': str(path), 'status': 'not_observed',
              'actual_first_tokenwise_bucket': 'unknown', 'artifact_task_link': 'unknown',
              'scope': 'raw trace includes startup/shutdown; request task counts use absolute span window'}
    if not path.is_file():
        return result
    try:
        payload = json.loads(path.read_text())
        events = payload.get('traceEvents', []) if isinstance(payload, dict) else payload
        names = Counter(str(e.get('name', '')) for e in events if e.get('ph') != 'M')
        phases = [e for e in events if re.match(r'^(Prefill|Decode)\s', str(e.get('name', '')))]
        processes = {e.get('pid'): str(e.get('args', {}).get('name', ''))
                     for e in events if e.get('name') == 'process_name'}
        device_phases = [e for e in phases if e.get('ph') == 'X' and e.get('dur', 0) > 0
                         and re.match(r'^npu\d', processes.get(e.get('pid'), ''), re.I)]
        result.update(status='official_profiler_file_present', bytes=path.stat().st_size,
                      events=len(events), common_names=names.most_common(15),
                      request_npu=request_tasks(events, request_window),
                      phase_events=len(phases),
                      device_phase_labels=Counter(e['name'] for e in device_phases).most_common(30),
                      device_label_scope='phase/batch/attention labels only; tokenwise EDF identity unknown',
                      phase_event_samples=[{k: e[k] for k in ('name', 'pid', 'tid', 'args') if k in e}
                                           for e in phases[:12]],
                      process_names=[{'pid': pid, 'name': name}
                                     for pid, name in list(processes.items())[:20]])
    except (ValueError, OSError, TypeError, AttributeError) as exc:
        result.update(status='unparsed', error=str(exc)[:500])
    return result


def child(args):
    # This separate process is the only mode that imports the SDK or opens the NPU.
    root = args.work_dir.resolve()
    plan = json.loads((root / 'plan.json').read_text())
    case = plan['cases'][args.case]
    report = {'case': args.case, 'runtime_load': 'not_run', 'generation': 'not_run',
              'actual_first_tokenwise_bucket': 'unknown', 'fxb_sha256': sha(Path(case['fxb'])),
              'cpu_model_fallback': 'not_enabled_by_probe'}
    llm = None
    started = time.monotonic()
    try:
        if report['fxb_sha256'] != case['sha256']:
            raise ValueError('FXB hash changed after preparation')
        from furiosa_llm import LLM, SamplingParams
        from furiosa_llm.metadata.config_types import SchedulerConfig
        report['phase'] = 'load'
        write(root / (args.case + '.progress.json'), report)
        llm = LLM(plan['model'], fxb=case['fxb'], devices=args.devices,
                  max_model_len=plan['max_model_len'],
                  scheduler_config=SchedulerConfig(profile_guided_decode_batching=False))
        report.update(runtime_load='returned', load_s=time.monotonic() - started, phase='generate')
        write(root / (args.case + '.progress.json'), report)
        before = time.monotonic()
        report['generation_start_unix_ns'] = time.time_ns()
        out = llm.generate(plan['prompt'], SamplingParams(max_tokens=2, min_tokens=2,
                                                         ignore_eos=True, temperature=0))
        report.update(generation='returned', generation_s=time.monotonic() - before,
                      generation_end_unix_ns=time.time_ns(), output=str(out)[:2000])
        metrics = getattr(llm.engine, 'get_prometheus_metrics', None)
        if callable(metrics):
            (root / (args.case + '.metrics.txt')).write_text(str(metrics()))
    except BaseException as exc:
        report.update(error=str(exc)[:2500], traceback=traceback.format_exc()[-3000:])
    finally:
        if llm is not None:
            try:
                llm.shutdown()  # Official profiler is flushed during shutdown/process exit.
            except BaseException as exc:
                report['shutdown_error'] = str(exc)[:1000]
        report['elapsed_s'] = time.monotonic() - started
        write(root / (args.case + '.result.json'), report)
    return 0 if report['generation'] == 'returned' else 2


def run(args):
    root = args.work_dir.resolve()
    plan = json.loads((root / 'plan.json').read_text())
    if sha(Path(plan['source'])) != plan['source_sha256']:
        raise ValueError('Original FXB changed after preparation')
    results = []
    for name in (args.case,) if args.case else CASES:
        report_path = root / (name + '.result.json')
        if report_path.exists() or (root / (name + '.log')).exists():
            raise ValueError(f'Case already attempted; use a new work directory: {name}')
        trace = root / (name + '.trace.json')
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   RUST_LOG='span=info', TUC_PROFILE_LEVEL='info',
                   FURIOSA_TELEMETRY_TARGET='telemetry_core,telemetry_sprinter',
                   FURIOSA_PROFILER_OUTPUT_PATH=str(trace))
        env.pop('EDF_PROFILER_OUTPUT_PATH', None)
        cmd = [sys.executable, str(Path(__file__).resolve()), '--mode', 'child',
               '--work-dir', str(root), '--case', name, '--devices', args.devices]
        started = time.monotonic()
        with (root / (name + '.log')).open('x') as log:
            process = subprocess.Popen(cmd, stdout=log, stderr=log, env=env, start_new_session=True)
            timed_out = False
            try:
                returncode = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
                returncode = process.returncode
        record = json.loads(report_path.read_text()) if report_path.exists() else {'case': name}
        record.update(returncode=returncode, timed_out=timed_out,
                      wall_s=time.monotonic() - started,
                      trace=trace_summary(trace, (record.get('generation_start_unix_ns'),
                                                  record.get('generation_end_unix_ns'))))
        write(root / (name + '.observation.json'), record)
        results.append(record)
        write(root / 'summary.json', {'scope': plan['scope'], 'observations': results,
              'actual_first_tokenwise_bucket': 'unknown',
              'source_preserved': sha(Path(plan['source'])) == plan['source_sha256']})
        print(json.dumps({'case': name, 'returncode': returncode, 'timed_out': timed_out,
                          'runtime_load': record.get('runtime_load', 'unknown'),
                          'generation': record.get('generation', 'unknown'),
                          'trace_status': record['trace']['status']}), flush=True)
        if name == 'baseline' and record.get('generation') != 'returned':
            break  # A failed positive control cannot establish an ablation effect.


def summarize(args):
    """Reparse retained JSON only; no SDK import, compilation or device access."""
    root = args.work_dir.resolve()
    output = root / 'trace_replay_summary.json'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    observations = []
    for name in CASES:
        result_path, trace_path = root / (name + '.result.json'), root / (name + '.trace.json')
        record = json.loads(result_path.read_text())
        window = record.get('generation_start_unix_ns'), record.get('generation_end_unix_ns')
        parsed = trace_summary(trace_path, window)
        observations.append({'case': name, 'runtime_load': record.get('runtime_load', 'unknown'),
                             'generation': record.get('generation', 'unknown'),
                             'fxb_sha256': record.get('fxb_sha256', 'unknown'),
                             'result_sha256': sha(result_path),
                             'trace_sha256': sha(trace_path) if trace_path.is_file() else None,
                             'trace_status': parsed['status'],
                             'request_npu': parsed.get('request_npu'),
                             'actual_first_tokenwise_bucket': 'unknown',
                             'artifact_task_link': 'unknown'})
    report = {'scope': 'offline replay of retained native task traces; no new execution',
              'observations': observations,
              'limitation': 'Observed tokenwise task bucket sizes do not identify exact EDF files or private ranking.'}
    with output.open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': 'summarized', 'output': str(output), 'new_npu_execution': False}))


def self_check():
    fixture = {'kernels': {'first_tokenwise': [
        {'bucket': {'tokenwise': {'input_size': n}}, 'file': f'edfs/{n}.edf'} for n in (1, 2, 1024)]},
        'model': {'architecture': 'Qwen3ForCausalLM'}}
    before = copy.deepcopy(fixture)
    changed, removed = ablate(fixture, 1)
    assert fixture == before and removed['file'] == 'edfs/1.edf'
    assert [x['file'] for x in changed['kernels']['first_tokenwise']] == ['edfs/2.edf', 'edfs/1024.edf']
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        extracted = temp / 'native-source'
        (extracted / 'edfs').mkdir(parents=True)
        model = temp / REVISION
        model.mkdir()
        weights = temp / 'weights.json'
        write(weights, {'model': 'furiosa-ai/Qwen3-8B-FP8', 'path': str(model)})
        source = temp / 'source.fxb'
        members = {f'edfs/{size}.edf': bytes([index]) * (71 + index)
                   for index, size in enumerate((1, 2, 1024), 1)}
        members['manifest.json'] = json.dumps(fixture).encode()
        # Manifest last and a different output length expose reused ZipInfo offsets.
        with zipfile.ZipFile(source, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in members.items():
                archive.writestr(name, data)
                (extracted / name).write_bytes(data)
        source_sha = sha(source)
        output = temp / 'prepared'
        with redirect_stdout(io.StringIO()):
            prepare(argparse.Namespace(work_dir=output, weights=weights, source=source,
                                       extracted=extracted))
        assert sha(source) == source_sha
        for case, size in (('remove_unused_1024', 1024), ('remove_requested_1', 1)):
            with zipfile.ZipFile(output / (case + '.fxb')) as archive:
                assert archive.testzip() is None
                assert json.loads(archive.read('manifest.json')) == ablate(fixture, size)[0]
                assert all(archive.read(name) == data for name, data in members.items()
                           if name != 'manifest.json')
        trace = Path(temp) / 'synthetic.json'
        write(trace, {'traceEvents': [
            {'name': 'process_name', 'ph': 'M', 'pid': 1, 'args': {'name': 'npu2pe0-7'}},
            {'name': 'Decode [1, 1024] 0:0', 'ph': 'X', 'pid': 1, 'dur': 2},
            {'name': 'Decode [2, 1024] 0:0', 'ph': 'X', 'pid': 2, 'dur': 2}]})
        summary = trace_summary(trace)
        assert summary['phase_events'] == 2
        assert summary['device_phase_labels'] == [('Decode [1, 1024] 0:0', 1)]
        assert summary['actual_first_tokenwise_bucket'] == 'unknown'
        task = {'name': 'Tokenwise { input_size: 1 } #0', 'cat': 'NPU', 'ph': 'X', 'dur': 1,
                'args': {'input_size': '1', 'device_name': 'ClusterId(npu2pe0-3)',
                         'cycle_actual': '2000', 'span_start_sec': '1', 'span_start_nsec': '110',
                         'span_end_sec': '1', 'span_end_nsec': '120'}}
        attention = copy.deepcopy(task)
        attention['name'] = 'Attention { batch_size: 1, attention_size: 1024, kv_cache_size: 1023 } #0'
        attention['args'].update(batch_size='1', attn_size='1024', kv_cache_size='1023')
        startup = copy.deepcopy(task)
        startup['args'].update(span_start_nsec='10', span_end_nsec='20')
        crossing = copy.deepcopy(task)
        crossing['args'].update(span_start_nsec='90')
        missing_cycle, missing_device = copy.deepcopy(task), copy.deepcopy(task)
        del missing_cycle['args']['cycle_actual']
        del missing_device['args']['device_name']
        write(trace, {'traceEvents': [task, attention, startup, crossing,
                                    dict(task, cat='CPU'), missing_cycle, missing_device,
                                    dict(task, dur=0), dict(task, ph='B')]})
        summary = trace_summary(trace, (10**9 + 100, 10**9 + 200))
        counted = summary['request_npu']
        assert counted['tasks'] == 2 and counted['outside_request_tasks'] == 2
        assert counted['invalid_device_metadata'] == 3
        assert counted['tokenwise_sizes'] == {'1': 1}
        assert counted['devices'] == {'ClusterId(npu2pe0-3)': 2}
        assert counted['attention_tuples'][0]['attention_size'] == 1024
        assert summary['actual_first_tokenwise_bucket'] == 'unknown'
        assert trace_summary(trace)['request_npu']['tasks'] == 0
        retained = temp / 'retained'
        retained.mkdir()
        for case in CASES:
            write(retained / (case + '.result.json'), {
                'generation_start_unix_ns': 10**9 + 100, 'generation_end_unix_ns': 10**9 + 200})
            (retained / (case + '.trace.json')).write_bytes(trace.read_bytes())
        with redirect_stdout(io.StringIO()):
            summarize(argparse.Namespace(work_dir=retained))
        replay = json.loads((retained / 'trace_replay_summary.json').read_text())
        assert all(item['request_npu']['tasks'] == 2 for item in replay['observations'])
        try:
            summarize(argparse.Namespace(work_dir=retained))
        except FileExistsError:
            pass
        else:
            raise AssertionError('Offline replay must refuse output overwrite')
    print('offline self-check passed; no SDK/NPU import')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'run', 'child', 'summarize', 'self-check'), required=True)
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--extracted', type=Path, default=EXTRACTED)
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--devices', default='npu:2')
    parser.add_argument('--timeout', type=int, default=420, help='Per child, seconds (30..600)')
    args = parser.parse_args()
    if args.mode == 'self-check':
        return self_check()
    if args.work_dir is None or not 30 <= args.timeout <= 600:
        parser.error('--work-dir is required and --timeout must be between 30 and 600')
    if args.mode == 'child' and args.case is None:
        parser.error('child requires --case')
    return {'prepare': prepare, 'run': run, 'child': child, 'summarize': summarize}[args.mode](args)


if __name__ == '__main__':
    sys.exit(main())
