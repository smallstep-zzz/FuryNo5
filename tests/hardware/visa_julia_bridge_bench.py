"""Compare real Julia-1 choice40 fxbX requests with the NPU lease held."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from hashlib import file_digest
import json
import math
from pathlib import Path
import socket
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
from zipfile import ZipFile


def _sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def _fixtures(path):
    with ZipFile(path) as archive:
        billing = json.loads(archive.read('manifest.json'))['io_contract']['example_input']
    shipping = deepcopy(billing)
    shipping['state'] = 'My package never arrived.'
    return [billing, shipping]


def _row(request):
    question = request['questions']['team']
    return dict(state=request['state'], question=question['instructions'], type=question['type'],
                options=list(question['criteria'].values()))


def _stats(samples):
    return {'samples': len(samples), 'p50_ms': median(samples),
            'p95_ms': sorted(samples)[math.ceil(.95*len(samples))-1], 'raw_ms': samples}


def _tcl_profile(artifact):
    events = json.loads(artifact.read_text())['traceEvents']
    tasks = [entry for entry in events if '::Task' in entry.get('name', '')]
    cpu = [entry for entry in events if any(name in entry.get('name', '').lower()
                                            for name in ('run_by_cpu', 'cpu_fallback'))]
    if not tasks or cpu:
        raise RuntimeError('Official Torch SDK trace did not validate NPU execution')
    return {'tcl_npu_tasks': len(tasks), 'cpu_model_fallback_events': len(cpu),
            'tcl_trace_sha256': _sha(artifact)}


def staged_smoke(incumbent, candidate, output):
    """Prove both backends' dataflow with separate NPU residency epochs."""
    from fxbex.bundled import activate
    from fxbex.package import extract
    from fxbex.runtime import Session, environment
    from fxbex.settings import delegate_npu_lock, npu_lock
    import os
    import torch
    from transformers import AutoTokenizer
    from tplmachine.research.npu_lease import external_owners

    output.mkdir(parents=True, exist_ok=False)
    fixtures = _fixtures(incumbent)
    _json(output/'fixtures.json', fixtures)
    report = {'status': 'running', 'mode': 'sequenced_native_embedding_then_tcl_tail',
              'server': socket.gethostname(), 'profile': 'choice40',
              'incumbent_sha256': _sha(incumbent), 'candidate_sha256': _sha(candidate),
              'device_latency_comparable': False}
    _json(output/'result.json', report)
    torch.set_num_threads(2)
    try:
        with npu_lock() as lease, delegate_npu_lock(lease), torch.inference_mode(), extract(candidate) as root:
            if owners := external_owners():
                raise RuntimeError(f'NPU occupied before native stage by {owners}')
            manifest = json.loads((root/'manifest.json').read_bytes())
            with activate(root, manifest) as adapter_class:
                from julia_rngd.data import sequence
                from julia_rngd.visa_adapter import NativeEmbedding

                contract = adapter_class.preflight(root)
                tokenizer = AutoTokenizer.from_pretrained(root/'tokenizer', local_files_only=True)
                padded = []
                for fixture in fixtures:
                    ids = sequence(tokenizer, _row(fixture), max_length=128, head_length=96, strict=True)['ids']
                    if len(ids) > 40:
                        raise ValueError('Frozen fixture exceeds choice40 ABI')
                    padded.append(torch.tensor([ids + [tokenizer.pad_token_id]*(40-len(ids))], dtype=torch.int32))
                native = output/'native-embedding.jsonl'
                os.environ['FURYNO5VISA_JULIA_PROFILE'] = str(native)
                try:
                    timestamp = perf_counter_ns()
                    with ExitStack() as stack:
                        embedding = NativeEmbedding(root, output, stack, contract, lease=lease)
                        rows = {tuple(ids[0].tolist()): embedding(ids) for ids in padded}
                    report['native_epoch_wall_ms'] = (perf_counter_ns()-timestamp)*1e-6
                finally:
                    os.environ.pop('FURYNO5VISA_JULIA_PROFILE', None)
                events = [json.loads(line) for line in native.read_text().splitlines()]
                native_tasks = [x for x in events if x.get('target') == 'span::npu'
                                and x.get('span', {}).get('kernel') == 'fury_visa_gather::lookup']
                if len(native_tasks) != 2*len(fixtures) or {x['span']['tid'] for x in native_tasks} != {0, 1}:
                    raise RuntimeError('Official Opt trace must cover two active clusters for each fixture')
                report.update(native_task_count=len(native_tasks), native_trace_sha256=_sha(native))
                if owners := external_owners():
                    raise RuntimeError(f'NPU remains occupied after native release by {owners}')
                import furiosa.torch as sdk
                from furiosa.torch.profiler import Profiler
                from julia_rngd.adapter import Adapter as LegacyAdapter

                sdk.set_fusion(8)
                sdk.set_mesh_kind(sdk.MeshKind.Single())
                sdk.config.set_cpu_fallback(False)
                with ExitStack() as stack:
                    core = LegacyAdapter(root, output, stack)
                    tail = core.runtime
                    core.runtime = SimpleNamespace(predict=lambda xs: tail.predict([rows[tuple(xs[0][0].tolist())],
                                                                                   *xs[1:]]))
                    with Profiler(str(output/'tcl-tasks.json')):
                        actual = [(core.predict(request), core.logits([_row(request)])[0]) for request in fixtures]
                    status = tail.merged_status['forward']
                    if not status['merged_runnables'].startswith('used') or status['groups'] != contract['merged_groups']:
                        raise RuntimeError('Staged TCL tail did not keep all remaining merged Runnables')
                    if sdk.config.get_cpu_fallback():
                        raise RuntimeError('Staged TCL tail enabled model CPU fallback')
                    report.update(tcl_merged=status, **_tcl_profile(output/'tcl-tasks.json'))
            with Session(incumbent, report_dir=output/'reference-session') as session:
                reference = [(session.predict(request), session.adapter.logits([_row(request)])[0])
                             for request in fixtures]
            if actual != reference:
                report.update(actual=actual, reference=reference)
                raise RuntimeError('Staged FP32 logits or typed outputs differ from the published TCL model')
        report.update(status='passed', sdk=environment(), bit_exact_fp32_logits=len(fixtures),
                      exact_typed_answers=len(fixtures), results=actual)
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        _json(output/'result.json', report)


def handoff_bench(incumbent, candidate, output, staged_result, samples):
    """Measure real isolated requests whose device ownership switches per call."""
    import os
    import torch
    from fxbex.runtime import Session, environment
    from fxbex.settings import delegate_npu_lock, npu_lock
    from tplmachine.research.npu_lease import external_owners

    output.mkdir(parents=True, exist_ok=False)
    fixtures = _fixtures(incumbent)
    saved = json.loads(staged_result.read_text())
    if saved['status'] != 'passed' or saved['incumbent_sha256'] != _sha(incumbent):
        raise RuntimeError('A matching passing staged numerical result is required')
    reference = [value[0] for value in saved['results']]
    report = {'status': 'running', 'server': socket.gethostname(), 'sdk': environment(),
              'profile': 'choice40', 'route': 'experimental_visa_tcl_device_handoff',
              'basis': 'fxbx.Session.predict', 'incumbent_sha256': _sha(incumbent),
              'candidate_sha256': _sha(candidate), 'first_call_excluded': True,
              'additional_warmups_excluded': 8, 'opens_device_twice_per_request': True}
    _json(output/'result.json', report)
    torch.set_num_threads(2)
    try:
        with npu_lock() as lease, delegate_npu_lock(lease), torch.inference_mode():
            if owners := external_owners():
                raise RuntimeError(f'NPU occupied by {owners}')
            with Session(candidate, report_dir=output) as session:
                def call(index):
                    start = perf_counter_ns()
                    value = session.predict(fixtures[index])
                    elapsed = (perf_counter_ns()-start)*1e-6
                    if value != reference[index]:
                        raise RuntimeError('Handoff public request differs from the incumbent')
                    return elapsed

                report['first_ms'] = call(0)
                _json(output/'result.json', report)
                for i in range(8):
                    call(i % len(fixtures))
                timing = [call(i % len(fixtures)) for i in range(samples)]
                report.update(_stats(timing))
                _json(output/'result.json', report)
                native = output/'native-embedding.jsonl'
                os.environ['FURYNO5VISA_JULIA_PROFILE'] = str(native)
                try:
                    call(1)
                finally:
                    os.environ.pop('FURYNO5VISA_JULIA_PROFILE', None)
                report['profiled_worker_lifecycle_wall_ms'] = session.adapter.last_profiled_handoff_ms
                report.update(_tcl_profile(output/'tcl-tasks.json'))
                native_events = [json.loads(line) for line in native.read_text().splitlines()]
                if {event['span']['tid'] for event in native_events if event.get('target') == 'span::npu'} != {0, 1}:
                    raise RuntimeError('Public NPU handoff lacked an Opt trace on both clusters')
                report.update(native_trace_sha256=_sha(native), exact_typed_answers=len(fixtures))
        report['status'] = 'passed'
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        _json(output/'result.json', report)


def tcl_bench(incumbent, output, samples):
    from fxbex.runtime import Session, environment
    from fxbex.settings import delegate_npu_lock, npu_lock
    from furiosa.torch.profiler import Profiler
    import torch
    import furiosa.torch as sdk
    from tplmachine.research.npu_lease import external_owners

    output.mkdir(parents=True, exist_ok=False)
    fixtures = _fixtures(incumbent)
    fixtures_path = output/'fixtures.json'
    _json(fixtures_path, fixtures)
    report = {'status': 'running', 'server': socket.gethostname(), 'sdk': environment(),
              'profile': 'choice40', 'first_call_excluded': True, 'additional_warmups_excluded': 8,
              'route': 'tcl', 'package_sha256': _sha(incumbent), 'fixtures_sha256': _sha(fixtures_path),
              'basis': 'fxbx.Session.predict'}
    result_path = output/'result.json'
    _json(result_path, report)

    def measure(call, request):
        start = perf_counter_ns()
        value = call(request)
        return value, (perf_counter_ns()-start)*1e-6

    try:
        torch.set_num_threads(2)
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        sdk.config.set_cpu_fallback(False)
        with npu_lock() as lease, delegate_npu_lock(lease), torch.inference_mode():
            if owners := external_owners():
                raise RuntimeError(f'NPU occupied by {owners}')
            with Session(incumbent, report_dir=output) as session:
                cold, first_ms = measure(session.predict, fixtures[0])
                for j in range(8):
                    session.predict(fixtures[j % len(fixtures)])
                measured = [measure(session.predict, fixtures[j % len(fixtures)]) for j in range(samples)]
                answers = [session.predict(request) for request in fixtures]
                if cold != answers[0] or any(value != answers[j % len(fixtures)] for j, (value, _) in enumerate(measured)):
                    raise RuntimeError('Incumbent typed results changed within the same benchmark')
                with Profiler(str(output/'tcl-tasks.json')):
                    session.predict(fixtures[1])
                if sdk.config.get_cpu_fallback():
                    raise RuntimeError('Incumbent model CPU fallback enabled')
                report.update(first_ms=first_ms, answers=answers, merged=session.adapter.runtime.merged_status['forward'],
                              **_stats([elapsed for _, elapsed in measured]), **_tcl_profile(output/'tcl-tasks.json'))
        report['status'] = 'passed'
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        _json(result_path, report)


def main(argv=None):
    from tplmachine.visa_julia_bridge import SOURCE_SHA256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('incumbent', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--samples', type=int, default=101)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--staged-smoke', action='store_true')
    mode.add_argument('--handoff-reference', type=Path)
    args = parser.parse_args(argv)
    if args.samples < 2:
        parser.error('--samples must be at least 2')
    if _sha(args.incumbent) != SOURCE_SHA256:
        raise ValueError('Unexpected public incumbent digest')
    output = args.output.resolve()
    if args.staged_smoke or args.handoff_reference is not None:
        if args.candidate is None:
            parser.error('Hybrid execution requires --candidate')
        if args.staged_smoke:
            return staged_smoke(args.incumbent, args.candidate, output)
        return handoff_bench(args.incumbent, args.candidate, output, args.handoff_reference, args.samples)
    if args.candidate is not None:
        parser.error('--candidate requires --staged-smoke or --handoff-reference')
    return tcl_bench(args.incumbent, output, args.samples)


if __name__ == '__main__':
    main()
