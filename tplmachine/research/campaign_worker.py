"""Bounded configuration-derived compiler corpus and single-mm audit phases.

These probes use initialized tensors, never model weights. Audits are not selector
performance labels; training only targets official compiler estimated cycles.
"""
import argparse
from contextvars import ContextVar
from contextlib import contextmanager
import math
import os
from pathlib import Path
import time

from ..io import InputError, canonical, digest, file_digest, read_json, write_json

_timings = ContextVar("phase_timings", default=None)

ROWS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]


class PhaseError(InputError):
    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


@contextmanager
def stage(name):
    started=time.monotonic()
    try:
        yield
    except PhaseError:
        raise
    except Exception as exc:
        raise PhaseError(name, type(exc).__name__ + ': ' + str(exc)[:1200]) from exc
    finally:
        events=_timings.get()
        if events is not None:events.append({'stage':name,'elapsed_s':time.monotonic()-started,'scope':'inclusive wall time; nested stages must not be summed'})


def proof(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': file_digest(path)}


def verify_files(files):
    if not isinstance(files, list) or not files:
        raise InputError('nonempty evidence file list required')
    for item in files:
        if file_digest(item['path']) != item['sha256']:
            raise InputError('evidence hash mismatch: ' + str(item['path']))


def collect_phase(args, root, result):
    from .improvement_model import run, generate
    from .watchdog import observe
    collection = root / 'collection'
    rows = getattr(args, 'rows', ROWS)
    with stage('workload_generation'):
        summary = run(args.config, args.model, args.data_root, collection,
                      rows=rows, workers=args.workers, train=False)
    with stage('compile'):
        result.update(summary=str(collection / 'summary.json'),
                      sample_index=str(collection / 'sample_index.json'), collection=summary)
        task = min((t for t in generate(args.config, args.model, args.data_root, [min(rows)]) if t.get('operator','aten.mm.default')=='aten.mm.default'),
                   key=lambda task: task['shape'][1] * task['shape'][2])
        write_json(root / 'probe_task.json', task)
        edf = root / 'probe.edf'
        cache = Path(args.data_root).resolve() / 'compiler-cache'
        cache.mkdir(parents=True, exist_ok=True)
        receipt = observe(['furiosa-tcc', '--target-npu', 'renegade-8pe',
                           '--cache-root', str(cache), '--output', str(edf), task['source']],
                          root / 'probe_compile.log', timeout=900,
                          env=dict(os.environ, RAYON_NUM_THREADS='5'))
        if receipt['returncode'] or receipt.get('status') == 'timeout' or not edf.is_file():
            raise InputError('representative EDF compile failed: ' + receipt.get('log_tail', str(receipt))[:1000])
        prepared = {'schema': 'tclmachine.prepared-probe.v1', 'task': task,
                    'model': args.model, 'shape': task['shape'],
                    'source': proof(task['source']), 'edf': proof(edf),
                    'source_config': proof(args.config),
                    'template': {**proof(Path(__file__).with_name('tiny_mm.py') if task.get('implementation')=='tiny_ve' else Path(__file__).parents[1] / 'aten_kernels.py'), 'symbol': 'tiny_mm.mm' if task.get('implementation')=='tiny_ve' else 'aten_kernels.mm',
                                 'route': 'public furiosa.tcl.specialize_kernel'},
                    'target': 'renegade-8pe', 'rayon_threads': 5, 'compile_timeout_s': 900,
                    'compile_s': receipt['wall_s'], 'selector_label_eligible': False,
                    'scope': 'configuration-derived initialized BF16 single mm; not full model support'}
        write_json(root / 'prepared_probe.json', prepared)
        result.update(prepared_probe=str(root / 'prepared_probe.json'),
                      compile_s=receipt['wall_s'], model=args.model)


def execute_phase(args, root, result):
    started = time.monotonic()
    with stage('resource_admission'):
        prepared = read_json(args.prepared)
        verify_files([prepared['source'], prepared['edf'], prepared['source_config'], prepared['template']])
        task = prepared['task']
        m, k, n = task['shape']
        if any(type(v) is not int or v < 1 for v in (m, k, n)) or m > 4096:
            raise InputError('prepared probe needs positive mm dimensions and m<=4096')
        from .watchdog import memory_budget
        budget = memory_budget()
        available = budget.get('available_bytes')
        if available is None or (m*k + k*n + m*n)*24 > available - budget['reserve_bytes']:
            raise InputError('probe exceeds available host-memory admission budget')
        import torch
        import furiosa.torch as ft
        from furiosa.torch.profiler import Profiler
        from .npu_lease import npu_lease as npu_lock
        from ..evidence import coverage
        from .l2_rules import compare
        torch.set_num_threads(4)
        torch.manual_seed(1937)
        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        rhs = (torch.randn(k, n) / math.sqrt(k)).to(torch.bfloat16)
        reference = (lhs.double() @ rhs.double()).to(torch.bfloat16)
        ft.config.set_cpu_fallback(False)
        ft.set_fusion(8)
        ft.set_mesh_kind(ft.MeshKind.Single())
        result.update(model=task['model'], role=task['role'], shape=task['shape'],
                      prepared=proof(args.prepared), source=prepared['source'], edf=prepared['edf'],
                      fusion=8, mesh='Single', cpu_fallback=False, seed=1937,
                      input_dtype='bfloat16', accumulator_dtype='float32', output_dtype='bfloat16',
                      timing_scope='active execution phase including local preparation; NPU lease wait excluded',
                      evidence_files=[proof(args.prepared), prepared['source'], prepared['edf'],
                                      prepared['source_config'], prepared['template']])
    # Existing fxbex.settings adopts FXBEX_NPU_LOCK_FD without releasing the parent lease.
    with stage('resource_admission'):
        lease = npu_lock()
        admission_started = time.monotonic()
        try:
            lease.__enter__()
        finally:
            result['npu_admission_wait_s'] = time.monotonic() - admission_started
    try:
        with torch.inference_mode():
            with stage('npu_execution'):
                x, w = lhs.to('furiosa:0'), rhs.to('furiosa:0')
                stream = ft.current_stream(torch.device('furiosa:0'))
                stream.synchronize()
            # Capture loading and enough completed calls to establish SDK clock/task
            # references. This audit is not a latency measurement or timing label.
            result['profiling_scope']='program load and 20 completed resident calls'
            events = []
            for attempt in range(3):
                trace = root / ('probe_trace_' + str(attempt) + '.json')
                with stage('npu_execution'):
                    call_start = time.monotonic()
                    with Profiler(str(trace)):
                        if attempt==0:
                            load_start=time.monotonic()
                            program = ft.Runnable(ft.ir.Runnable.from_serialized_edf(Path(prepared['edf']['path']).read_bytes())).to('furiosa:0')
                            result['load_s']=time.monotonic()-load_start
                        for _ in range(20):
                            output = program(x, w)
                            stream.synchronize()
                    result.setdefault('profiled_calls_s', []).append(time.monotonic() - call_start)
                    actual = output[0] if isinstance(output, (tuple, list)) else output
                with stage('trace_evidence'):
                    if trace.is_file():
                        result['evidence_files'].append(proof(trace))
                        events = read_json(trace)['traceEvents']
                    else:
                        events = []
                # Host-only events do not establish device execution.
                if not coverage(events,1)['unknown_graphs']:
                    break
            result['profiled_call_s'] = sum(result['profiled_calls_s'])
            with stage('numerical'):
                result['numerical'] = compare(actual, reference, {'atol': .02, 'rtol': .02})
                if not result['numerical']['passed']:
                    raise InputError('independent double-accumulation BF16 oracle mismatch')
            with stage('trace_evidence'):
                result['coverage'] = coverage(events, 1)
                result['cpu_routes'] = cpu_routes(events)
                result['trace'] = str(trace)
                if result['coverage']['unknown_graphs'] or result['cpu_routes']:
                    raise InputError('official trace must prove one task UID group and zero CPU routes')
    finally:
        lease.__exit__(None, None, None)
        result['execution_with_admission_wait_s'] = time.monotonic() - started
        result['execution_wall_s'] = result['execution_with_admission_wait_s'] - result['npu_admission_wait_s']


def cpu_routes(events):
    return sum(any(marker in event.get('name', '').lower()
                   for marker in ('run_by_cpu', 'run_on_cpu', 'cpu_fallback')) for event in events)


def train_phase(args, root, result):
    from ..improvement import fit_tool_surrogate
    with stage('compile'):
        from ..io import iter_sample_index
        paths = read_json(args.indexes)
        if not isinstance(paths, list) or not paths or any(not isinstance(p, str) for p in paths):
            raise InputError('--indexes must name a JSON list of sample_index.json paths')
        combined = {}
        for path in paths:
            for row in iter_sample_index(path):
                contexts = combined.setdefault(row['key'], {})
                for context in row['contexts']:
                    contexts[digest(context)] = context
        index = [{'key': key, 'contexts': list(contexts.values())} for key, contexts in sorted(combined.items())]
        from ..io import write_sample_index
        write_sample_index(root / 'sample_index.json', index)
        # Parent owns the campaign feedback lease across this phase. SQLite still
        # serializes short transactions; fitting never promotes a hardware model.
        proposal = fit_tool_surrogate(args.data_root, root, root / 'models/compiler-estimate')
        models = {context['model'] for row in index for context in row['contexts'] if context.get('model')}
        result.update(proposal=proposal, proposal_status=proposal['status'],
                      target='compiler_estimated_cycles', model_count=len(models),
                      models=sorted(models), sample_count=len(index),
                      objective='validation_mean_abs_log_error',
                      objective_score=proposal.get('validation_mean_abs_log_error'),
                      hardware_predictor_changed=False, sample_index=str(root / 'sample_index.json'))


def record_phase(args, root, result):
    from ..improvement import Workspace
    from ..evidence import coverage
    with stage('trace_evidence'):
        audit = read_json(args.audit)
        verification_error = None
        try:
            if audit.get('status') == 'passed':
                verify_files(audit['evidence_files'])
                if not any(item == audit['prepared'] for item in audit['evidence_files']):
                    raise InputError('prepared manifest missing from audit evidence')
                prepared = read_json(audit['prepared']['path'])
                for item in (prepared['source'], prepared['edf'], prepared['source_config'], prepared['template']):
                    if item not in audit['evidence_files']:
                        raise InputError('prepared provenance missing from evidence')
                if str(Path(audit['trace']).resolve()) not in {item['path'] for item in audit['evidence_files']}:
                    raise InputError('official trace missing from evidence')
                events = read_json(audit['trace'])['traceEvents']
                if (coverage(events, 1)['unknown_graphs'] or cpu_routes(events)
                        or audit.get('numerical', {}).get('passed') is not True
                        or audit.get('cpu_fallback') is not False or audit.get('selector_label_eligible') is not False):
                    raise InputError('audit lacks numerical/NPU evidence or has performance label eligibility')
            elif audit.get('evidence_files'):
                verify_files(audit['evidence_files'])
        except Exception as exc:
            verification_error = type(exc).__name__ + ': ' + str(exc)[:1000]
        work = Workspace(args.data_root)
        try:
            if audit.get('status') == 'passed' and verification_error is None:
                record = {'audit': proof(args.audit), 'record': audit, 'kind': 'non_performance_initialized_mm_audit',
                          'selector_label_eligible': False}
                with work.db:
                    work.db.execute('CREATE TABLE IF NOT EXISTS audits (id TEXT PRIMARY KEY, record TEXT)')
                    work.db.execute('INSERT OR IGNORE INTO audits VALUES(?,?)', (digest(record), canonical(record)))
                result.update(audit_status='passed', stored=True, artifact_kind=record['kind'])
            else:
                failure_stage = 'trace_evidence' if verification_error else audit.get('stage', 'npu_execution')
                row = {'stage': failure_stage, 'sample_key': digest(proof(args.audit)),
                       'message': verification_error or audit.get('first_error', 'single-mm audit failed'),
                       'operator': 'aten.mm.default', 'dtype': 'bfloat16',
                       'owner_domain': 'TCLMachine-rule', 'owner': 'FHA',
                       'context': {'audit': str(Path(args.audit).resolve()), 'model': audit.get('model'),
                                   'shape': audit.get('shape'), 'owner_domain': 'TCLMachine-rule'},
                       'tool_scope': digest({'rule': 'public aten_kernels.mm'})}
                work.issue(row)
                result.update(audit_status='failed', stored=False, owner_domain='TCLMachine-rule',
                              owner='FHA', first_error=row['message'])
            result['feedback'] = work.report(root / 'feedback')
        finally:
            work.close()


def run_phase(args):
    root = Path(args.output).resolve()
    if root.exists():
        raise InputError('preserve phase outputs; use a new output directory')
    root.mkdir(parents=True)
    result = {'schema': 'tclmachine.campaign-phase.v1', 'phase': args.phase,
              'status': 'passed', 'stage': {'collect': 'compile', 'execute': 'npu_execution',
                                           'train': 'compile', 'record': 'trace_evidence'}[args.phase],
              'selector_label_eligible': False,
              'scope': 'configuration-derived single-mm research; no full model acceptance'}
    timings=[];token=_timings.set(timings)
    try:
        {'collect': collect_phase, 'execute': execute_phase,
         'train': train_phase, 'record': record_phase}[args.phase](args, root, result)
    except Exception as exc:
        result.update(status='failed', stage=getattr(exc, 'stage', 'resource_admission'),
                      first_error=type(exc).__name__ + ': ' + str(exc)[:1200])
    finally:
        _timings.reset(token)
    result['stage_timings']=timings
    result['llm_usage']={'calls':0,'input_tokens':0,'output_tokens':0,'scope':'mechanical phase worker only'}
    from ..diagnostics import diagnose
    write_json(root/'diagnosis.json',diagnose(result))
    result['diagnosis']=str(root/'diagnosis.json')
    write_json(root / 'result.json', result)
    return result


def main(argv=None):
    if os.name=='posix':
        import resource
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='phase', required=True)
    collect = sub.add_parser('collect')
    for flag in ('config', 'model', 'data-root', 'output'):
        collect.add_argument('--' + flag, required=True)
    collect.add_argument('--workers', type=int, default=4)
    collect.add_argument('--rows', type=int, nargs='+', default=ROWS)
    execute = sub.add_parser('execute')
    execute.add_argument('--prepared', required=True)
    execute.add_argument('--output', required=True)
    for phase, input_flag in (('train', 'indexes'), ('record', 'audit')):
        child = sub.add_parser(phase)
        for flag in (input_flag, 'data-root', 'output'):
            child.add_argument('--' + flag, required=True)
    result = run_phase(parser.parse_args(argv))
    print(canonical(result))
    return 0 if result['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
