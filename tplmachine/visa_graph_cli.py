"""Build, package and check the opt-in FuryNo5vISA graph route."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from .compile_job import run_compiler
from .io import InputError, file_digest, read_json, write_json
from .visa_v2 import OPT_VERSION, compile_options, static_schedule


def prepare(exported, output, *, whole=False, aligned=False, dm=False):
    from .visa_graph import plan_export, tcl_baseline
    from .visa_graph_build import generate_graph_project

    exported = Path(exported).resolve(strict=True)
    plan, constants = plan_export(exported)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'plan.json', plan)
    weights = output/'weights'
    weights.mkdir()
    import torch

    for name, tensor in constants.items():
        dtype = plan['values'][name]['dtype']
        (weights/f'{name}.{dtype}').write_bytes(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    generated = generate_graph_project(plan, output/'project', whole=whole or dm, aligned=aligned or dm, dm=dm)
    paths = ['plan.json', *sorted(str(path.relative_to(output)) for path in weights.iterdir())]
    paths += [str(path.relative_to(output)) for path in sorted((output/'project').rglob('*')) if path.is_file()]
    try:
        baseline = tcl_baseline(plan)
        (output/'baseline.tc').write_text(baseline.dsl)
        paths.append('baseline.tc')
        comparison = {'status': 'available', 'source_sha256': file_digest(output/'baseline.tc'),
                      'input_ids': baseline.input_ids, 'semantic_digest': baseline.semantic_digest}
    except InputError as error:
        comparison = {'status': 'unavailable', 'reason': str(error)}
    report = {'schema': 'furyno5.visa-graph-build.v1', 'name': 'FuryNo5vISA',
              'status': 'generated', 'export_sha256': plan['source_export_sha256'],
              'sources': {path: file_digest(output/path) for path in paths},
              'semantic_steps': len(plan['steps']), 'runtime_steps': len(generated['kernels']),
              'generated': generated, 'kernel_schedules': {},
              'tcl_comparison': comparison}
    write_json(output/'build.json', report)
    return output, report


def _compile(command, log_path, project, *, env, timeout, memory_limit):
    with log_path.open('xb') as log:
        return run_compiler(command, log=log, env=env, timeout=timeout, memory_limit=0,
                            split_seconds=0, cgroup_memory_limit=memory_limit, cwd=project)


def compile_graph(root, report, *, cargo='cargo', timeout=None, memory_limit=77_000_000_000, schedules=False):
    import fcntl

    with (root/'compile.lock').open('ab') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise InputError('A compiler already owns this graph build') from error
        report_path = root/'build.json'
        if report_path.is_file():
            report = read_json(report_path)
        return _compile_graph_attempt(root, report, cargo=cargo, timeout=timeout,
                                      memory_limit=memory_limit, schedules=schedules)


def _compile_graph_attempt(root, report, *, cargo, timeout, memory_limit, schedules):
    project = root/'project'
    if not isinstance(report, dict) or report.get('schema') != 'furyno5.visa-graph-build.v1':
        raise InputError('Expected a FuryNo5vISA graph build')
    if any(file_digest(root/path) != sha for path, sha in report['sources'].items()):
        raise InputError('Graph sources or constants changed after generation')
    if report.get('status') not in {'generated', 'compiling', 'compile_failed', 'artifact_check_failed'}:
        raise InputError('An already linked or unknown graph build cannot be compiled again')
    compiled = root/'compiled'
    prior_outputs = [path for path in (compiled, project/'target', project/'static-target') if path.exists()]
    if prior_outputs:
        history = root/'compile-attempts'
        history.mkdir(exist_ok=True)
        attempt = Path(tempfile.mkdtemp(prefix='attempt-', dir=history))
        write_json(attempt/'build.json', report)
        for path in prior_outputs:
            path.rename(attempt/path.name)
    compiled.mkdir()
    for key in ('returncode', 'failure_stage', 'failure_kind', 'error', 'toolchain', 'compiled_files'):
        report.pop(key, None)
    report.update(status='compiling', kernel_schedules={})
    write_json(root/'build.json', report)
    env = dict(os.environ, CARGO_TARGET_DIR=str(project/'target'),
               FURIOSA_OPT_OUT_DIR=str(compiled/'compiler'))
    phase = 'toolchain'
    try:
        version = subprocess.run([cargo, 'furiosa-opt', '--version'], cwd=project, check=True,
                                 capture_output=True, text=True, timeout=15).stdout.strip()
        if OPT_VERSION not in version.split():
            raise InputError(f'Expected cargo-furiosa-opt {OPT_VERSION}, found {version!r}')
        report['toolchain'] = version
        phase = 'link'
        code = _compile([cargo, 'furiosa-opt', 'build', '--release', '--bin', 'fury-visa-graph'],
                        compiled/'link.log', project, env=env, timeout=timeout, memory_limit=memory_limit)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        kind = 'timeout' if isinstance(error, subprocess.TimeoutExpired) else 'error'
        report.update(status='compile_failed', failure_stage=phase, failure_kind=kind, error=str(error))
        write_json(root/'build.json', report)
        return report
    if code:
        report.update(status='compile_failed', failure_stage='link', returncode=code)
        write_json(root/'build.json', report)
        return report

    native = project/'target/release/fury-visa-graph'
    registry_dir = compiled/'registry'
    registry_dir.mkdir()
    try:
        subprocess.run([str(native), 'inspect', '--output-dir', str(registry_dir)],
                       cwd=project, check=True, timeout=30)
        entries = read_json(registry_dir/'registry.json')['entries']
        expected = report['generated']['kernels']
        if [(row['step'], row['entry'], row['image']) for row in entries] != [
                (row['step'], row['entry'], row['image']) for row in expected]:
            raise InputError('Native registry differs from the planned runtime entries')
        for entry in entries:
            if entry['image'] != entry['step'] + '.bin' or not (registry_dir/entry['image']).stat().st_size:
                raise InputError('Missing or invalid linked image')
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        report.update(status='artifact_check_failed', error=str(error))
        write_json(root/'build.json', report)
        return report
    artifacts = [native, *sorted(registry_dir.iterdir())]

    if schedules:
        static_root = compiled/'schedules'
        static_root.mkdir()
        for entry in entries:
            work = static_root/entry['step']
            work.mkdir()
            schedule = work/'schedule.json'
            visa = work/'kernel.visa'
            command = [cargo, 'furiosa-opt', 'compile', '--exact', entry['entry'].split('::', 1)[1],
                       '--dump-schedule', str(schedule), '--dump-visa', str(visa)]
            static_env = dict(env, CARGO_TARGET_DIR=str(project/'static-target'),
                              FURIOSA_OPT_OUT_DIR=str(work/'compiler'))
            row = {'status': 'unavailable'}
            try:
                code = _compile(command, work/'compile.log', project, env=static_env,
                                timeout=timeout, memory_limit=memory_limit)
                row['returncode'] = code
                if code == 0:
                    summary = static_schedule(read_json(schedule))
                    if summary is None or visa.stat().st_size == 0:
                        raise InputError('Expected a supported schedule and nonempty vISA dump')
                    row.update(status='available', schedule=summary)
                    artifacts.extend((schedule, visa))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                row['error'] = str(error)
            report['kernel_schedules'][entry['step']] = row

    report.update(status='linked_not_executed',
                  compiled_files={str(path.relative_to(root)): file_digest(path) for path in artifacts})
    write_json(root/'build.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog='FuryNo5vISA graph', description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    build = commands.add_parser('build', help='Plan and optionally compile an exported graph')
    build.add_argument('--exported', type=Path, required=True, help='Trusted torch.export .pt2')
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--compile', action='store_true')
    build.add_argument('--whole', action='store_true', help='Try one linked entry for a supported two-projection region')
    build.add_argument('--aligned', action='store_true', help='Try aligned output DMA mappings where admitted')
    build.add_argument('--dm', action='store_true', help='Try a whole pair with a directly compatible DM intermediate')
    build.add_argument('--schedules', action='store_true', help='Retain additional official per-image schedules')
    compile_options(build)
    build_again = commands.add_parser('compile', help='Compile a generated graph or retry a failed build')
    build_again.add_argument('build_dir', type=Path)
    build_again.add_argument('--schedules', action='store_true', help='Retain additional official per-image schedules')
    compile_options(build_again)
    audit = commands.add_parser('audit', help='Locate admission failures in a trusted exported graph')
    audit.add_argument('--exported', type=Path, required=True)
    audit.add_argument('--output', type=Path)
    package = commands.add_parser('package', help='Package a linked graph')
    package.add_argument('build_dir', type=Path)
    package.add_argument('--output', type=Path, required=True)
    package.add_argument('--tcl-observation', type=Path, help='Attach a TCC observation for the exact comparison TCL')
    validate = commands.add_parser('validate', help='Check a linked package in an independent fxbX process')
    validate.add_argument('package', type=Path)
    validate.add_argument('--exported', type=Path, required=True)
    validate.add_argument('--runtime-python', type=Path, required=True)
    validate.add_argument('--output', type=Path, required=True)
    compare = commands.add_parser('compare', help='Select from a sealed crossed hardware benchmark')
    compare.add_argument('build_dir', type=Path)
    compare.add_argument('evidence', type=Path)
    compare.add_argument('--minimum-gain-percent', type=float, default=3.0)
    compare.add_argument('--output', type=Path)
    observe = commands.add_parser('observe', help='Capture TCC artifacts and bounded REA evidence')
    observe.add_argument('tcl', type=Path)
    observe.add_argument('--output', type=Path, required=True)
    observe.add_argument('--tcc', default='furiosa-tcc')
    observe.add_argument('--rea-script', type=Path)
    observe.add_argument('--rea-target', type=Path, action='append', default=[])
    observe.add_argument('--timeout', type=int, help='Optional diagnostic timeout in seconds per TCC command')
    observe.add_argument('--memory-limit-bytes', type=int, default=77_000_000_000)
    rea = commands.add_parser('rea', help='Inspect exact existing FXB/FXBX archives with REA')
    rea.add_argument('targets', type=Path, nargs='+')
    rea.add_argument('--rea-script', type=Path, required=True)
    rea.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action in {'build', 'compile'}:
            if args.action == 'build' and args.schedules and not args.compile:
                raise InputError('--schedules requires --compile')
            if args.timeout is not None and args.timeout <= 0:
                raise InputError('Compile timeout must be positive')
            if args.action == 'build':
                root, result = prepare(args.exported, args.output, whole=args.whole, aligned=args.aligned, dm=args.dm)
            else:
                root = args.build_dir.resolve(strict=True)
                result = read_json(root/'build.json')
            if args.action == 'compile' or args.compile:
                result = compile_graph(root, result, cargo=args.cargo, timeout=args.timeout,
                                       memory_limit=args.memory_limit_bytes, schedules=args.schedules)
        elif args.action == 'observe':
            from .visa_observe import observe_tcl
            result = observe_tcl(args.tcl, args.output, compiler=args.tcc, rea_script=args.rea_script,
                                 rea_targets=args.rea_target, timeout=args.timeout,
                                 memory_limit=args.memory_limit_bytes)
        elif args.action == 'audit':
            from .visa_graph_audit import audit_export
            result = audit_export(args.exported)
            if args.output is not None:
                write_json(args.output, result)
        elif args.action == 'rea':
            from .visa_observe import inspect_rea
            result = inspect_rea(args.rea_script, args.targets, args.output)
        elif args.action == 'package':
            from .visa_graph_package import build_package
            result = build_package(args.build_dir, args.output, tcl_observation=args.tcl_observation)
        elif args.action == 'compare':
            from .visa_graph_selection import select_graph
            evidence = args.evidence.resolve(strict=True)
            result = select_graph(read_json(args.build_dir/'build.json'), read_json(evidence),
                                  evidence_root=evidence.parent,
                                  minimum_gain=args.minimum_gain_percent)
            if args.output is not None:
                write_json(args.output, result)
        else:
            from .visa_graph_package import validate_package
            result = validate_package(args.package, exported=args.exported,
                                      runtime_python=args.runtime_python, output=args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        if args.action == 'observe':
            return int(result['compilation']['status'] != 'compiled_not_executed')
        if args.action == 'rea':
            return int(any(row['status'] != 'observed' for row in result['targets']))
        return int(result.get('status') in {'failed', 'compile_failed', 'artifact_check_failed'})
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f'{error}\n')
