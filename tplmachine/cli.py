from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from .io import read_json, write_json, InputError, file_digest
from .ir import Program, Profile
from .validate import validate
from .simulate import simulate
from . import __version__


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == 'inspect-web':
        from .inspector.server import main as inspect_web
        return inspect_web(arguments[1:])
    if arguments and arguments[0] == 'inspect-hub':
        from .inspector.hub import main as inspect_hub
        return inspect_hub(arguments[1:])
    parser = argparse.ArgumentParser(prog=Path(sys.argv[0]).name if Path(sys.argv[0]).name in ("FuryNo5", "furyNo5") else "tplmachine", description="Performance hypotheses and explicit optional hardware tuning; not safety certification")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser('inspect-web', help='FXBX graph, original ATen regions, TCL and real NPU performance web app')
    sub.add_parser('inspect-hub', help='Local multi-server SSH controller and agent data gateway')
    for command in ("validate", "simulate", "tune"):
        p = sub.add_parser(command)
        p.add_argument("program")
        p.add_argument("--profile", required=True)
        p.add_argument("-o", "--output")
        if command == "simulate":
            p.add_argument("--strategy", choices=("critical", "source"), default="critical")
            p.add_argument("--native", help="explicit path to trusted Rust scheduler executable")
            p.add_argument("--calibration")
            p.add_argument("--db", help="local immutable result store")
        if command == "tune":
            p.add_argument("--space", required=True)
            p.add_argument("--max-candidates", type=int, default=256)
            p.add_argument("--calibration")
    p = sub.add_parser("fit")
    p.add_argument("measurements", help="JSON list of independent grouped measurements")
    p.add_argument("--allow-synthetic", action="store_true")
    p.add_argument("--coverage", type=float, default=0.9)
    p.add_argument("-o", "--output", required=True)
    p = sub.add_parser("compare")
    p.add_argument("expected")
    p.add_argument("actual")
    p.add_argument("--atol", type=float, default=1e-6)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("-o", "--output")
    p = sub.add_parser("inspect-schedule")
    p.add_argument("schedule")
    p.add_argument("--mapping", required=True)
    p.add_argument("-o", "--output")
    p = sub.add_parser("capture")
    p.add_argument("--project", required=True)
    p.add_argument("--kernel", required=True)
    p.add_argument("--package")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--allow-build-scripts", action="store_true")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("-o", "--output")
    p = sub.add_parser("fha-trials")
    p.add_argument("--in-features", type=int, required=True)
    p.add_argument("--out-features", type=int, required=True)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--chunks", type=int, nargs="+", required=True)
    p.add_argument("-o", "--output")
    p = sub.add_parser("fxbex-sidecar")
    p.add_argument("prediction")
    p.add_argument("--artifact", required=True, help="existing artifact to hash; it is never modified")
    p.add_argument("-o", "--output", required=True)
    p = sub.add_parser("support-plan", help="Resolve graph implementation contracts or emit resumable FHA requests")
    p.add_argument("model");p.add_argument("--registry",required=True);p.add_argument("--compiler",required=True);p.add_argument("-o","--output",required=True)
    p = sub.add_parser("register", help="Register a tested immutable ImplementationBundle")
    p.add_argument("bundle");p.add_argument("--registry",required=True);p.add_argument("-o","--output")
    p = sub.add_parser("optimize", help="Explicit public RNGD backend; adaptive supported-family tuning")
    p.add_argument("spec");p.add_argument("--output",required=True)
    p.add_argument("--max-trials",type=int,default=6);p.add_argument("--deliver",action="store_true")
    p.add_argument("--strategy",choices=['adaptive','rule'],default='adaptive')
    p.add_argument('--profile',help='compatible versioned effective-cost profile, no shape-specific environment key')
    p = sub.add_parser('improve', help='Explicit tool-first data/feedback mode; never deploys or repairs a kernel')
    p.add_argument('--config', required=True, help='Existing model config.json; weights are not opened')
    p.add_argument('--model', required=True)
    p.add_argument('--data-root', default=str(Path.home()/'.cache/TCLMachine/improvement'))
    p.add_argument('--rows', type=int, nargs='+', default=[1,2,4,8,16,32,64,128,256,512,1024,2048])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--train-surrogate', action='store_true', help='Optional compiler-cost prior, not hardware predictor')
    p.add_argument('-o','--output', required=True, help='New durable report directory; keep trained models here')
    p = sub.add_parser('audit-tcl', help='Estimate every written TCL once and generate a model-independent cost report; no EDF/NPU')
    p.add_argument('--sources', action='append', default=[], help='TCL file/directory; repeat for multiple models')
    p.add_argument('--plan', action='append', default=[], help='Optional .plan directory/execution-plan.json for contracts and call counts')
    p.add_argument('--data-root', help='Shared source/estimate cache; identical TCL is evaluated once')
    p.add_argument('--baseline', help='Previous report.json for declared-contract comparisons')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--total-threads', type=int, default=16)
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--slowdown-ratio', type=float, default=1.5)
    p.add_argument('--target', default='renegade-8pe')
    p.add_argument('-o', '--output', required=True)
    p = sub.add_parser('improvement-report', help='Deduplicated issue summary and minimal owner-routed packets')
    p.add_argument('--data-root', required=True)
    p.add_argument('--failures', help='Optional JSON list of structured failures from compiler/NPU workers')
    p.add_argument('-o','--output', required=True)
    p=sub.add_parser('diagnose',help='Evidence-triggered small bottleneck packet; no SDK required')
    p.add_argument('observation');p.add_argument('--cost');p.add_argument('--trace');p.add_argument('-o','--output',required=True)
    p = sub.add_parser('adaptive-optimize', help='opt-in bounded candidate racing; never changes serving selection')
    p.add_argument('--spec', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--cache')
    args = parser.parse_args(argv)
    exitcode = 0
    try:
        if args.command == 'audit-tcl':
            from .tcl_audit import audit
            result = audit(sources=args.sources, plans=args.plan, output=args.output, data_root=args.data_root,
                           baseline=args.baseline, workers=args.workers, total_threads=args.total_threads,
                           timeout=args.timeout, target=args.target, slowdown_ratio=args.slowdown_ratio)
            print(json.dumps({k: result[k] for k in ('status','estimated','new_tool_calls','reused_evaluations','npu_calls')}))
            return 0 if result['estimated'] else 2
        if args.command=='adaptive-optimize':
            from .research.adaptive_lab import run
            result=run(read_json(args.spec),args.output,cache=read_json(args.cache) if args.cache else None)
            print(json.dumps({'output':args.output,'statuses':[r['status'] for r in result['results']], 'runtime_promotion':False}));return 0
        if args.output:
            output = Path(args.output).resolve()
            for field in ("program", "profile", "space", "calibration", "measurements", "expected", "actual", "schedule", "mapping", "prediction", "artifact", "observation", "cost", "trace"):
                source = getattr(args, field, None)
                if source:
                    source = Path(source).resolve()
                    if output == source or (output.exists() and source.exists() and output.samefile(source)):
                        raise InputError("output must not overwrite an input or source artifact")
        if args.command=='diagnose':
            from .diagnostics import diagnose
            result=diagnose(read_json(args.observation),cost=read_json(args.cost) if args.cost else None,events=read_json(args.trace).get('traceEvents',[]) if args.trace else None)
            write_json(args.output,result);print(json.dumps({'output':args.output,'next_actions':result['next_actions']}));return 0
        if args.command == 'improve':
            from .research.improvement_model import run
            result = run(args.config, args.model, args.data_root, args.output,
                         rows=args.rows, workers=args.workers, train=args.train_surrogate)
            print(json.dumps(result));return 0
        if args.command == 'improvement-report':
            from .improvement import Workspace
            output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
            work=Workspace(args.data_root)
            try:
                if args.failures:
                    rows=read_json(args.failures)
                    if not isinstance(rows,list) or len(rows)>10000:raise InputError('failures must be a bounded JSON list')
                    for row in rows:
                        if not isinstance(row,dict) or not all(k in row for k in ('stage','message','context','sample_key')):
                            raise InputError('failure requires stage/message/context/sample_key')
                        work.issue(row)
                result=work.report(output)
            finally:work.close()
            print(json.dumps(result));return 0
        if args.command in ('support-plan','register'):
            from .contracts import Registry,resolve_or_request
            registry=Registry(args.registry)
            if args.command=='register':result={'implementation_id':registry.register(read_json(args.bundle))}
            else:result=resolve_or_request(read_json(args.model),registry,args.compiler,lambda node:node['support_request'])
            if args.output:write_json(args.output,result)
            else:print(json.dumps(result))
            return 0 if result.get('status')!='needs_implementation' else 2
        if args.command == 'optimize':
            from .workflow import optimize,deliver
            result=optimize(read_json(args.spec),args.output,dict(max_trials=args.max_trials,wall_s=3600,compile_s=1800,npu_s=600,host_bytes=512*1024**2,llm_calls=0),strategy=args.strategy,profile=read_json(args.profile) if args.profile else None)
            if args.deliver:result['delivery']=deliver(result,args.output)
            print(json.dumps({'trials':len(result['history']),'best_by_group':result['best_by_group'],'delivery':result.get('delivery'),'deployable':result['deployable']}))
            return 0 if result['best_by_group'] else 2
        if args.command in ("validate", "simulate", "tune"):
            program = Program.parse(read_json(args.program))
            profile = Profile.parse(read_json(args.profile))
            if args.command == "validate":
                result = validate(program, profile).to_dict()
                exitcode = 0 if result["structurally_valid"] else 2
            elif args.command == "simulate":
                result = simulate(program, profile, args.strategy, args.native)
                if args.db:
                    from .store import ResultStore
                    with ResultStore(args.db) as store:
                        key = store.key(program.fingerprint, profile.fingerprint, args.strategy, result["backend"])
                        store.put(key, result)
                if args.calibration:
                    from .calibration import predict
                    result["calibration"] = predict(read_json(args.calibration), result)
            else:
                from .search import tune
                result = tune(program, profile, read_json(args.space), max_candidates=args.max_candidates,
                              model=read_json(args.calibration) if args.calibration else None)
                exitcode = 0 if result["best"] else 2
        elif args.command == "fit":
            from .calibration import fit
            result = fit(read_json(args.measurements), allow_synthetic=args.allow_synthetic, coverage=args.coverage)
        elif args.command == "compare":
            from .oracle import compare
            result = compare(read_json(args.expected), read_json(args.actual), atol=args.atol, rtol=args.rtol)
            exitcode = 0 if result["passed"] else 2
        elif args.command == "inspect-schedule":
            from .adapters import inspect_schedule
            result = inspect_schedule(read_json(args.schedule), read_json(args.mapping))
        elif args.command == "capture":
            from .adapters import capture
            result = capture(args.project, args.kernel, args.out_dir, package=args.package,
                             allow_build_scripts=args.allow_build_scripts, timeout=args.timeout)
        elif args.command == "fha-trials":
            from .integrations import chunked_linear_trials
            result = chunked_linear_trials(args.in_features, args.out_features, args.tokens, args.chunks)
        else:
            from .integrations import export_sidecar
            result = export_sidecar(read_json(args.prediction), file_digest(args.artifact))
        if args.output:
            write_json(args.output, result)
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return exitcode
    except (InputError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"FuryNo5: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
