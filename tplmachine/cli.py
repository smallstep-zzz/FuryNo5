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
    parser = argparse.ArgumentParser(prog="tplmachine", description="Performance hypotheses and explicit optional hardware tuning; not safety certification")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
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
    args = parser.parse_args(argv)
    exitcode = 0
    try:
        if args.output:
            output = Path(args.output).resolve()
            for field in ("program", "profile", "space", "calibration", "measurements", "expected", "actual", "schedule", "mapping", "prediction", "artifact"):
                source = getattr(args, field, None)
                if source:
                    source = Path(source).resolve()
                    if output == source or (output.exists() and source.exists() and output.samefile(source)):
                        raise InputError("output must not overwrite an input or source artifact")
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
        print(f"TPLMachine: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
