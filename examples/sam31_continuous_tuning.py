"""Tune SAM 3.1 after an existing build produces its package and sidecars."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import statistics
import time
from unittest.mock import patch

from tplmachine.continuous_tuning import request_stop, tune
from tplmachine.io import write_json
from tplmachine.kernel_alternatives import alternatives
from tplmachine.kernel_replacement import replace_kernel
from tplmachine.kernel_tuning import load_recipes, screen
from tplmachine.kernel_tuning_data import (
    load_ranker, measurement_scope, pair_trace_digest, record_pair, train_pairs,
)
from tplmachine.profile_hotspots import rank_hotspots
from tplmachine.verified_worker import trace_evidence


def measure(package, assets, reference, trace, plan, recipes):
    import torch
    from fxbx import GraphFXB, SafeTensorWeights
    from furiosa.torch.profiler import Profiler
    from safetensors.torch import load_file

    sample = load_file(str(assets) + '.sample.safetensors')
    inputs = (sample['image'], sample['token_ids'])
    expected = load_file(reference)
    with GraphFXB(package, weights=SafeTensorWeights(str(assets) + '.weights')) as model:
        with patch.dict(os.environ, {'FXBX_TRACE_STEPS': '1'}), Profiler(str(trace)):
            outputs = model.predict(inputs)
        for name, value in zip(('pred_masks', 'pred_boxes_xyxy', 'pred_logits'), outputs, strict=True):
            if not value.isfinite().all():
                raise ValueError(f'Nonfinite output: {name}')
            torch.testing.assert_close(value, expected[name], atol=.02, rtol=.02)
        entry = plan['entries']['forward']
        events = json.loads(trace.read_text())['traceEvents']
        trace_evidence(events, 'forward', entry)
        timings = []
        with patch.dict(os.environ, {'FXBX_TRACE_STEPS': '0'}):
            for _ in range(3):
                started = time.monotonic()
                model.predict(inputs)  # Default CPU outputs wait for device completion.
                timings.append(time.monotonic() - started)
    return statistics.median(timings), rank_hotspots(plan, events, eligible=recipes)


def available_recipes(package, plan, artifact_root):
    sidecar = package.with_name(package.name + '.plan') / 'kernel-recipes.json'
    return {key: recipe for key, recipe in load_recipes(plan, sidecar, artifact_root).items()
            if alternatives(recipe)}


def measure_pair(package, plan, key, recipe, proposal, prefix, artifact_root, training_data):
    trace = prefix.with_suffix('.kernel.trace.json')
    replacement, result = screen(package, plan, key, recipe, proposal,
                                 artifact_root=artifact_root, trace_path=trace)
    pair_trace_digest(trace.read_bytes())
    try:
        result['training_pair'] = record_pair(
            training_data, scope=measurement_scope(plan), recipe=recipe, proposal=proposal,
            baseline_sha256=plan['kernels'][key]['edf_sha256'],
            candidate_sha256=replacement['edf_sha256'], trace_path=trace,
            baseline_samples_s=result['baseline_samples_s'],
            candidate_samples_s=result['candidate_samples_s'])
    except (ValueError, OSError, ImportError, sqlite3.Error) as exc:
        result['training_data_error'] = str(exc)
    write_json(prefix.with_suffix('.kernel.json'), result)
    return replacement, result


def collect_pairs(args, baseline, plan, training_data):
    if not 1 <= args.limit <= 128:
        raise ValueError('collect requires 1–128 comparison attempts')
    events = json.loads(args.trace.read_text())['traceEvents']
    trace_evidence(events, 'forward', plan['entries']['forward'])
    recipes = available_recipes(baseline, plan, args.artifact_root)
    hotspots = rank_hotspots(plan, events, eligible=recipes, limit=args.limit)
    args.directory.mkdir(parents=True, exist_ok=False)
    rows = []
    write_json(args.directory / 'collection.json', rows)
    for hotspot in hotspots:
        key = hotspot['kernel']
        for proposal in alternatives(recipes[key]):
            if len(rows) == args.limit or (args.directory / 'stop').exists():
                return rows
            prefix = args.directory / f'pair-{len(rows) + 1:03d}'
            row = {'kernel': key, 'proposal': proposal}
            try:
                _, result = measure_pair(baseline, plan, key, recipes[key], proposal, prefix,
                                         args.artifact_root, training_data)
                row.update(result)
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'[:1500]
            rows.append(row)
            write_json(args.directory / 'collection.json', rows)
    return rows


def live_process_start(pid):
    try:
        fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(') ', 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] in ('Z', 'X') else fields[19]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    stop = commands.add_parser('stop')
    stop.add_argument('directory', type=Path)
    train = commands.add_parser('train')
    train.add_argument('directory', type=Path, help='Verified kernel training data directory')
    train.add_argument('--baseline', type=Path, required=True)
    train.add_argument('--output', type=Path, required=True)
    collect = commands.add_parser('collect', help='Screen individual kernels for training')
    collect.add_argument('--trace', type=Path, required=True, help='Official trace for the baseline package')
    collect.add_argument('--limit', type=int, default=12, help='Maximum comparison attempts')
    watch = commands.add_parser('watch')
    for command in (watch, collect):
        command.add_argument('directory', type=Path)
        command.add_argument('--baseline', type=Path, required=True)
        command.add_argument('--artifact-root', type=Path, required=True)
        command.add_argument('--training-data', type=Path, help='Directory for verified kernel measurements')
    watch.add_argument('--pid-file', type=Path, help='PID of a build still in progress')
    watch.add_argument('--reference', type=Path, required=True)
    watch.add_argument('--until', type=datetime.fromisoformat)
    watch.add_argument('--ranker', type=Path, help='Optional trained FuryBoost model directory')
    args = parser.parse_args()
    if args.command == 'stop':
        request_stop(args.directory)
        return

    from fxbex.execution_fxb import read_execution_plan

    if args.command == 'train':
        scope = measurement_scope(read_execution_plan(args.baseline))
        print(json.dumps(train_pairs(args.directory, args.output, scope=scope), indent=2))
        return

    os.environ['FURIOSA_REQUIRE_NPU'] = '1'
    baseline = args.baseline.resolve()
    training_data = args.training_data or args.artifact_root / 'kernel-training'
    if args.command == 'collect':
        rows = collect_pairs(args, baseline, read_execution_plan(baseline), training_data)
        print(json.dumps({'attempts': len(rows), 'recorded': sum('training_pair' in row for row in rows)}, indent=2))
        return

    pid = int(args.pid_file.read_text()) if args.pid_file else None
    started = live_process_start(pid) if pid is not None else None

    def ready():
        if started is not None and live_process_start(pid) == started:
            return False
        if (baseline.is_file()
                and Path(str(baseline) + '.sample.safetensors').is_file()
                and (Path(str(baseline) + '.weights') / 'model.safetensors.index.json').is_file()):
            return True
        raise RuntimeError(f'Baseline build exited without complete outputs: {baseline}')

    recipes = None
    ranked = {}
    ranker = None

    def benchmark(package):
        nonlocal recipes, ranker
        plan = read_execution_plan(package)
        if recipes is None:
            recipes = available_recipes(baseline, plan, args.artifact_root)
            if args.ranker:
                try:
                    ranker = load_ranker(args.ranker, scope=measurement_scope(plan))
                except (ValueError, OSError, ImportError) as exc:
                    write_json(args.directory / 'ranker-status.json', {'error': str(exc)})
        eligible = {key: recipe for key, recipe in recipes.items()
                    if plan['kernels'][key]['edf_sha256'] == recipe['edf_sha256']}
        trace = args.directory / f'{package.stem}.trace.json'
        seconds, ranked[package] = measure(package, baseline, args.reference, trace, plan, eligible)
        write_json(args.directory / f'{package.stem}.hotspots.json', ranked[package])
        return seconds

    def propose(best, history):
        incumbent = Path(best['artifact'])
        tried = {(row['config']['incumbent'], row['config']['kernel'], row['config']['proposal']['label'])
                 for row in history}
        choices = []
        for hotspot in ranked[incumbent]:
            key = hotspot['kernel']
            for proposal in alternatives(recipes[key]):
                if (str(incumbent), key, proposal['label']) not in tried:
                    choices.append({'incumbent': str(incumbent), 'kernel': key, 'proposal': proposal,
                                    'task_us': hotspot['task_us']})
        if not choices:
            return None
        if ranker is None or len(history) % 3 == 0:
            return choices[0]
        # Turn predicted log speedup into a bounded fraction of device time saved.
        from math import exp
        scores = []
        for choice in choices:
            gain = ranker(recipes[choice['kernel']], choice['proposal'])
            scores.append(None if gain is None else choice['task_us'] * (1 - exp(-min(8., max(0., gain)))))
        if scores[0] is None:
            return choices[0]
        return max(zip(choices, scores), key=lambda item: 0 if item[1] is None else item[1])[0]

    def build(config, number):
        package = Path(config['incumbent'])
        plan = read_execution_plan(package)
        key = config['kernel']
        prefix = args.directory / f'trial-{number:02d}'
        replacement, result = measure_pair(package, plan, key, recipes[key], config['proposal'],
                                           prefix, args.artifact_root, training_data)
        if not result['improved']:
            raise ValueError('Isolated NPU latency did not improve by more than 2%')
        candidate = prefix.with_suffix('.fxbx').resolve()
        report = replace_kernel(package, candidate, key, replacement)
        write_json(prefix.with_suffix('.link.json'), report)
        return candidate

    result = tune(args.directory, baseline=baseline, ready=ready, propose=propose,
                  build=build, until=args.until, measure=benchmark)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
