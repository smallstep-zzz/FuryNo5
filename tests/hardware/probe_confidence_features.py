"""Validate an exported normalized-entropy and top-two feature tail on RNGD."""
import argparse
import json
import os
from pathlib import Path

import torch


class ScoreFeatures(torch.nn.Module):
    def forward(self, logits, keep):
        p = logits.detach().softmax(-1)
        count = keep.bool().sum(-1).clamp(min=2).float()
        entropy = -(p * p.clamp_min(1e-9).log()).sum(-1) / count.log()
        if p.shape[-1] == 1:
            top1 = p.topk(1, -1).values
            top = torch.cat((top1, torch.zeros_like(top1)), -1)
        else:
            top = p.topk(2, -1).values
        return torch.stack((top[:, 0], top[:, 0] - top[:, 1], entropy, count / 255.), -1)


class ActionFeatures(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        hidden, inputs = state['0.weight'].shape
        outputs, projection = state['2.weight'].shape
        if inputs <= 4 or projection != hidden:
            raise ValueError('Expected a two-layer GELU head with four confidence features')
        self.features = ScoreFeatures()
        self.head = torch.nn.Sequential(torch.nn.Linear(inputs, hidden), torch.nn.GELU(),
                                        torch.nn.Linear(hidden, outputs))
        self.head.load_state_dict(state)
        self.requires_grad_(False)

    def forward(self, logits, keep, pooled):
        features = self.features(logits, keep)
        return features, self.head(torch.cat((pooled, features), -1))


def run(output, choices, fixture=None, *, prepare_only=False, reuse=False, action_head=False):
    from fxbx import ExecutionFXB
    from furiosa.torch.config import get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.evidence import execution_plan_coverage
    from tplmachine.execution_plan import export_model

    if action_head and fixture is None:
        raise ValueError('An action-head fixture is required')
    model = ScoreFeatures().eval()
    positions = torch.arange(choices, dtype=torch.float32).view(1, choices)
    all_keep = torch.ones_like(positions, dtype=torch.int32)
    varied_keep = (positions.int() % 2) * -3
    cases = ((positions, all_keep), (positions * 0, varied_keep),
             (-100 * positions, all_keep), (positions.sin(), torch.zeros_like(all_keep)),
             (positions * 1e-6, all_keep))
    if fixture is not None:
        data = torch.load(fixture, map_location='cpu', weights_only=True)
        inputs = data['logits'].contiguous(), data['keep'].contiguous()
        if any(x.shape != positions.shape for x in inputs):
            raise ValueError('checkpoint fixture differs from the static test shape')
        cases = (inputs, *cases)
    weights = None
    if action_head:
        model = ActionFeatures(data['head']).eval()
        cases = tuple((*args, data['pooled']) for args in cases)
        with torch.no_grad():
            torch.testing.assert_close(model(*cases[0])[1], data['action'], atol=0, rtol=0)
        weights = dict(model.named_parameters())
    receipt = output/'build.json'
    if reuse:
        build = json.loads(receipt.read_text())
    else:
        output.mkdir(parents=True, exist_ok=False)
        build = export_model(model, cases[0], output/'features.fxb', compile_workers=2,
                             artifact_root=output.parent/'artifacts', confidence_features=True)
        receipt.write_text(json.dumps(build)+'\n')
    if prepare_only:
        print(json.dumps({'regions': build['regions'], 'build_s': build['timings_s']}), flush=True)
        return 0
    plan = json.loads(Path(build['plan']).read_text())
    report = {'choices': choices, 'build_s': build['timings_s'], 'cases': []}
    with ExecutionFXB(output/'features.fxb', weights=weights) as runner:
        assert not get_cpu_fallback()
        for i, args in enumerate(cases):
            with torch.no_grad():
                reference = model(*args)
            runner.predict(args)
            for attempt in range(5):
                path = output/f'{i}-{attempt}.trace.json'
                with Profiler(str(path)):
                    actual = runner.predict(args)
                events = json.loads(path.read_text())['traceEvents']
                coverage = execution_plan_coverage(plan, events)
                cpu = sum(e.get('name') in ('run_by_cpu','run_on_cpu','cpu_fallback') for e in events)
                if cpu or not coverage['unknown_graphs']:
                    break
            if not action_head:
                reference = (reference,)
            if len(actual) != len(reference):
                raise ValueError('Unexpected confidence output arity')
            errors = []
            for j, (got, expected) in enumerate(zip(actual, reference)):
                atol, rtol = (2e-6, 3e-5) if j == 0 else (2e-2, 2e-5)
                errors.append({'max_abs': (got-expected).abs().max().item(),
                               'outside': int((~torch.isclose(got, expected, atol=atol, rtol=rtol)).sum())})
            row = {'case': i, 'npu_steps': coverage['npu_confirmed_graphs'],
                   'unknown': coverage['unknown_graphs'], 'cpu_routes': cpu,
                   **errors[0]}
            if action_head:
                row['action'] = errors[1]
                row['action']['choice_unchanged'] = torch.equal(actual[1].argmax(-1), reference[1].argmax(-1))
            report['cases'].append(row)
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    return int(any(row['outside'] or row['unknown'] or row['cpu_routes']
                   or row.get('action', {}).get('outside')
                   or not row.get('action', {}).get('choice_unchanged', True) for row in report['cases']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--choices', type=int, default=3)
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--action-head', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--reuse', action='store_true')
    args = parser.parse_args()
    os.environ['FXBX_TRACE_STEPS'] = '1'
    os.environ['FURIOSA_TORCH_PROFILE'] = 'trace'
    torch.set_num_threads(2)
    raise SystemExit(run(args.output, args.choices, args.fixture,
                         prepare_only=args.prepare_only, reuse=args.reuse, action_head=args.action_head))
