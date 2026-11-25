"""Find reusable region signatures in retained, lowered model plans without an NPU.

PYTHONPATH=. python tests/hardware/bench_aten_regions.py \
  --plan 'Laya=/path/to/Laya-Typed-Decisions.fxbx.plan' \
  --plan 'FLUX=/path/to/klein-transformer.fxbx.plan'

The plans contain lowered operations, not raw ATen traces. Counts describe the
exact supplied plans and must not be presented as whole-model speed estimates.
Use make_reproducer() for deterministic inputs at a measured model's geometry;
those inputs are synthetic, not intermediate tensors from the original model.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from math import prod


_KINDS = {'mm', 'bmm', 'linear', 'batch_linear', 'linear_relu', 'batch_linear_relu', 'add', 'relu', 'pointwise'}


def _spec(tensor):
    return {key: tensor[key] for key in ('shape', 'dtype', 'stride')}


def inventory(plan, requests, max_ops=4):
    """Map retained plan steps into the same matcher used by live planning."""
    from tplmachine.aten_region_selection import select_regions
    from tplmachine.execution_plan import _closed_region
    from tplmachine.tcl_region import eligible_group

    counts, candidates = Counter(), defaultdict(lambda: {'count': 0, 'examples': {}})
    tensors = plan['tensors']
    for name, entry in plan['entries'].items():
        if (entry.get('state_updates')
                or any(tensors[key]['kind'] == 'state' for key in entry['inputs'])):
            counts['stateful_entries_skipped'] += 1
            continue
        steps = entry['steps']
        counts['steps'] += len(steps)
        groups = []
        for index, step in enumerate(steps):
            request = requests.get(step['kernel'])
            if request is None:
                counts['missing_requests'] += 1
            outputs = step['outputs']
            if not outputs:
                raise ValueError(f'Invalid step without outputs in {name}: {index}')
            group = {
                'kind': 'ineligible',
                'operands': step['inputs'],
                'output': outputs[0],
                'step_index': index,
            }
            if len(outputs) != 1:
                group['outputs'] = outputs
            elif request is not None and request.get('kind') in _KINDS:
                specs = [_spec(tensors[k]) for k in step['inputs']]
                if (specs == request['specs']
                        and not any(tensors[k]['kind'] == 'state'
                                    for k in step['inputs'] + outputs)):
                    group.update(
                        kind=request['kind'], specs=specs,
                        output_spec=_spec(tensors[outputs[0]]),
                        pointwise=request.get('attrs') or {},
                    )
                    counts['qualified_steps'] += 1
            groups.append(group)

        def record_candidate(candidate, outputs):
            fused = _closed_region(candidate, outputs, extended=True)
            if fused is None:
                return None
            region = fused['region']
            pattern = ' → '.join(node['op'] for node in region['nodes'])
            key = fused['key']
            rec = candidates[pattern]
            rec['count'] += 1
            rec['examples'].setdefault(key, {
                'entry': name, 'steps': [g['step_index'] for g in candidate],
                'signature': key, 'region': region,
            })
            return fused

        selected, report = select_regions(
            groups, entry['outputs'], lambda value: value, record_candidate,
            allowed_kinds=eligible_group, max_ops=max_ops, max_candidates=8192,
            scope_of={step['outputs'][0]: step.get('scope', '') for step in entry['steps']},
        )
        counts['examined'] += report['examined']
        counts['truncated_entries'] += int(report['truncated'])
        counts['selected_occurrences'] += len(selected)
        counts['estimated_launches_removed'] += report['estimated_launches_removed']
    return counts, candidates


def make_reproducer(region):
    """Produce an equivalent ATen region and seeded synthetic CPU inputs."""
    import torch

    class CapturedShapeRegion(torch.nn.Module):
        def forward(self, *inputs):
            values = dict(zip(region['inputs'], inputs, strict=True))
            operations = {
                'linear': torch.nn.functional.linear, 'mm': torch.mm,
                'bmm': torch.bmm, 'add': torch.add, 'relu': torch.relu,
                'mul': torch.mul, 'sub': torch.sub, 'sigmoid': torch.sigmoid,
            }
            for node in region['nodes']:
                values[node['output']] = operations[node['op']](
                    *(values[tensor] for tensor in node['inputs'])
                )
            return tuple(values[tensor] for tensor in region['outputs'])

    generator = torch.Generator().manual_seed(3251)
    inputs = tuple(
        torch.randn(region['tensors'][name]['shape'], dtype=getattr(torch, region['tensors'][name]['dtype']), generator=generator)
        * 0.125 for name in region['inputs']
    )
    return CapturedShapeRegion().eval(), inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='append', required=True, metavar='MODEL=PLAN_DIR')
    parser.add_argument('--max-ops', type=int, choices=range(2, 9), default=4)
    parser.add_argument('--examples', type=int, default=1,
                        help='Maximum distinct concrete signatures per family and model')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.examples < 0:
        parser.error('--examples must be nonnegative')
    records = {}
    frequencies = defaultdict(dict)
    for value in args.plan:
        label, sep, directory = value.partition('=')
        if not sep or not label or not directory or label in records:
            parser.error('Each --plan needs a unique MODEL=PLAN_DIR')
        directory = Path(directory)
        plan = json.loads((directory / 'execution-plan.json').read_text())
        requests = json.loads((directory / 'compile-requests.json').read_text())
        counts, candidates = inventory(plan, requests, args.max_ops)
        records[label] = {'directory': str(directory), 'counts': counts, 'families': {}}
        for pattern, rec in sorted(candidates.items()):
            records[label]['families'][pattern] = {
                'occurrences': rec['count'], 'distinct_contracts': len(rec['examples']),
                'examples': sorted(rec['examples'].values(), key=lambda case: sum(
                    prod(spec['shape']) for spec in case['region']['tensors'].values()
                ))[:args.examples],
            }
            frequencies[pattern][label] = rec['count']
    ranked = sorted(frequencies.items(), key=lambda x: (-len(x[1]), -sum(x[1].values()), x[0]))
    result = {
        'scope': 'Retained lowered model plans; overlapping occurrences, not applied or benchmarked fusions',
        'models': records,
        'families': [{'pattern': pattern, 'models': len(models), 'occurrences': sum(models.values()),
                      'by_model': models} for pattern, models in ranked],
    }
    output = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
