"""Reuse identical layout EDF results in a stateless execution plan."""
import argparse
import json
from pathlib import Path


def deduplicate_layout(plan, recipes):
    """Replace only exact layout calls, preserving public tensor identities."""
    if set(plan['entries']) != {'forward'} or any(
        spec['kind'] == 'state' for spec in plan['tensors'].values()
    ):
        raise ValueError('Layout deduplication requires a single stateless forward entry')
    entry = plan['entries']['forward']
    if entry['state_updates']:
        raise ValueError('Layout deduplication does not permit state updates')
    tensors = plan['tensors']
    public = set(entry['outputs'])
    eligible = {
        name for name, kernel in plan['kernels'].items()
        if (recipe := recipes.get(name, {})).get('kind') == 'layout'
        and recipe.get('edf_sha256') == kernel['edf_sha256']
    }

    aliases = {}
    seen = {}
    steps = []
    for step in entry['steps']:
        inputs = [aliases.get(name, name) for name in step['inputs']]
        outputs = step['outputs']
        key = (step['kernel'], tuple(inputs))
        if step['kernel'] in eligible and inputs and public.isdisjoint(outputs):
            previous = seen.get(key)
            if previous is None:
                seen[key] = outputs
            elif [tensors[name] for name in previous] == [tensors[name] for name in outputs]:
                aliases.update(zip(outputs, previous, strict=True))
                continue
        steps.append({**step, 'inputs': inputs})

    result = {
        **plan,
        'entries': {'forward': {**entry, 'steps': steps}},
        'tensors': {name: spec for name, spec in tensors.items() if name not in aliases},
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan_dir', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    from .fxb_export.execution_fxb import export_execution_plan
    from fxbex.execution_fxb import validate_execution_plan

    plan = validate_execution_plan(json.loads((args.plan_dir / 'execution-plan.json').read_text()))
    recipes = json.loads((args.plan_dir / 'kernel-recipes.json').read_text())
    candidate = deduplicate_layout(plan, recipes)
    export_execution_plan(candidate, args.output)
    print(json.dumps({
        'output': str(args.output),
        'original_steps': len(plan['entries']['forward']['steps']),
        'candidate_steps': len(candidate['entries']['forward']['steps']),
    }))


if __name__ == '__main__':
    main()
