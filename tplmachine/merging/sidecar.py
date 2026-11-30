"""Write MODEL.fxbx.merged/ from a maxmerge result so fxbX replays the merged Runnables.

Usage: python -m tplmachine.merging.sidecar MODEL.fxbx OUTDIR [ENTRY]
OUTDIR holds final.json and the compiled NNNNNN_NNNNNN.{bin,json} pieces. The sidecar
records plan step indices, the plan hash and the exact SDK versions that compiled it;
fxbX uses it only when all of them match. The members are SDK-serialized Runnables, not EDFs.
"""
import hashlib
import importlib.metadata as metadata
import json
import shutil
import sys
from pathlib import Path


def main(argv):
    from fxbex.execution_fxb import read_execution_plan
    from fxbex.graph_fxb import _sha
    package, pieces = Path(argv[0]), Path(argv[1])
    entry = argv[2] if len(argv) > 2 else 'forward'
    plan = read_execution_plan(package)
    recipe, tensors = plan['entries'][entry], plan['tensors']
    const = {n for n, s in tensors.items() if s['kind'] in ('parameter', 'buffer')}
    live = []  # plan step index of each step fxbX does not fold
    for position, step in enumerate(recipe['steps']):
        if all(n in const for n in step['inputs']):
            const.update(step['outputs'])
        else:
            live.append(position)
    final = json.loads((pieces / 'final.json').read_text())
    if final['live_steps'] != len(live):
        raise SystemExit('pieces were planned for a different execution plan')
    out = Path(str(package) + '.merged')
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    groups = []
    for start, end in final['groups']:
        name = f'{start:06d}_{end:06d}'
        meta = json.loads((pieces / f'{name}.json').read_text())
        raw = (pieces / f'{name}.bin').read_bytes()
        (out / f'g{name}.bin').write_bytes(raw)
        groups.append({'steps': live[start:end], 'inputs': meta['inputs'], 'outputs': meta['outputs'],
                       'member': f'g{name}.bin', 'sha256': hashlib.sha256(raw).hexdigest()})
    (out / 'manifest.json').write_text(json.dumps({
        'schema': 'fxbx.merged-runnables.v1', 'execution_plan_sha256': _sha(plan),
        'packages': {p: metadata.version(p) for p in ('furiosa-torch', 'furiosa-tcc')},
        'entries': {entry: groups}, 'fallback_live_steps': final['fallback_steps'],
        'note': 'SDK-serialized Runnables (not EDF); valid only with these exact package versions'}))
    print(json.dumps({'sidecar': str(out), 'groups': len(groups), 'live_steps': len(live),
                      'fallback': len(final['fallback_steps'])}))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
