"""Metadata-only export of admitted observations; no weights or raw trace copies."""
from collections import Counter
import math
from pathlib import Path

from tplmachine.io import digest, read_json, write_json, canonical, InputError
from tplmachine.evidence import admit

FEATURES = ['log_rows','log_hidden','log_intermediate','packed','log_output_parts','partitioned',
            'packed_rows','packed_hidden','packed_intermediate','parts_rows','partition_rows']


def features(contract, plan):
    a = contract['attributes']
    if (contract.get('family')!='gated_mlp' or contract.get('state')!='stateless'
            or len(contract['inputs'])!=4 or any(s['dtype']!='bfloat16' for s in contract['inputs'])
            or any(a.get(k) for k in ('bias','gate_bias','up_bias','down_bias'))):
        raise InputError('this data adapter supports stateless bias-free BF16 gated MLP only')
    m,k,n = [math.log2(a[x]) for x in ('rows','hidden','intermediate')]
    packed, parts, partition = int(plan['pack_gate']), math.log2(plan['split']), int(plan['partitioned'])
    return [m,k,n,packed,parts,partition,packed*m,packed*k,packed*n,parts*m,partition*m]


def complete_groups(records):
    from collections import defaultdict
    from dataclasses import asdict
    from tplmachine.research.rules import SchedulePlan
    grouped=defaultdict(list)
    for row in records:grouped[row['group']].append(row)
    good={g for g,rows in grouped.items() if len(rows)==8 and any(r['plan']==asdict(SchedulePlan()) for r in rows)}
    return [r for r in records if r['group'] in good], len(grouped)-len(good)


def prepare(roots, output, environment=None):
    selected, rejects, envs, duplicate = {}, Counter(), Counter(), 0
    for root in map(Path, roots):
        paths = list(root.glob('prepared/*/measurement.json')) + list(root.glob('query-*/prepared/*/measurement.json'))
        for path in sorted(paths):
            try:
                row = read_json(path); expected = read_json(path.parents[2]/'expected_environment.json')
                check = admit(row, expected)
                if not check['accepted']:
                    rejects.update(check['reasons']); continue
                env = digest(expected); envs[env] += 1
                if environment and env != environment: continue
                meta = read_json(path.parent/'prepare.json'); contract = meta['workload']['contract']
                if contract['family'] != 'gated_mlp': rejects['unsupported_family'] += 1; continue
                if row['artifact_sha256'] != meta['artifact_sha256']: raise InputError('artifact binding mismatch')
                group, plan = digest(contract), meta['plan']
                target = row['duration_ns']
                if type(target) not in (float,int) or not math.isfinite(target) or target <= 0: raise InputError('invalid target')
                key = (env, group, digest(plan))
                record = {'schema':'optimization-playground.observation.v1','group':group,'environment':env,
                    'candidate':digest(plan),'contract':contract,'plan':plan,'features':features(contract,plan),
                    'target':float(target),'target_unit':'ns','target_kind':'hardware_completed_resident_mean',
                    'source':str(path.resolve()),'source_sha256':digest(row),'artifact_sha256':meta['artifact_sha256'],
                    'numeric_passed':True,'npu_trace_passed':True}
                if key in selected:
                    duplicate += 1
                    if path.stat().st_mtime <= selected[key][0]: continue
                selected[key] = (path.stat().st_mtime, record)
            except (OSError, KeyError, ValueError) as exc:
                rejects[type(exc).__name__] += 1
    records = [v[1] for _,v in sorted(selected.items())]
    if len({r['environment'] for r in records})>1: raise InputError('choose one environment explicitly; do not mix SDK/measurement scopes')
    raw_rows=len(records);records,excluded=complete_groups(records)
    rejects['incomplete_graph_groups']=excluded
    rejects['excluded_rows']=raw_rows-len(records)
    if not records: raise InputError('no admitted hardware data; compiler estimates/predictions are not labels')
    if len({r['environment'] for r in records}) != 1: raise InputError('choose one environment explicitly; do not mix SDK/measurement scopes')
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists(): raise InputError('preserve dataset; use a new output')
    output.write_text(''.join(canonical(r)+'\n' for r in records))
    info = {'schema':'optimization-playground.dataset.v1','rows':len(records),
            'groups':len({r['group'] for r in records}),'raw_admitted_rows':raw_rows,'environment':records[0]['environment'],
            'features':FEATURES,'duplicates_removed':duplicate,'rejections':dict(rejects),
            'dataset_sha256':digest(records),'target_kind':records[0]['target_kind']}
    write_json(output.with_suffix('.metadata.json'),info)
    return info


def load(path):
    rows = [__import__('json').loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or any(r.get('schema')!='optimization-playground.observation.v1' or
        r.get('target_kind')!='hardware_completed_resident_mean' or r.get('target_unit')!='ns' or
        r.get('numeric_passed') is not True or r.get('npu_trace_passed') is not True or
        type(r.get('target')) not in (float,int) or not math.isfinite(r['target']) or r['target']<=0
        for r in rows): raise InputError('invalid or non-hardware dataset')
    if len({r['environment'] for r in rows}) != 1: raise InputError('mixed environments')
    if len({(r['group'],r['candidate']) for r in rows}) != len(rows): raise InputError('duplicate candidates')
    for r in rows:
        if r['group']!=digest(r['contract']) or r['candidate']!=digest(r['plan']) or r['features']!=features(r['contract'],r['plan']):
            raise InputError('dataset feature/contract binding changed')
    meta = read_json(Path(path).with_suffix('.metadata.json'))
    if meta['dataset_sha256'] != digest(rows): raise InputError('dataset hash changed')
    return rows
