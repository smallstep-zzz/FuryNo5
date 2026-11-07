"""Opt-in real RNGD smoke. Synthetic safety inputs, never an HF/training success."""
import sys, time, copy, math
from pathlib import Path
from tplmachine.io import write_json, read_json
from tplmachine.research.collection_policy import POLICY
from tplmachine.research.l2_collect import make_query
from tplmachine.research.multi_model_queue import measure_models


def run(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);groups=[]
    previous=Path('/root/.cache/tplmachine-collections/expanded-20261107-v2')
    choices=[]
    for path in previous.glob('dataset/measurements/*/prepared/*/measurement.json'):
        record=read_json(path)
        if record.get('status')!='measured' or record.get('cpu_routes')!=0 or record.get('unknown_graphs')!=0:continue
        meta=read_json(path.parent/'prepare.json');contract=meta['workload']['contract']
        if contract['family']!='softmax' or contract['inputs'][0]['dtype']!='bfloat16':continue
        count=math.prod(contract['inputs'][0]['shape'])
        choices.append((count,meta))
    if not choices:raise RuntimeError('no existing positive softmax control available; do not guess a replacement kernel')
    _,gold=min(choices,key=lambda entry:entry[0])
    for name in ('A','B'):
        repo='scheduler-smoke/'+name
        fixture=copy.deepcopy(gold['workload'])
        fixture.update(model=repo,weights_origin='existing_verified_fixture_reuse',
                       source_fixture_model=gold['workload']['model'],training_eligible=False)
        groups.append({'item':{'repo':repo},'fixtures':[fixture],
                       'destination':root/'dataset/measurements'/name})
    config={'measurement_policy':POLICY,'candidates_per_query':1,'prepared_queue_jobs':40,
            'device_batch_jobs':1,'prepared_queue_bytes':512*1024**2,'window_budget_s':300,
            'candidate_plans':{gold['workload']['query_id']:[gold['plan']]},'deadline_unix':time.time()+300,'device_hard_timeout_s':120,'max_measurements':10}
    results=measure_models(root,groups,config,stop=lambda:False,phase='shared-smoke')
    accepted=[r for good,bad in results.values() for r in good]
    failures=[r for good,bad in results.values() for r in bad]
    checks={g['item']['repo']:len(results[g['item']['repo']][0]) for g in groups}
    passed=all(checks.values()) and all(r.get('source')=='hardware' and r.get('npu_tasks',0)>0
        and r.get('cpu_routes')==0 and r.get('unknown_graphs')==0 for r in accepted)
    report={'passed':bool(passed),'model_measurements':checks,'npu_tasks':sum(r.get('npu_tasks',0) for r in accepted),
            'cpu_routes':sum(r.get('cpu_routes',0) for r in accepted),
            'unknown_graphs':sum(r.get('unknown_graphs',0) for r in accepted),
            'failures':failures,'training_eligible':False,
            'scope':'two test identities reusing a verified positive control through shared compile queue and actual RNGD; not new pretrained acceptance'}
    write_json(root/'smoke_result.json',report)
    print(report,flush=True)
    return 0 if passed else 2


if __name__=='__main__':raise SystemExit(run(sys.argv[1]))
