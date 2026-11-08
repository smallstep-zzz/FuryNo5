"""Compare the supported MLP slice of Opening League on frozen held-out data."""
import argparse
from pathlib import Path
from tplmachine.io import read_json,write_json,digest,InputError
from .data import load
from .experiment import evaluate
from .methods import legacy,extraction,opening_league


def run(data,models,output):
    rows=load(data);root=Path(models);fit=read_json(root/'training.json')
    if digest(rows)!=fit['dataset_sha256']:raise InputError('frozen dataset mismatch')
    heldout=[r for r in rows if r['group'] in fit['partitions']['test']]
    model={'learned':read_json(root/'learned.json'),'nearest':read_json(root/'nearest.json')}
    results={}
    for budget in (2,3):
        results[str(budget)]={name:evaluate(heldout,method,state,budget) for name,method,state in (
            ('legacy',legacy,{}),('extraction',extraction,{}),('opening_league',opening_league,model))}
    report={'status':'passed','scope':'MLP opening portfolio offline replay only',
        'full_proposal_validated':False,'fresh_npu_run':False,'runtime_promotion':False,
        'test_groups':len(fit['partitions']['test']),'results':results}
    path=Path(output)
    if path.exists():raise InputError('preserve previous results')
    write_json(path,report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--models',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();r=run(a.data,a.models,a.output)
    print({b:{k:{f:v[f] for f in ('mean_regret','oracle_hit_rate','mean_search_median_ns')} for k,v in methods.items()} for b,methods in r['results'].items()})
