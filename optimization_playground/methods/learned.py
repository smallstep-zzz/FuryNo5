"""Small ridge ranker trained on hardware observations; NumPy only, offline only."""
import math
from tplmachine.io import InputError
from tplmachine.research.rules import SchedulePlan
from dataclasses import asdict


_BASELINE=asdict(SchedulePlan())

def fit(rows, *, alpha=1.0):
    import numpy as np
    baseline = {r['group']:r['target'] for r in rows if r['plan']==_BASELINE}
    if len(baseline)<2 or any(r['group'] not in baseline for r in rows):
        raise InputError('training needs complete baselines for at least2 distinct graphs')
    x = np.asarray([r['features'] for r in rows], dtype=float)
    mean, scale = x.mean(axis=0), x.std(axis=0); scale[scale<1e-9] = 1
    z = np.column_stack([np.ones(len(rows)), (x-mean)/scale])
    y = np.asarray([math.log(r['target']/baseline[r['group']]) for r in rows])
    penalty = np.eye(z.shape[1])*alpha; penalty[0,0] = 0
    weights = np.linalg.solve(z.T@z+penalty, z.T@y)
    return {'trained':True,'kind':'ridge_log_relative_latency','alpha':alpha,
            'mean':mean.tolist(),'scale':scale.tolist(),'weights':weights.tolist(),
            'train_groups':sorted(baseline),'train_rows':len(rows)}


def rank(rows, model, budget):
    def score(row):
        return model['weights'][0]+sum(w*(v-m)/s for w,v,m,s in
            zip(model['weights'][1:],row['features'],model['mean'],model['scale']))
    baseline = next(r for r in rows if r['plan']==_BASELINE)
    others = sorted([r for r in rows if r is not baseline], key=lambda r:(score(r),r['candidate']))
    return [baseline['candidate']]+[r['candidate'] for r in others[:budget-1]]
