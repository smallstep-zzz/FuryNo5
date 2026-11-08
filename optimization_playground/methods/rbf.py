"""Nonlinear cost ranking experiment; no GPU framework or training-time SDK calls."""
from dataclasses import asdict
from tplmachine.research.rules import SchedulePlan


_BASELINE=asdict(SchedulePlan())

def fit(rows, *, alpha=1., gamma=.1):
    import numpy as np
    baseline={r['group']:r['target'] for r in rows if r['plan']==_BASELINE}
    x=np.asarray([r['features'] for r in rows],dtype=float)
    mean,scale=x.mean(0),x.std(0);scale[scale<1e-9]=1
    z=(x-mean)/scale
    kernel=np.exp(-gamma*((z[:,None,:]-z[None,:,:])**2).sum(2))
    y=np.log([r['target']/baseline[r['group']] for r in rows])
    weights=np.linalg.solve(kernel+alpha*np.eye(len(rows)),y)
    return {'trained':True,'kind':'rbf_cost_ranker','alpha':alpha,'gamma':gamma,
            'mean':mean.tolist(),'scale':scale.tolist(),'centres':z.tolist(),'weights':weights.tolist()}


def rank(rows, model, budget):
    import numpy as np
    x=np.asarray([r['features'] for r in rows],dtype=float)
    z=(x-np.asarray(model['mean']))/np.asarray(model['scale'])
    kernel=np.exp(-model['gamma']*((z[:,None,:]-np.asarray(model['centres'])[None,:,:])**2).sum(2))
    scores=kernel@np.asarray(model['weights'])
    baseline=next(i for i,r in enumerate(rows) if r['plan']==_BASELINE)
    order=sorted([i for i in range(len(rows)) if i!=baseline],key=lambda i:(float(scores[i]),rows[i]['candidate']))
    return [rows[baseline]['candidate']]+[rows[i]['candidate'] for i in order[:budget-1]]
