"""Extract from the already converted candidate pool; avoid re-saturating it."""
from dataclasses import asdict
from tplmachine.research.rules import SchedulePlan
from tplmachine.research.features import extract
from tplmachine.io import digest

_BASELINE=digest(asdict(SchedulePlan()))
_PACKED=digest(asdict(SchedulePlan(pack_gate=True)))
_KNOWN=frozenset(digest(asdict(SchedulePlan(pack_gate=p,split=s,partitioned=t)))
    for p in (False,True) for s in (1,2,4) for t in ((False,True) if s==1 else (False,)))


def fit(rows, **kwargs):return {'trained':False}


def rank(rows, model, budget):
    baseline=next(r for r in rows if r['candidate']==_BASELINE)
    if budget==1:return [baseline['candidate']]
    ids={r['candidate'] for r in rows}
    # In this proven finite space only baseline and packed are single-program
    # choices. Preserve exactly the generic structural extractor's top2 order.
    if budget==2 and _PACKED in ids and ids<=_KNOWN:return [_BASELINE,_PACKED]
    def score(row):
        f=extract(row['contract'],SchedulePlan(**row['plan']))
        return f['graph_submission_count'],f['source_op_count'],f['concat_bytes'],row['candidate']
    others=sorted([r for r in rows if r is not baseline],key=score)
    return [baseline['candidate']]+[r['candidate'] for r in others[:budget-1]]
