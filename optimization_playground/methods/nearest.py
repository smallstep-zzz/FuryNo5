"""Timing-database transfer: exact contract reuse, otherwise nearby-shape advice."""
from collections import defaultdict
import math
from statistics import fmean
from dataclasses import asdict
from tplmachine.research.rules import SchedulePlan
from tplmachine.io import InputError


_BASELINE=asdict(SchedulePlan())

def fit(rows, *, neighbors=1, **kwargs):
    groups=defaultdict(list)
    for row in rows:groups[row['group']].append(row)
    profiles=[]
    for group, records in sorted(groups.items()):
        baseline=next(r['target'] for r in records if r['plan']==_BASELINE)
        profiles.append({'group':group,'shape':records[0]['features'][:3],
                         'relative':{r['candidate']:math.log(r['target']/baseline) for r in records}})
    return {'trained':True,'kind':'timing_profile_transfer','neighbors':neighbors,'environment':rows[0]['environment'],'profiles':profiles}


def rank(rows, model, budget):
    if any(r['environment']!=model['environment'] for r in rows):raise InputError('timing profile environment mismatch')
    shape=rows[0]['features'][:3]
    profiles=sorted(model['profiles'],key=lambda p:(sum((a-b)**2 for a,b in zip(shape,p['shape'])),p['group']))
    exact=[p for p in profiles if p['group']==rows[0]['group']]
    selected=exact or profiles[:model['neighbors']]
    def score(row):
        values=[p['relative'][row['candidate']] for p in selected if row['candidate'] in p['relative']]
        return fmean(values) if values else float('inf')
    baseline=next(r for r in rows if r['plan']==_BASELINE)
    others=sorted([r for r in rows if r is not baseline],key=lambda r:(score(r),r['candidate']))
    return [baseline['candidate']]+[r['candidate'] for r in others[:budget-1]]
