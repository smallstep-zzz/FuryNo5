"""Independent workload evaluation. Validation used for fitting is not final test."""
import itertools
import random
import statistics
from .costmodel import predict
from .io import InputError


def evaluate(records,profile,*,test_groups):
    groups=set(test_groups)
    if groups & set(profile['groups']):raise InputError('final test overlaps any profile fitting/validation workload')
    rows=[r for r in records if r['group'] in groups and r.get('source')=='hardware']
    if not rows:raise InputError('no independent test labels')
    errors=[abs(predict(profile,r['features'])/r['duration_ns']-1) for r in rows]
    concordant=ties=total=0;regrets=[];baselines=[]
    for group in sorted(groups):
        work=[r for r in rows if r['group']==group]
        if not work:continue
        measured_best=min(r['duration_ns'] for r in work)
        selected=min(work,key=lambda r:(predict(profile,r['features']),r['candidate_id']))
        regrets.append(selected['duration_ns']/measured_best-1)
        rng=random.Random(group)
        random_choice=rng.choice(work)
        # All comparisons are counterfactual selection on already observed hardware labels.
        baselines.append({'group':group,'measured_candidates':len(work),
            'current_first':work[0]['duration_ns']/measured_best-1,
            'seeded_random':random_choice['duration_ns']/measured_best-1,
            'legacy_exhaustive':0.,'predicted_top1':regrets[-1]})
        for a,b in itertools.combinations(work,2):
            predicted=predict(profile,a['features'])-predict(profile,b['features']);actual=a['duration_ns']-b['duration_ns'];total+=1
            if predicted==0:ties+=1
            elif predicted*actual>0:concordant+=1
    return {'source':'counterfactual replay of hardware observations','independent_test_groups':len(groups),
        'mape':statistics.mean(errors),'rank_concordance_excluding_ties':None if total==ties else concordant/(total-ties),
        'prediction_ties':ties,'rank_pairs':total,'mean_top1_regret':statistics.mean(regrets),'per_workload':baselines,
        'interval_coverage':None,'interval_note':'no calibrated statistical interval advertised',
        'optimum_scope':'best within measured finite comparison set only','official_schedule_baseline':'unavailable: installed native bridge/toolchain blockers'}
