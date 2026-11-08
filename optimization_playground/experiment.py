"""Frozen graph-group splits, validation-only tuning and held-out offline replay."""
from collections import defaultdict
import math
from pathlib import Path
import statistics
import time

from tplmachine.io import digest, read_json, write_json, InputError
from .data import load
from .methods import legacy, egraph, learned, nearest, rbf, hybrid, extraction

METHODS = {'legacy':legacy, 'egraph':egraph, 'learned':learned, 'nearest':nearest, 'rbf':rbf, 'hybrid':hybrid,'extraction':extraction}


def split(rows, seed=1937):
    groups = sorted({r['group'] for r in rows}, key=lambda g:digest([seed,g]))
    if len(groups)<6: raise InputError('need at least6 distinct graph groups for train/validation/test')
    size = max(1,len(groups)//4)
    return {'train':groups[:-2*size], 'validation':groups[-2*size:-size], 'test':groups[-size:]}


def evaluate(rows, method, model, budget=3):
    groups = defaultdict(list)
    for row in rows: groups[row['group']].append(row)
    results = []
    for group, records in sorted(groups.items()):
        visible = [{k:r[k] for k in ('candidate','contract','plan','features','group','environment')} for r in records]
        chosen = method.rank(visible, model, budget)
        lookup = {r['candidate']:r for r in records}
        if len(chosen)!=min(budget,len(records)) or len(set(chosen))!=len(chosen) or any(c not in lookup for c in chosen):
            raise InputError('method returned incomplete/duplicate/unavailable candidate IDs')
        oracle = min(r['target'] for r in records)
        best = min(lookup[c]['target'] for c in chosen)
        for _ in range(5): method.rank(visible, model, budget)
        timings = []
        for _ in range(30):
            start = time.perf_counter_ns(); method.rank(visible, model, budget)
            timings.append(time.perf_counter_ns()-start)
        results.append({'group':group,'selected_candidates':chosen,'best_observed_ns':best,
                        'oracle_ns':oracle,'regret':best/oracle-1,
                        'search_median_ns':statistics.median(timings)})
    return {'groups':len(results),'mean_regret':statistics.fmean(r['regret'] for r in results),
            'oracle_hit_rate':statistics.fmean(r['regret']<1e-12 for r in results),
            'mean_search_median_ns':statistics.fmean(r['search_median_ns'] for r in results),
            'results':results,'scope':'offline replay of admitted labels, not fresh inference latency'}


def train(dataset, output, budget=3):
    started=time.perf_counter()
    rows = load(dataset); partitions = split(rows)
    if not 1<=budget<=8: raise InputError('candidate budget must be1..8')
    output = Path(output)
    if output.exists(): raise InputError('preserve trained models; choose new output')
    output.mkdir(parents=True)
    training = [r for r in rows if r['group'] in partitions['train']]
    validation = [r for r in rows if r['group'] in partitions['validation']]
    trials, models, validation_scores, method_budgets = {}, {}, {}, {}
    configurations = {
        'learned':[{'alpha':a} for a in (.01,1.,100.)],
        'nearest':[{'neighbors':n} for n in (1,3)],
        'rbf':[{'alpha':a,'gamma':g} for a in (.01,1.,100.) for g in (.1,1.)],
    }
    for name, configs in configurations.items():
        attempts=[]
        for config in configs:
            start=time.perf_counter();model=METHODS[name].fit(training,**config)
            for count in range(1,budget+1):
                score=evaluate(validation,METHODS[name],model,count)
                attempts.append({'parameters':config,'candidate_budget':count,'model':model,
                    'validation_mean_regret':score['mean_regret'],'variant_elapsed_s':time.perf_counter()-start})
        winner=min(attempts,key=lambda r:(r['validation_mean_regret'],r['candidate_budget'],str(r['parameters'])))
        models[name]=winner['model'];method_budgets[name]=winner['candidate_budget'];trials[name]=[{k:v for k,v in t.items() if k!='model'} for t in attempts]
    attempts=[]
    for mode in ('egraph','nearest','extraction'):
        model=hybrid.fit(training,learned_model=models['learned'],nearest_model=models['nearest'],mode=mode)
        for count in range(1,budget+1):
            score=evaluate(validation,hybrid,model,count)
            attempts.append({'mode':mode,'candidate_budget':count,'model':model,'validation_mean_regret':score['mean_regret'],
                             'validation_search_ns':score['mean_search_median_ns']})
    winner=min(attempts,key=lambda t:(t['validation_mean_regret'],t['candidate_budget'],t['validation_search_ns'],t['mode']))
    models['hybrid']=winner['model'];method_budgets['hybrid']=winner['candidate_budget'];trials['hybrid']=[{k:v for k,v in t.items() if k!='model'} for t in attempts]
    policy_scores={}
    for name,method in METHODS.items():
        if name not in models:models[name]=method.fit([])
        if name not in method_budgets:
            choices=[(count,evaluate(validation,method,models[name],count)) for count in range(1,budget+1)]
            method_budgets[name]=min(choices,key=lambda c:(c[1]['mean_regret'],c[0]))[0]
        policy_scores[name]=evaluate(validation,method,models[name],method_budgets[name])
        validation_scores[name]=evaluate(validation,method,models[name],budget)
        write_json(output/(name+'.json'),models[name])
    selected=min(policy_scores,key=lambda name:(policy_scores[name]['mean_regret'],method_budgets[name],
                 policy_scores[name]['mean_search_median_ns']))
    info = {'schema':'optimization-playground.fit.v1','dataset_sha256':digest(rows),'partitions':partitions,
            'budget':budget,'wall_s':time.perf_counter()-started,'model_fit_count':11,
            'strategy_configurations':14,'config_budget_pairs':sum(len(v) for v in trials.values()),'trials':trials,'validation_scores':validation_scores,
            'validation_selected_method':selected,'method_budgets':method_budgets,
            'validation_policy_scores':policy_scores,'features_scaling':'training groups only',
            'test_used_for_training':False,'runtime_promotion':False}
    write_json(output/'training.json',info)
    return info


def compare(dataset, models, output):
    started=time.perf_counter()
    rows = load(dataset); models = Path(models); fit = read_json(models/'training.json')
    if not {'method_budgets','validation_policy_scores'} <= set(fit):
        raise InputError('incompatible Playground model metadata; retrain using the existing dataset, without NPU recollection')
    if fit['dataset_sha256'] != digest(rows): raise InputError('dataset changed since training')
    partitions = fit['partitions']
    if set(partitions['train']) & (set(partitions['validation'])|set(partitions['test'])) or set(partitions['validation']) & set(partitions['test']):
        raise InputError('split leakage')
    heldout = [r for r in rows if r['group'] in partitions['test']]
    scores = {}
    for name, method in METHODS.items():
        try:
            model = read_json(models/(name+'.json'))
            scores[name] = dict(status='passed', **evaluate(heldout, method, model, fit['budget']))
        except Exception as exc: scores[name] = {'status':'failed','error':str(exc)[:1000]}
    valid = {k:v for k,v in scores.items() if v['status']=='passed'}
    if not valid: raise InputError('all methods failed')
    winner = min(valid, key=lambda k:(valid[k]['mean_regret'],valid[k]['mean_search_median_ns']))
    selected=fit['validation_selected_method'];adaptive_budget=fit['method_budgets'][selected]
    adaptive_score=evaluate(heldout,METHODS[selected],read_json(models/(selected+'.json')),adaptive_budget)
    result = {'schema':'optimization-playground.comparison.v1','status':'passed' if len(valid)==len(scores) else 'completed_with_issues',
        'dataset_rows':len(rows),'graph_groups':len({r['group'] for r in rows}),
        'split_counts':{k:len(v) for k,v in partitions.items()},'candidate_budget':fit['budget'],'scores':scores,
        'best_replay_method':winner,'validation_selected_method':selected,
        'adaptive_candidate_budget':adaptive_budget,'adaptive_policy_score':adaptive_score,
        'candidate_trial_reduction_vs_fixed':1-adaptive_budget/fit['budget'],'runtime_promotion':False,'tclmachine_modified':False,
        'recommendation':'retain current implementation; a proposed replacement needs fresh paired NPU/model validation',
        'generalization_limit':'small pilot graph cohort; no universal optimizer claim'}
    path = Path(output)
    if path.exists(): raise InputError('preserve existing comparison')
    misses=defaultdict(list)
    for name,score in fit['validation_policy_scores'].items():
        for case in score['results']:
            if case['regret']>.01:misses[case['group']].append({'method':name,'regret':case['regret']})
    result['hard_cases']=[{'group':g,'misses':v} for g,v in sorted(misses.items(),key=lambda item:-max(x['regret'] for x in item[1]))[:5]]
    result['suggested_next_step']='hard_cases are validation misses only; keep held-out test frozen'
    result['hard_case_source']='validation_only'
    result['wall_s']=time.perf_counter()-started
    write_json(path,result)
    return result
