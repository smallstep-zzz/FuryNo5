"""Bounded mechanical triage: group repeated failures, retain only small examples."""
from collections import Counter
from pathlib import Path
from tplmachine.io import read_json, write_json


def signature(text):
    if 'deserialize cached output' in text: return 'compiler_cache_serialization'
    if 'no populated tactics' in text: return 'compiler_no_tactic'
    if 'numerical' in text.lower() or 'oracle' in text.lower(): return 'numerical_or_oracle'
    if 'timeout' in text.lower(): return 'phase_timeout'
    return 'unclassified_compile_or_runtime'


def report(root, output, comparison=None):
    root=Path(root);groups={};seen=set()
    paths=list(root.glob('query-*/prepared/*/failure.json'))+list(root.glob('query-*/rejected_attempts/*/failure.json'))
    for path in sorted(paths):
        failure=read_json(path);log=path.parent/'compile.log'
        text=failure.get('error','')
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0,log.stat().st_size-8192));text=stream.read().decode(errors='replace')
        key=signature(text)
        identity=(failure.get('candidate_id'),key,path.parent.parent.parent.name)
        if identity in seen:continue
        seen.add(identity)
        item=groups.setdefault(key,{'occurrences':0,'queries':set(),'examples':[]})
        item['occurrences']+=1;item['queries'].add(path.parent.parent.parent.name)
        if len(item['examples'])<2:item['examples'].append({'failure':str(path),'log':str(log),'last_error':text[-500:]})
    for path in sorted(list(root.glob('query-*/prepared/*/measurement.json'))+list(root.glob('query-*/rejected_attempts/*/measurement.json'))):
        row=read_json(path)
        if row.get('status')=='unstable':
            item=groups.setdefault('measurement_unstable',{'occurrences':0,'queries':set(),'examples':[]})
            item['occurrences']+=1;item['queries'].add(path.parents[2].name)
            if len(item['examples'])<2:item['examples'].append({'measurement':str(path),'action':'retain compiled artifact; retry measurement once, never loosen admission'})
    queries=[]
    for path in sorted(root.glob('query-*/result.json')):
        row=read_json(path);queries.append({'query':path.parent.name,'accepted':row['accepted'],'failed':len(row['failures'])})
    for item in groups.values():item['queries']=sorted(item['queries'])
    result={'status':'report_ready','queries':queries,'failure_groups':groups,
            'failure_group_count':len(groups),'unique_failure_occurrences':sum(v['occurrences'] for v in groups.values()),
            'facts_vs_hypotheses':'signatures classify reported errors, not proven root causes',
            'next_actions':{'compiler_cache_serialization':'one retry with isolated SDK-scoped cache; never delete unrelated cache',
              'compiler_no_tactic':'record shape/plan as unavailable; preserve minimal repro; do not train on failed or fabricated labels',
              'measurement_unstable':'re-measure once with existing verified artifact; exclude if stability gate still fails',
              'ranking_miss':'inspect worst graph groups only; choose improvements on validation, not on held-out test'}}
    if comparison:
        result['ranking_issues']=read_json(comparison).get('hard_cases',[])
    write_json(output,result)
    return result
