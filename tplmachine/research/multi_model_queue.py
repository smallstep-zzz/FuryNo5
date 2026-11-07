"""Bounded model producers and one fair compiler/NPU queue shared across models."""
import concurrent.futures as cf
import os, sys, time
from collections import deque
from pathlib import Path
from ..io import read_json, write_json, file_digest, InputError
from .collection_cache import append,cleanup_finished_caches
from .watchdog import memory_budget, observe


def measure_models(root, groups, config, *, stop, phase):
    """Only metadata crosses the shared queue; heavyweight tensors stay on disk."""
    from .pipeline import run_queries
    root=Path(root);workloads=[];destinations={}
    for group in groups:
        repo=group['item']['repo']
        destinations[repo]=str(group['destination'])
        for row in group['fixtures']:
            if row.get('model')!=repo:raise InputError('model/source queue attribution mismatch')
            workloads.append(row)
    combined=dict(config,model_roots=destinations,device_batch_jobs=1)
    accepted,failed=run_queries(workloads,root/'dataset/shared_queue'/phase,combined,stop=stop,phase=phase)
    return {repo:([r for r in accepted if r.get('model')==repo],
                  [r for r in failed if r.get('model')==repo]) for repo in destinations}


def preparation_wave(todo, root, *, max_models=2):
    memory=memory_budget()
    available=(memory['available_bytes'] or 0)-memory['reserve_bytes']
    selected=[];deferred=[];reservations=[]
    for _ in range(len(todo)):
        item=todo.popleft();out=Path(root)/'dataset/models'/item['repo'].replace('/','--')
        retained=(out/'extraction.json').exists() and (out/'fixtures.json').exists()
        needed=128*1024**2 if retained else 6*item['expected_download_bytes']+512*1024**2
        if len(selected)<max_models and needed<=available:
            selected.append(item);reservations.append({'model':item['repo'],'bytes':needed,'retained_extraction':retained});available-=needed
        else:deferred.append(item)
    todo.extend(deferred)
    if not selected:raise InputError('no model fits the current preparation memory budget; preserve pending queue')
    write_json(Path(root)/'reports/model_preparation_budget.json',{'memory':memory,'models':reservations,'max_models':max_models,'remaining_after_reserve_bytes':available})
    return selected


def legacy_prepare(root,item,downloads,deadline):
    root=Path(root);out=root/'dataset/models'/item['repo'].replace('/','--')
    if (out/'extraction.json').exists() and (out/'fixtures.json').exists():
        for row in read_json(out/'fixtures.json'):
            if file_digest(row['fixture'])!=row['fixture_sha256']:raise InputError('retained fixture modified; preserve failed evidence')
        return {'returncode':0,'status':'reused_immutable_extraction','readers_exited':True}
    downloaded=downloads.activate(item)
    if downloaded is not None and downloaded['returncode']:return downloaded
    cache=downloads.cache_for(item)
    attempt=root/'reports/prepare_attempts'/item['repo'].replace('/','--')/str(time.time_ns())
    # Limit reference/extraction CPU threads; separate compiler pool has its own budget.
    request=dict(item,cpu_threads=4)
    write_json(attempt.with_suffix('.request.json'),request)
    with cache.lock() as fd:
        env=dict(os.environ,**cache.environment(),TPL_CACHE_LOCK_FD=str(fd),TPL_MODEL_CACHE_OWNER=str(cache.root),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
        timeout=900 if deadline is None else max(1,min(900,deadline-time.time()-90))
        return observe([sys.executable,'-m','tplmachine.research.diverse_collection','extract',str(root),'--item',str(attempt.with_suffix('.request.json'))],attempt.with_suffix('.log'),timeout=timeout,env=env,pass_fds=(fd,))


def register_fixtures(root,item,canonical):
    root=Path(root);out=root/'dataset/models'/item['repo'].replace('/','--');rows=read_json(out/'fixtures.json')
    for row in rows:
        q=row['query_id'];previous=canonical.get(q)
        if previous and previous['split']!=row['split'] and row['split']!='reuse_only':
            row['split']='reuse_only'
            append(root/'reports/duplicate_index.jsonl',{'query_id':q,'origin':row['source'],'model':row['model'],'reason':'cross-split identical contract; reuse-only'})
        elif previous:
            origin={'model':row['model'],'source':row['source']}
            if origin not in previous['origins']:previous['origins'].append(origin)
        else:canonical[q]={'split':row['split'],'origins':[{'model':row['model'],'source':row['source']}]}
        row.setdefault('novel_contract',not bool(previous))
    write_json(root/'dataset/canonical_contracts.json',canonical);write_json(out/'fixtures.json',rows)
    return rows


def collect_legacy(root,manifest,deadline,stop,primary_limit):
    from .prefetch import DownloadQueue
    from .collection_policy import POLICY
    from .diverse_collection import quality_report
    from .fixtures import load_fixture
    from .session_recheck import recheck
    root=Path(root);canonical_path=root/'dataset/canonical_contracts.json'
    canonical=read_json(canonical_path) if canonical_path.exists() else {}
    outcomes={};todo=deque()
    for item in manifest['models']:
        if item['split']=='final_test':continue
        out=root/'dataset/models'/item['repo'].replace('/','--');done=out/'complete.json'
        if done.exists():outcomes[item['repo']]=read_json(done)
        elif item['admission']!='allowed':
            append(root/'reports/failure_index.jsonl',{'model':item['repo'],'stage':'metadata_admission','reason':item.get('error',item['admission'])})
        else:todo.append(item)
    with DownloadQueue(root,list(todo),deadline,stop) as downloads:
        while todo and not stop() and (deadline is None or time.time()<deadline-180):
            wave=preparation_wave(todo,root)
            write_json(root/'progress.json',{'phase':'CPU_prepare','active_models':[m['repo'] for m in wave],'models_finished':sum(v.get('remaining_candidates')==0 and v.get('status')=='processed' for v in outcomes.values()),'queue_models':len(todo),'shared_queue':True,'time':time.time()})
            for item in wave:downloads.activate(item)
            with cf.ThreadPoolExecutor(max_workers=len(wave)) as pool:
                receipts=list(pool.map(lambda item:legacy_prepare(root,item,downloads,deadline),wave))
            groups=[]
            for item,receipt in zip(wave,receipts):
                if receipt['returncode']:
                    outcome={'model':item['repo'],'split':item['split'],'extract':receipt,'status':'extraction_failed','observed_revision':item['revision']}
                    outcomes[item['repo']]=outcome
                    append(root/'reports/failure_index.jsonl',{'model':item['repo'],'stage':'CPU_extract','receipt':receipt})
                    continue
                rows=register_fixtures(root,item,canonical)
                groups.append({'item':item,'fixtures':rows,'receipt':receipt,'destination':root/'dataset/measurements'/item['repo'].replace('/','--')})
            # Barrier: no extraction or downloads may run in performance windows.
            downloads.wait_for_downloads()
            if groups:
                active={g['item']['repo'] for g in groups}
                limit=primary_limit-sum(v.get('accepted',0) for name,v in outcomes.items() if name not in active)
                if limit<1:raise InputError('primary measurement budget reached; preserve incomplete models')
                config={'max_measurements':limit,'measurement_policy':POLICY,'candidates_per_query':6,'prepared_queue_jobs':70,'device_batch_jobs':1,'prepared_queue_bytes':512*1024**2,'window_budget_s':1800,'deadline_unix':deadline,'device_hard_timeout_s':600}
                results=measure_models(root,groups,config,stop=stop,phase='diverse-collection')
                for group in groups:
                    item=group['item'];repo=item['repo'];out=root/'dataset/models'/repo.replace('/','--')
                    accepted,failed=results[repo]
                    for failure in failed:append(root/'reports/failure_index.jsonl',{'model':repo,'split':item['split'],**failure})
                    gaps=read_json(out/'support_gaps.json')
                    write_json(out/'support_gaps.json',[dict(g,split=item['split'],status='measurement_missing',reproduce=[sys.executable,'-m','tplmachine.research.diverse_collection','extract',str(root),'--item',str(root/'reports'/(repo.replace('/','--')+'.request.json'))]) for g in gaps])
                    # Keep a durable standalone reproduction request alongside attempt logs.
                    write_json(root/'reports'/(repo.replace('/','--')+'.request.json'),item)
                    remaining=read_json(group['destination']/'diverse-collection-result.json')['remaining']
                    old=outcomes.get(repo,{})
                    outcome={'model':repo,'split':item['split'],'extract':group['receipt'],'status':'processed','observed_revision':item['revision'],'selected_contracts':len(group['fixtures']),'accepted':len(accepted),'failed':len(failed),'support_gaps':len(gaps),'remaining_candidates':remaining,'shared_queue':str(root/'dataset/shared_queue/diverse-collection')}
                    write_json(out/('partial.json' if remaining else 'complete.json'),outcome);outcomes[repo]=outcome
                    if remaining and not stop():
                        if old.get('remaining_candidates')==remaining and not accepted and not failed:raise InputError('shared queue made no progress; retain pending candidates')
                        todo.append(item)
                    cache=downloads.cache_for(item)
                    with cache.lock():cache.cleanup_completed(out/'complete.json')
                    for row in group['fixtures']:
                        data=load_fixture(row['fixture'])
                        if len(data['args'])!=len(row['contract']['inputs']):raise InputError('cache-independent fixture reproduction failed')
                    write_json(out/'post_cleanup_reproduction.json',{'passed':True,'tested':len(group['fixtures']),'hf_cache_required':False})
                    recheck(root,repo.replace('/','--'),accepted,config,stop)
            cleanup_finished_caches(root,manifest['models'])
            # Only now may the downloader refill slots for the next CPU phase.
            for item in wave:downloads.consumed(item)
            quality_report(root)
            write_json(root/'progress.json',{'phase':'shared_wave_complete','models_finished':sum(v.get('status')=='processed' and v.get('remaining_candidates')==0 for v in outcomes.values()),'queue_models':len(todo),'active_models':[m['repo'] for m in wave],'stopped':stop(),'shared_queue':True,'time':time.time()})
    return outcomes
