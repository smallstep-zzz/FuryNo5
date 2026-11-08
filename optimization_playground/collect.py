"""Optional SDK adapter. Experiments call TCLMachine's unchanged safe primitives."""
import concurrent.futures as cf
import fcntl
import os
import shutil
from pathlib import Path
import time
from dataclasses import asdict

from tplmachine.io import digest, read_json, write_json, InputError


def retained_action(row, check, retry=False, external=False):
    from tplmachine.evidence import candidate_rejection
    if check['accepted']:return 'reuse'
    if not candidate_rejection(row,check):raise InputError('retained integrity/environment evidence is invalid: '+str(check['reasons']))
    return 'remeasure' if retry and not external else 'skip'


def collect_query(query, plans, root, config=None):
    from tplmachine.research.backend import scope
    from tplmachine.research.collection_policy import POLICY
    from tplmachine.research.watchdog import cpu_budget, memory_budget, compile_isolated, device_batch
    from tplmachine.evidence import admit
    from fxbex.settings import lock_path
    config = config or {}; root = Path(root); root.mkdir(parents=True, exist_ok=True)
    policy = config.get('measurement_policy', dict(POLICY, protocol_version='resident-whole-L2-mean-v1-b30'))
    expected = scope(policy['protocol_version'])
    if (root/'expected_environment.json').exists() and read_json(root/'expected_environment.json')!=expected:
        raise InputError('environment changed; preserve old data and start a new dataset root')
    write_json(root/'expected_environment.json', expected)
    cache_base = Path(os.environ.get('PLAYGROUND_COMPILER_CACHE_ROOT', str(Path.home()/'.cache/TCLMachine/optimization-playground/compiler_cache')))
    cache = cache_base/digest(expected); cache.mkdir(parents=True, exist_ok=True)
    os.environ['TPL_COMPILER_CACHE'] = str(cache)
    write_json(root/'cache_identity.json', {'compiler_environment':digest(expected),'directory':str(cache),
               'shared_global_cache_modified':False})
    budget, memory = cpu_budget(), memory_budget()
    if memory['available_bytes'] is None: raise InputError('unknown effective memory budget')
    slots = min(budget['compile_workers'], (memory['available_bytes']-memory['reserve_bytes'])//memory['per_compile_worker_bytes'])
    if slots < 1: raise InputError('insufficient memory headroom')
    if not 1 <= len(plans) <= 8: raise InputError('at most8 small candidates per query')
    jobs, good, failures, ready_metas = [], [], [], []
    for plan in plans:
        key = digest({'query': query['query_id'], 'fixture': query['fixture_sha256'],
                      'plan': asdict(plan), 'source_version': digest(expected)})[:24]
        path = root/'prepared'/key
        if (path/'measurement.json').exists():
            row = read_json(path/'measurement.json'); check = admit(row, expected)
            action=retained_action(row,check,config.get('retry_failed',False),path.is_symlink())
            if action=='reuse':good.append(row);continue
            if action=='skip':
                failures.append({'candidate_id':key,'phase':'retained_admission','reasons':check['reasons']});continue
            from tplmachine.research.l2_runtime import verify
            meta=read_json(path/'prepare.json')
            if not verify(meta):raise InputError('retained compiled artifact integrity failed')
            archive=root/'rejected_attempts'/(key+'__'+str(time.time_ns()))
            archive.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(path,archive,symlinks=True)
            (path/'measurement.json').unlink()
            ready_metas.append(meta);continue
        if (path/'failure.json').exists() and not config.get('retry_failed',False):
            failures.append(read_json(path/'failure.json')); continue
        if path.exists():
            archive = root/'rejected_attempts'/(key+'__'+str(time.time_ns()))
            archive.parent.mkdir(parents=True, exist_ok=True); path.rename(archive)
        job = {'candidate_id': key, 'plan': asdict(plan), 'workload': query, 'output': str(path),
               'threads': budget['compile_threads'], 'torch_threads': 1, 'compile_timeout_s': 900}
        write_json(path/'job.json', job); jobs.append(job)
    prepared = list(ready_metas)
    with cf.ThreadPoolExecutor(max_workers=slots) as pool:
        futures = {pool.submit(compile_isolated, job): job for job in jobs}
        for future in cf.as_completed(futures):
            job = futures[future]
            try: prepared.append(future.result())
            except Exception as exc:
                failure = {'candidate_id': job['candidate_id'], 'phase': 'compile', 'error': str(exc)[:1500]}
                failures.append(failure); write_json(Path(job['output'])/'failure.json', failure)
    # The process pool is completely drained before any performance window.
    total = sum((Path(m['output'])/name).stat().st_size for m in prepared for name in m['artifact_files'])
    if total > 512*1024**2: raise InputError('prepared artifact memory budget exceeded')
    device_state={'consecutive_faults':0}
    for meta in prepared:
        stop = os.environ.get('TPL_COLLECTION_STOP_FILE')
        if stop and Path(stop).exists() and read_json(stop).get('stop'): raise InputError('stop requested')
        request = root/'batches'/(meta['candidate_id']+'.json')
        write_json(request, {'artifacts': [meta], 'expected_environment': expected, 'measurement_policy': policy})
        lock = lock_path(); lock.parent.mkdir(parents=True, exist_ok=True)
        before = time.monotonic()
        with lock.open('a') as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            wait_s = time.monotonic()-before
            result = device_batch(request, fd, {'device_hard_timeout_s': 300}, state=device_state)
        for row in result['records']:
            check = admit(row, expected)
            if check['accepted']: good.append(row)
            else: failures.append({'candidate_id': row.get('candidate_id'), 'phase': 'admission', 'reasons': check['reasons']})
        write_json(request.with_suffix('.isolation.json'), {'lease_wait_s': wait_s, 'compile_workers_active': 0,
                   'runtime_trainers_active': 0, 'resident_candidates': 1})
    write_json(root/'result.json', {'accepted': len(good), 'failures': failures, 'runtime_promotion': False})
    return good, failures


def pilot(root, retained=None, resume=False, retry_failed=False):
    from tplmachine.research.l2_collect import make_query
    from .methods.egraph import propose
    root = Path(root); root.mkdir(parents=True, exist_ok=resume)
    if resume and (root/'summary.json').exists():
        shutil.copyfile(root/'summary.json',root/('summary.before-resume-'+str(time.time_ns())+'.json'))
    imported = []
    if retained:
        imported = [read_json(p) for p in (Path(retained)/'prepared').glob('*/prepare.json')]
    # Qualify the whole adapter with one tiny real kernel before the full pilot.
    from tplmachine.research.rules import SchedulePlan
    smoke = make_query(root/'smoke', 'gated_mlp',
        {'rows':1,'hidden':16,'intermediate':32,'activation':'silu'}, 'bfloat16',
        {'kind':'boundary_case','repo':'local/playground-smoke'})
    good, bad = collect_query(smoke, [SchedulePlan()], root/'smoke')
    if len(good)!=1 or bad: raise InputError('tiny NPU smoke failed; full collection not started')
    results=[]; complete=0
    shapes=[(1,16,32),(4,24,48),(1,32,64),(4,48,96),(1,64,128),(4,96,192),(1,128,256),(4,192,384),
            (1,96,192),(4,128,256),(1,192,384),(4,256,512),(1,256,512),(4,384,768),(1,384,768),(4,512,1024)]
    for index, (m,k,n) in enumerate(shapes):
        if index>=8 and complete>=8: break
        folder = root/f'query-{index}'
        query = make_query(folder, 'gated_mlp', {'rows':m,'hidden':k,'intermediate':n,'activation':'silu'},
                           'bfloat16', {'kind':'boundary_case','repo':'local/playground-pilot'})
        matching = [v for v in imported if v['query_id']==query['query_id']]
        if matching:
            query = matching[0]['workload']
            for meta in matching:
                source = Path(meta['output']); link = folder/'prepared'/meta['candidate_id']
                link.parent.mkdir(parents=True, exist_ok=True)
                if not link.exists(): link.symlink_to(source, target_is_directory=True)
                elif link.is_symlink() and link.resolve()!=source.resolve(): raise InputError('unexpected retained artifact link')
        plans, _ = propose(query['contract'])
        write_json(root/'progress.json', {'phase':'collect','query':index+1,'max_queries':len(shapes),'complete_graph_target':8,'shape':[m,k,n]})
        good, bad = collect_query(query, plans, folder, {'retry_failed':retry_failed})
        if len(good)==8 and not bad:complete+=1
        results.append({'query':index,'accepted':len(good),'failures':bad})
    write_json(root/'summary.json', {'status':'training_cohort_ready' if complete>=8 else 'completed_with_issues',
          'complete_graphs':complete,'attempted_graphs':len(results),'blocked_graphs':len(results)-complete,
          'queries':results,'runtime_promotion':False})
    return root
