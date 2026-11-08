"""Explicit offline improvement workspace; no automatic kernel repair or deployment."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import json
import math
import re
from pathlib import Path
import shutil
import time

from .io import InputError, canonical, digest, file_digest, read_json, write_json
from .store import ResultStore


@contextmanager
def _initialize(root):
    # SQLite busy_timeout does not reliably cover simultaneous journal-mode setup.
    import fcntl
    with (Path(root)/'initialize.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield


def issue_signature(row):
    from .research.checkpoint_training import failure_key
    cause = failure_key(row)
    label = cause
    message = str(row.get('message', row.get('error', 'unknown'))).lower()
    if 'no compilable tactic' in message:
        cause = 'compiler_estimator_tactic_gap' if row.get('stage')=='tool_evaluate' else 'compiler_tactic_gap'
        label = cause
    elif cause == row.get('stage', 'unclassified'):
        message = re.sub(r'0x[0-9a-f]+|\b[0-9a-f]{16,}\b|/[^\s:]+|\b\d+(?:\.\d+)?\b', '<value>', message)
        cause = digest(message)[:16]
        label = 'unclassified: '+message.splitlines()[-1][:160]
    key=digest({'cause': cause, 'stage': row.get('stage'),
                'operator': row.get('operator'), 'dtype': row.get('dtype'),
                'tool_scope': row.get('tool_scope')})
    label=('surrogate_shape_generalization_gap' if row.get('stage')=='surrogate_validation' else label)
    return key,label


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with _initialize(self.root):
            self.store = ResultStore(self.root / 'improvement.sqlite')
            self.db = self.store.connection
            self.db.execute('CREATE TABLE IF NOT EXISTS issues (id TEXT PRIMARY KEY, group_id TEXT, record TEXT)')
            self.db.execute('CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, sample_key TEXT, record TEXT)')
            self.db.execute('CREATE TABLE IF NOT EXISTS profiles (id TEXT PRIMARY KEY, record TEXT)')
            self.db.commit()

    def ingest_profile(self, path, context):
        from .official_tools import edf_csv
        result=edf_csv(path)
        destination=self.root/'profiles'/(result['sha256']+'.csv')
        destination.parent.mkdir(exist_ok=True)
        if not destination.exists():shutil.copyfile(path,destination)
        if file_digest(destination)!=result['sha256']:raise InputError('retained EDF profile hash mismatch')
        record=dict(result,path=str(destination),context=context)
        key=digest({'sha256':result['sha256'],'context':context})
        with self.db:self.db.execute('INSERT OR IGNORE INTO profiles VALUES(?,?)',(key,canonical(record)))
        return record

    def issue(self, row):
        row=dict(row)
        if not isinstance(row.get('context'),dict) or not isinstance(row.get('stage'),str) or not row.get('sample_key'):
            raise InputError('issue requires stage, sample_key and a compact context object')
        message=str(row.get('message',''))
        if len(message)>1500:row['message']=message[:500]+' ... '+message[-950:]
        if len(canonical(row).encode())>4096:
            raise InputError('issue exceeds4KiB; keep raw evidence on disk and link its minimal reproduction')
        key, cause = issue_signature(row)
        identity = digest({'sample': row.get('sample_key'), 'context': row.get('context'), 'group': key})
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO issues VALUES(?,?,?)',
                            (identity, key, canonical(dict(row, cause=cause))))

    def report(self, output):
        output = Path(output)
        groups = []
        for key, count in self.db.execute('SELECT group_id,count(*) FROM issues GROUP BY group_id ORDER BY count(*) DESC,group_id'):
            rows=[];seen=set()
            for item in self.db.execute('SELECT record FROM issues WHERE group_id=? ORDER BY id',(key,)):
                row=json.loads(item[0]);context=row.get('context',{})
                signature=digest(context.get('shape',context.get('inputs',row.get('sample_key'))))
                if signature not in seen:rows.append(row);seen.add(signature)
                if len(rows)==3:break
            sample = rows[0]
            cause=issue_signature(sample)[1]
            owner = 'FHA' if sample['stage'] in ('compile', 'numerical', 'npu_execution', 'cpu_fallback') else 'TCLMachine'
            packet = {'schema': 'tclmachine.repair-packet.v1', 'group_id': key, 'occurrences': count,
                      'owner': owner, 'cause': cause, 'stage': sample['stage'],
                      'facts': {'message': sample.get('message'), 'operator': sample.get('operator'),
                                'dtype': sample.get('dtype'), 'tool_scope': sample.get('tool_scope'),
                                'environment': sample.get('environment')},
                      'hypothesis': 'not established; use the retained minimal reproduction',
                      'representatives': rows, 'required_return': ['root_cause', 'changed_files', 'test_result', 'remaining_gap'],
                      'constraints': ['reuse existing rule first', 'keep precision contract', 'no SDK upgrade',
                                      'no CPU fallback as success', 'only inspect linked reproduction initially']}
            write_json(output / 'issues' / (key + '.json'), packet)
            groups.append({'group_id': key, 'occurrences': count, 'cause': cause, 'owner': owner,
                           'stage': sample['stage'], 'packet': str(output / 'issues' / (key + '.json'))})
        write_json(output / 'issue_index.json', groups)
        result = {'schema': 'tclmachine.improvement-report.v1', 'mode': 'improvement',
                  'unique_evaluations': self.db.execute('SELECT count(*) FROM results').fetchone()[0],
                  'logical_requests': self.db.execute('SELECT count(*) FROM requests').fetchone()[0],
                  'hardware_profile_files':self.db.execute('SELECT count(*) FROM profiles').fetchone()[0],
                  'unique_issue_groups': len(groups), 'issue_occurrences': sum(g['occurrences'] for g in groups),
                  'groups': groups[:20], 'all_groups': str(output / 'issue_index.json'),
                  'automatic_repair': False, 'automatic_deployment': False, 'llm_calls': 0}
        write_json(output / 'issues.json', result)
        return result

    def close(self):
        self.store.close()


def cached_evaluation(root,key,source,tool,target,evaluator=None):
    from .official_tools import evaluate
    import fcntl
    root=Path(root);claims=root/'claims';claims.mkdir(exist_ok=True)
    with (claims/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with _initialize(root):cache=ResultStore(root/'improvement.sqlite')
        with cache:
            old=cache.get(key)
            if old is not None:return old,False
            try:record=(evaluator or evaluate)(source,tool,root/'evaluations'/(key+'-'+str(time.time_ns())),target=target)
            except Exception as exc:
                record={'status':'failed','source_kind':'compiler_estimate','estimated_cycles':None,
                        'message':type(exc).__name__+': '+str(exc)[:1000],
                        'hardware_measured':False,'selector_label_eligible':False}
            cache.put(key,record);return record,True


def collect(tasks, data_root, report_root, *, workers=4, target='renegade-8pe', tool=None, evaluator=None):
    from .official_tools import capabilities, evaluate
    if not 1 <= workers <= 8 or not 1 <= len(tasks) <= 4096:
        raise InputError('bounded workers1..8 and tasks1..4096 required')
    report_root = Path(report_root)
    report_root.mkdir(parents=True, exist_ok=False)
    work = Workspace(data_root)
    started = time.monotonic()
    try:
        tool = tool or capabilities()
        write_json(report_root / 'capabilities.json', tool)
        if not tool.get('available') or not tool.get('evaluate_tcl'):
            raise InputError('compiler estimator unavailable; no implicit NPU fallback or SDK install')
        disk=shutil.disk_usage(work.root)
        if disk.free < 2 * 1024**3 or disk.used / disk.total >= .90:
            raise InputError('disk reserve/90% gate prevents new bulk data')
        from .research.storage import usage
        cap=1_000_000_000_000 if work.root.is_relative_to(Path.home()/'.cache') else 100_000_000_000
        if usage(work.root)['logical_file_bytes'] + len(tasks)*2*1024**2 > cap:
            raise InputError('bulk data ceiling prevents new work; no existing data was removed')
        pending, contexts, records = {}, {}, {}
        for task in tasks:
            source = Path(task['source']).resolve()
            identity = digest({'tcl_sha256': file_digest(source), 'tool': tool, 'target': target})
            contexts.setdefault(identity, []).append(task)
            with work.db:
                work.db.execute('INSERT OR IGNORE INTO requests VALUES(?,?,?)',
                    (digest({'sample': identity, 'context': task}), identity, canonical(task)))
            cached = work.store.get(identity)
            if cached is not None:
                records[identity] = cached
            else:
                pending[identity] = source
        executed=0
        # External processes do CPU work; SQLite serializes short result transactions.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(cached_evaluation,work.root,key,source,tool,target,evaluator):key for key,source in pending.items()}
            for future in as_completed(futures):
                key = futures[future]
                record,new=future.result();executed+=int(new)
                records[key] = record
        for key, record in records.items():
            if record['status'] != 'estimated':
                for task in contexts[key]:
                    work.issue({'stage': 'tool_evaluate', 'message': record.get('message', 'evaluation failed'),
                        'operator': task.get('operator'), 'dtype': task.get('dtype'), 'sample_key': key,
                        'context': task, 'tool_scope': digest(tool),
                        'environment': {'compiler':tool.get('version'),'target':target},
                        'reproduce': record.get('receipt', {}).get('command')})
        from .cost_provider import CostEstimator
        provider=CostEstimator(work.root,target=target,tool=tool)
        costs=[{'key':key,**provider.from_observation(record,shape=contexts[key][0].get('shape'),
                operator=contexts[key][0].get('operator'),dtype=contexts[key][0].get('dtype'))}
               for key,record in records.items()]
        write_json(report_root/'costs.json',costs)
        result = work.report(report_root)
        result.update(status='completed', estimated=sum(r['status'] == 'estimated' for r in records.values()),
                      failed=sum(r['status'] != 'estimated' for r in records.values()),
                      new_tool_calls=executed, reused_evaluations=len(records) - executed,
                      npu_calls=0, wall_s=time.monotonic() - started, data_root=str(work.root), target=target,
                      downstream_cost_policy='official_first_then_learned_fallback',costs=str(report_root/'costs.json'))
        write_json(report_root / 'sample_index.json', [{'key': key, 'contexts': contexts[key]} for key in records])
        write_json(report_root / 'summary.json', result)
        return result
    finally:
        work.close()


def fit_tool_surrogate(data_root, report_root, output, *, threads=4):
    """Optional cheap prior of compiler estimates; isolated from hardware predictors."""
    if not 1 <= threads <= 16:
        raise InputError('surrogate threads must be1..16')
    from .official_tools import parse_cycles
    work = Workspace(data_root)
    try:
        from .io import iter_sample_index
        index = iter_sample_index(Path(report_root) / 'sample_index.json')
        rows = []
        for item in index:
            observation = work.store.get(item['key'])
            if observation is None or observation.get('status') != 'estimated':
                continue
            if (observation.get('source_kind') != 'compiler_estimate'
                    or observation.get('hardware_measured') is True
                    or observation.get('selector_label_eligible') is True):
                raise InputError('mixed target provenance in compiler surrogate')
            context = item['contexts'][0]
            # A whole region and one mm are different targets even with equal dimensions.
            if context.get('operator','aten.mm.default')!='aten.mm.default':continue
            m, k, n = context['shape']
            rows.append({'key': item['key'], 'group': digest([k, n]), 'features': [math.log2(m), math.log2(k), math.log2(n)],
                         'y': parse_cycles(str(observation['estimated_cycles'])),
                         'scope': digest({'tool': observation['tool'], 'target': observation['target']})})
    finally:
        work.close()
    groups = sorted({r['group'] for r in rows})
    if len(groups) < 3 or len(rows) < 16:
        return {'status': 'insufficient_data', 'rows': len(rows), 'groups': len(groups), 'hardware_predictor_changed': False}
    if len({r['scope'] for r in rows}) != 1:
        raise InputError('surrogate requires one compiler/target scope')
    hold = set(groups[::3])
    train, valid = [r for r in rows if r['group'] not in hold], [r for r in rows if r['group'] in hold]
    import numpy as np
    import xgboost as xgb
    output = Path(output)
    if output.resolve().is_relative_to(Path.home()/'.cache'):
        raise InputError('trained proposals belong in a durable report/model directory outside cache')
    output.mkdir(parents=True, exist_ok=False)
    x = np.asarray([r['features'] for r in train]);y = np.log([r['y'] for r in train])
    xv = np.asarray([r['features'] for r in valid]);actual = np.asarray([r['y'] for r in valid])
    # Smoke fit/save/fresh-object reload before the bounded real fit.
    smoke = xgb.XGBRegressor(n_estimators=2, max_depth=1, n_jobs=threads, random_state=19)
    smoke.fit(x[:4], y[:4]);smoke.save_model(output / 'smoke.ubj')
    check = xgb.XGBRegressor();check.load_model(output / 'smoke.ubj')
    if not np.allclose(check.predict(x[:4]), smoke.predict(x[:4])):
        raise InputError('surrogate smoke serialization failed')
    model = xgb.XGBRegressor(n_estimators=48, max_depth=2, learning_rate=.08,
                             tree_method='hist', n_jobs=threads, random_state=19)
    model.fit(x, y)
    model.save_model(output / 'compiler-surrogate.ubj')
    prediction = np.exp(model.predict(xv))
    baseline = float(np.exp(np.mean(y)))
    metric = lambda p: float(np.mean(abs(np.log(p / actual))))
    result = {'schema': 'tclmachine.compiler-surrogate.v1', 'mode': 'improvement',
        'status': 'proposal_better_than_constant' if metric(prediction) < metric(baseline) else 'retain_constant',
        'target': 'compiler_estimated_cycles', 'unit': 'cycles', 'rows': len(rows),
        'training_shape_groups': len(groups) - len(hold), 'validation_shape_groups': len(hold),
        'validation_policy': 'K,N disjoint within supplied corpus; not independent architecture generalization',
        'validation_mean_abs_log_error': metric(prediction), 'baseline_mean_abs_log_error': metric(baseline),
        'data_sha256': digest(rows), 'scope_sha256': rows[0]['scope'],
        'features': ['log2_M', 'log2_K', 'log2_N'], 'model_sha256': file_digest(output / 'compiler-surrogate.ubj'),
        'hardware_predictor_changed': False, 'automatic_activation': False, 'selector_label_eligible': False}
    write_json(output / 'model.json', result)
    if result['status']=='retain_constant':
        work=Workspace(data_root)
        try:
            work.issue({'stage':'surrogate_validation','message':'surrogate did not beat constant baseline on shape-disjoint validation',
                'sample_key':result['data_sha256'],'context':{'data_sha256':result['data_sha256'],'report':str(output/'model.json')},
                'tool_scope':result['scope_sha256']})
        finally:work.close()
    return result


def register_compiler_prior(model_directory,registry,models=()):
    """Publish an improvement-only prior, never a hardware-runtime decision."""
    import fcntl
    source=Path(model_directory);registry=Path(registry).resolve()
    if registry.is_relative_to(Path.home()/'.cache'):
        raise InputError('trained priors require a durable registry outside cache')
    metadata=read_json(source/'model.json')
    if (metadata.get('schema')!='tclmachine.compiler-surrogate.v1'
            or metadata.get('target')!='compiler_estimated_cycles'
            or metadata.get('automatic_activation') is not False):
        raise InputError('not an improvement-only compiler surrogate')
    if metadata.get('status')!='proposal_better_than_constant':
        return {'status':'retained_previous','reason':'proposal failed objective gate'}
    if file_digest(source/'compiler-surrogate.ubj')!=metadata['model_sha256']:
        raise InputError('trained prior hash mismatch')
    registry.mkdir(parents=True,exist_ok=True)
    with (registry/'update.lock').open('a') as lock:
        before=time.monotonic();fcntl.flock(lock,fcntl.LOCK_EX);wait_s=time.monotonic()-before
        version=digest({'metadata':metadata,'models':sorted(models)})
        destination=registry/'versions'/version;destination.mkdir(parents=True,exist_ok=True)
        target=destination/'compiler-surrogate.ubj'
        if not target.exists():shutil.copyfile(source/'compiler-surrogate.ubj',target)
        if file_digest(target)!=metadata['model_sha256']:raise InputError('registry artifact conflict')
        record={'schema':'tclmachine.registered-compiler-prior.v1','version':version,'model':str(target),
            'metadata':metadata,'models':sorted(models),'runtime_eligible':False,
            'improvement_only':True}
        write_json(destination/'manifest.json',record);write_json(registry/'latest.json',record)
        return {'status':'registered_for_improvement','version':version,'registry':str(registry),
                'runtime_eligible':False,'registration_wait_s':wait_s}
