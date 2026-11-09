"""Durable bounded closed-region candidate competition. No serving promotion."""
import argparse,json,os,sqlite3,time,subprocess,sys,fcntl
from pathlib import Path
from ..io import read_json,write_json,digest,file_digest,InputError
from .jobs import wait_process


def connect(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(root/'queue.sqlite',timeout=30);db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, spec TEXT, status TEXT, receipt TEXT)');db.execute('CREATE TABLE IF NOT EXISTS snapshots(contract_id TEXT PRIMARY KEY, snapshot TEXT, task_id TEXT)');db.commit();return db


def enqueue(root,shape,origin,*,family='closed_two_block_gated_mlp',_environment=None):
    if len(shape)!=3 or any(type(x)is not int or x<1 for x in shape):raise InputError('positive static M,H,N required')
    m,h,n=shape
    from ..region_families import FAMILIES,admit_shape
    if family not in FAMILIES and family!='closed_two_block_gated_mlp':raise InputError('unregistered portfolio family')
    if family!='closed_two_block_gated_mlp':admit_shape(family,shape)
    size=(m*h*4+2*h) if family=='residual_layer_norm' else (m*h*n*4 if family=='attention_qkv' else m*h+6*h*n)
    if m>16 or max(h,n)>8192 or size*2>128*1024**2:raise InputError('bounded portfolio admission exceeded')
    from ..torch_backend import environment
    observed=environment() if _environment is None else _environment
    task={'shape':shape,'family':family,'dtype':'bfloat16','rounding':'per operation BF16' if family=='closed_two_block_gated_mlp' else 'BF16 matmul/residual, FP32 statistics/softmax',
          'environment':observed,'source_scope':'synthetic closed region; not actual model adjacency'}
    contract={k:v for k,v in task.items() if k not in ('environment','source_scope')}
    contract_id=digest(contract)
    from .tuning import registry_snapshot,retune_requests
    from ..contracts import Registry
    base=Path(__file__).parents[1]
    files={'torch_joint':['region_templates.py'],'tcl_joint':['mlp_regions.py','mlp_kernels.py'],
           'comparison_protocol':['research/portfolio_mlp.py','research/portfolio_binding.py','research/selected_runtime.py']}
    if family!='closed_two_block_gated_mlp':
        files={name:['region_families.py']+(['aten_kernels.py'] if family=='attention_qkv' and name=='tcl' else ['mlp_kernels.py'] if name=='tcl' else []) for name in FAMILIES[family]}
        files['comparison_protocol']=['research/region_race.py','research/portfolio_binding.py','research/selected_runtime.py','research/adaptive_sdk.py','research/adaptive_race.py','research/fault_domains.py']
    compiler=digest(task['environment'])
    registered=Registry(Path(root)/'implementations.json').entries()
    class Entries:
        def entries(self):
            return [{'id':name,'contract':contract,'compiler':compiler,
                     'source_hash':digest({f:file_digest(base/f) for f in names})}
                    for name,names in files.items()]+registered
    snapshot=registry_snapshot(Entries(),[contract],compiler,task['environment'])
    identity=digest({'contract':contract,'snapshot':snapshot})
    task.update(origin=origin,snapshot=snapshot,contract_id=contract_id,
                unbound_registry_ids=[r['id'] for r in registered if r['contract']==contract and r['compiler']==compiler])
    db=connect(root)
    try:
        with db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT snapshot,task_id FROM snapshots WHERE contract_id=?',(contract_id,)).fetchone()
            change=retune_requests(json.loads(old[0]) if old else None,snapshot)
            if not change['requests']:return old[1]
            task['retune_reason']=change['requests']
            db.execute('INSERT OR IGNORE INTO tasks VALUES(?,?,?,NULL)',(identity,json.dumps(task),'pending'))
            db.execute('INSERT OR REPLACE INTO snapshots VALUES(?,?,?)',(contract_id,json.dumps(snapshot),identity))
    finally:db.close()
    return identity


def refresh(root):
    db=connect(root)
    try:tasks=[json.loads(row[0]) for row in db.execute('SELECT spec FROM tasks')]
    finally:db.close()
    unique={(t['family'],tuple(t['shape'])):t for t in tasks}
    from ..torch_backend import environment
    env=environment() if unique else None
    return [enqueue(root,t['shape'],t['origin'],family=t['family'],_environment=env) for t in unique.values()]


def discover(root,wave):
    added=[];seen=set()
    from ..torch_backend import environment
    env=environment()
    pattern='waves/*/models/*/cpu/prepared_probe.json' if (Path(wave)/'waves').is_dir() else 'models/*/cpu/prepared_probe.json'
    for p in sorted(Path(wave).glob(pattern)):
        prepared=read_json(p);cfg=read_json(prepared['source_config']['path']);c=cfg.get('text_config',cfg)
        h,n=c.get('hidden_size'),c.get('intermediate_size');proposals=[]
        if type(h)is not int or h<1:continue
        if c.get('hidden_act',c.get('hidden_activation'))=='silu' and c.get('num_hidden_layers',0)>=2 and type(n)is int:
            proposals.extend([('closed_two_block_gated_mlp',[1,h,n]),('residual_gated_mlp',[1,h,n])])
        if 'layer_norm_eps' in c:proposals.append(('residual_layer_norm',[1,h,h]))
        heads=c.get('num_attention_heads');dim=c.get('head_dim')
        if dim is None and type(heads)is int and heads>0 and h%heads==0:dim=h//heads
        if type(dim)is int and 1<=dim<=256:proposals.append(('attention_qkv',[1,16,dim]))
        for family,shape in proposals:
            key=(family,tuple(shape))
            if key in seen:continue
            seen.add(key)
            try:added.append(enqueue(root,shape,prepared['model'],family=family,_environment=env))
            except InputError:continue
    return sorted(set(added))


def drain(root,limit=1,timeout=600):
    if not 1<=limit<=5:raise InputError('bounded job count required')
    root=Path(root);root.mkdir(parents=True,exist_ok=True);out=[]
    refresh(root)
    with (root/'worker.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return {'status':'worker_already_active'}
        db=connect(root)
        try:
            # This exclusive coordinator owns child death/recovery receipts.
            with db:db.execute("UPDATE tasks SET status='interrupted' WHERE status='running'")
            pending=db.execute("SELECT id,spec FROM tasks WHERE status='pending' ORDER BY rowid").fetchall()
            current_versions=dict(db.execute('SELECT contract_id,task_id FROM snapshots'))
            fresh=[];obsolete=[]
            for row in pending:
                spec=json.loads(row[1]);key=spec.get('contract_id')
                if key and current_versions.get(key)!=row[0]:obsolete.append((row[0],))
                else:fresh.append(row)
            with db:db.executemany("UPDATE tasks SET status='superseded' WHERE id=?",obsolete)
            pending=fresh
            order={'attention_qkv':0,'residual_layer_norm':1,'residual_gated_mlp':2,'closed_two_block_gated_mlp':3}
            pending.sort(key=lambda row:order.get(json.loads(row[1])['family'],9))
            for identity,text in pending[:limit]:
                task=json.loads(text)
                current=db.execute('SELECT task_id FROM snapshots WHERE contract_id=?',(task.get('contract_id'),)).fetchone()
                if current and current[0]!=identity:
                    with db:db.execute("UPDATE tasks SET status='superseded' WHERE id=?",(identity,))
                    continue
                if task.get('unbound_registry_ids'):
                    receipt={'status':'blocked','reason':'registered implementation lacks a portfolio execution adapter','implementation_ids':task['unbound_registry_ids']}
                    with db:db.execute("UPDATE tasks SET status='blocked',receipt=? WHERE id=?",(json.dumps(receipt),identity))
                    out.append(receipt);continue
                attempt=root/'runs'/identity/str(time.time_ns());attempt.mkdir(parents=True)
                write_json(attempt/'task.json',task)
                with db:db.execute("UPDATE tasks SET status='running',receipt=? WHERE id=?",(json.dumps({'output':str(attempt)}),identity))
                with (attempt/'worker.log').open('w') as log:
                    child=subprocess.Popen([sys.executable,'-m','tplmachine.research.portfolio','execute','--task',str(attempt/'task.json'),'--output',str(attempt/'measurement')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:code=wait_process(child,timeout)
                    except TimeoutError:
                        import signal
                        os.killpg(child.pid,signal.SIGKILL);child.wait();code=124
                receipt={'status':'passed' if code==0 else 'failed','returncode':code,'output':str(attempt),'runtime_promotion':False}
                if (attempt/'measurement/result.json').exists():
                    r=read_json(attempt/'measurement/result.json');receipt.update(selected=r.get('selected'),reduction=r.get('reduction_vs_split_deferred'))
                if code==0:
                    with (attempt/'binding.log').open('w') as log:
                        child=subprocess.Popen([sys.executable,'-m','tplmachine.research.portfolio_binding','--measurement',str(attempt/'measurement'),'--output',str(attempt/'runtime-validation')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        try:bound=wait_process(child,120)
                        except TimeoutError:
                            import signal
                            os.killpg(child.pid,signal.SIGKILL);child.wait();bound=124
                    receipt['comparison_status']='passed'
                    receipt['binding_validation']={'status':'passed' if bound==0 else 'failed','returncode':bound,'result':str(attempt/'runtime-validation/result.json')}
                    if bound:receipt['status']='failed'
                from ..diagnostics import diagnose
                packet=diagnose(read_json(attempt/'measurement/result.json') if (attempt/'measurement/result.json').exists() else receipt)
                write_json(attempt/'diagnosis.json',packet);receipt['diagnosis']=str(attempt/'diagnosis.json')
                write_json(attempt/'receipt.json',receipt)
                with db:db.execute('UPDATE tasks SET status=?,receipt=? WHERE id=?',(receipt['status'],json.dumps(receipt),identity))
                out.append(receipt)
        finally:db.close()
    result={'status':'completed','results':out,'llm_calls':0,'runtime_promotion':False};write_json(root/'last-drain.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['enqueue','discover','drain','execute','status']);p.add_argument('--root');p.add_argument('--shape',type=int,nargs=3);p.add_argument('--family',default='closed_two_block_gated_mlp');p.add_argument('--wave');p.add_argument('--task');p.add_argument('--output');p.add_argument('--limit',type=int,default=1);a=p.parse_args()
    if a.action=='execute':
        from .portfolio_mlp import measure
        task=read_json(a.task)
        from ..torch_backend import environment
        if task['environment']!=environment():raise InputError('portfolio environment changed; refresh the queue')
        try:
            if task['family']=='closed_two_block_gated_mlp':r=measure(tuple(task['shape']),a.output)
            else:
                from .region_race import run
                from .adaptive_sdk import qualified,run_region
                qualification=os.environ.get('TCL_ADAPTIVE_QUALIFICATION')
                if qualification and qualified(qualification,task['family'],task['shape']):
                    try:
                        r=run_region(task['family'],task['shape'],a.output,os.environ['TCL_ADAPTIVE_SERVICE_ROOT'],Path(a.root or Path(a.output).parents[3])/'adaptive-cache',os.environ.get('TCL_ADAPTIVE_WAVE'))
                    except Exception as exc:
                        # Preserve the local incident; legacy comparison remains usable.
                        write_json(Path(a.output)/'adaptive-fallback.json',{'error':str(exc)[:800]})
                        r=run(task['family'],task['shape'],Path(a.output)/'fixed-fallback',isolated=os.environ.get('TCL_PORTFOLIO_ISOLATED')=='1')
                        # Downstream consumers use the actual immutable result directory.
                        import shutil
                        for path in (Path(a.output)/'fixed-fallback').iterdir():
                            if path.is_file():shutil.copyfile(path,Path(a.output)/path.name)
                else:r=run(task['family'],task['shape'],a.output,isolated=os.environ.get('TCL_PORTFOLIO_ISOLATED')=='1')
        except Exception as exc:
            write_json(Path(a.output)/'failure.json',{'status':'failed','error':type(exc).__name__,'message':str(exc)[:1200]});return 1
        print(json.dumps({'status':r['status'],'selected':r['selected']}));return 0 if r['status']=='passed' else 1
    if not a.root:p.error('--root required')
    if a.action=='enqueue':r={'id':enqueue(a.root,a.shape,'explicit synthetic probe',family=a.family)}
    elif a.action=='discover':r={'ids':discover(a.root,a.wave)}
    elif a.action=='drain':r=drain(a.root,a.limit)
    else:
        db=connect(a.root)
        try:r={'counts':dict(db.execute('SELECT status,count(*) FROM tasks GROUP BY status'))}
        finally:db.close()
    print(json.dumps(r))
if __name__=='__main__':raise SystemExit(main())
