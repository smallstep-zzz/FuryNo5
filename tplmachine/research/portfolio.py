"""Durable bounded closed-region candidate competition. No serving promotion."""
import argparse,json,os,sqlite3,time,subprocess,sys,fcntl
from pathlib import Path
from ..io import read_json,write_json,digest,file_digest,InputError
from .jobs import wait_process


def connect(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(root/'queue.sqlite',timeout=30);db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, spec TEXT, status TEXT, receipt TEXT)');db.commit();return db


def enqueue(root,shape,origin):
    if len(shape)!=3 or any(type(x)is not int or x<1 for x in shape):raise InputError('positive static M,H,N required')
    m,h,n=shape
    if m>16 or max(h,n)>8192 or (m*h+6*h*n)*2>128*1024**2:raise InputError('bounded portfolio admission exceeded')
    from ..torch_backend import environment
    task={'shape':shape,'family':'closed_two_block_gated_mlp','dtype':'bfloat16','rounding':'per operation BF16',
          'environment':environment(),'source_scope':'synthetic closed region; not actual model adjacency'}
    identity=digest(task);task['origin']=origin
    db=connect(root)
    try:
        with db:db.execute('INSERT OR IGNORE INTO tasks VALUES(?,?,?,NULL)',(identity,json.dumps(task),'pending'))
    finally:db.close()
    return identity


def discover(root,wave):
    added=[]
    for p in sorted(Path(wave).glob('models/*/cpu/prepared_probe.json')):
        prepared=read_json(p);cfg=read_json(prepared['source_config']['path']);c=cfg.get('text_config',cfg)
        if c.get('hidden_act',c.get('hidden_activation'))!='silu':continue
        if c.get('num_hidden_layers',0)<2:continue
        try:added.append(enqueue(root,[1,c.get('hidden_size'),c.get('intermediate_size')],prepared['model']))
        except InputError:continue
    return sorted(set(added))


def drain(root,limit=1,timeout=600):
    if not 1<=limit<=5:raise InputError('bounded job count required')
    root=Path(root);root.mkdir(parents=True,exist_ok=True);out=[]
    with (root/'worker.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return {'status':'worker_already_active'}
        db=connect(root)
        try:
            # This exclusive coordinator owns child death/recovery receipts.
            with db:db.execute("UPDATE tasks SET status='interrupted' WHERE status='running'")
            for identity,text in db.execute("SELECT id,spec FROM tasks WHERE status='pending' ORDER BY rowid LIMIT ?",(limit,)).fetchall():
                task=json.loads(text);attempt=root/'runs'/identity/str(time.time_ns());attempt.mkdir(parents=True)
                write_json(attempt/'task.json',task)
                with db:db.execute("UPDATE tasks SET status='running' WHERE id=?",(identity,))
                with (attempt/'worker.log').open('w') as log:
                    child=subprocess.Popen([sys.executable,'-m','tplmachine.research.portfolio','execute','--task',str(attempt/'task.json'),'--output',str(attempt/'measurement')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:code=wait_process(child,timeout)
                    except TimeoutError:
                        import signal
                        os.killpg(child.pid,signal.SIGKILL);child.wait();code=124
                receipt={'status':'passed' if code==0 else 'failed','returncode':code,'output':str(attempt),'runtime_promotion':False}
                if (attempt/'measurement/result.json').exists():
                    r=read_json(attempt/'measurement/result.json');receipt.update(selected=r.get('selected'),reduction=r.get('reduction_vs_split_deferred'))
                write_json(attempt/'receipt.json',receipt)
                with db:db.execute('UPDATE tasks SET status=?,receipt=? WHERE id=?',(receipt['status'],json.dumps(receipt),identity))
                out.append(receipt)
        finally:db.close()
    result={'status':'completed','results':out,'llm_calls':0,'runtime_promotion':False};write_json(root/'last-drain.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['enqueue','discover','drain','execute','status']);p.add_argument('--root');p.add_argument('--shape',type=int,nargs=3);p.add_argument('--wave');p.add_argument('--task');p.add_argument('--output');p.add_argument('--limit',type=int,default=1);a=p.parse_args()
    if a.action=='execute':
        from .portfolio_mlp import measure
        r=measure(tuple(read_json(a.task)['shape']),a.output);print(json.dumps({'status':r['status'],'selected':r['selected']}));return
    if not a.root:p.error('--root required')
    if a.action=='enqueue':r={'id':enqueue(a.root,a.shape,'explicit synthetic probe')}
    elif a.action=='discover':r={'ids':discover(a.root,a.wave)}
    elif a.action=='drain':r=drain(a.root,a.limit)
    else:
        db=connect(a.root)
        try:r={'counts':dict(db.execute('SELECT status,count(*) FROM tasks GROUP BY status'))}
        finally:db.close()
    print(json.dumps(r))
if __name__=='__main__':main()
