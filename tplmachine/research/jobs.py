"""Durable detached supervisor and kernel pidfd completion wait, never LLM polling."""
import argparse,json,os,select,signal,subprocess,sys,time
from pathlib import Path
from ..io import write_json,read_json,InputError


def _process_identity(pid):
 text=Path('/proc/'+str(pid)+'/stat').read_text()
 fields=text.rsplit(') ',1)[1].split()
 return fields[19],fields[0]


def _boot_id():
 try:return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
 except OSError:return None


def status(root):
 """A stale receipt after a host/process restart is never a compiler verdict."""
 root=Path(root)
 if (root/'result.json').exists():return read_json(root/'result.json')
 if not (root/'running.json').exists():return {'status':'starting','job':str(root)}
 meta=read_json(root/'running.json')
 reason=None
 if meta['host']!=os.uname().nodename:
  return dict(meta,status='unknown',reason='receipt belongs to another host',job=str(root))
 if meta.get('boot_id') and meta['boot_id']!=_boot_id():reason='host restarted'
 else:
  try:
   started,state=_process_identity(meta['supervisor_pid'])
   if started!=meta['proc_start']:reason='supervisor PID reused'
   elif state=='Z':reason='supervisor exited without a completion receipt'
  except (FileNotFoundError,ProcessLookupError):reason='supervisor vanished without a completion receipt'
  except OSError as error:
   return dict(meta,status='unknown',reason=str(error)[:200],job=str(root))
 if reason:
  if (root/'result.json').exists():return read_json(root/'result.json')
  return dict(meta,status='infrastructure_interrupted',reason=reason,job=str(root),
              compiler_verdict='unknown',resume_request=str(root/'request.json'))
 return dict(meta,status='running',job=str(root))


def pidfd_open(pid):
 if hasattr(os,'pidfd_open'):return os.pidfd_open(pid)
 import ctypes
 libc=ctypes.CDLL(None,use_errno=True)
 if hasattr(libc,'pidfd_open'):fd=libc.pidfd_open(pid,0)
 elif sys.platform=='linux' and os.uname().machine in ('x86_64','aarch64'):fd=libc.syscall(434,pid,0)
 else:raise OSError('kernel pidfd event API unavailable')
 if fd<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
 return fd

def wait_process(process,timeout=None):
 fd=pidfd_open(process.pid)
 try:
  ready=select.select([fd],[],[],timeout)[0]
  if not ready:raise TimeoutError('child execution deadline')
  return process.wait()
 finally:os.close(fd)


def launch(root,command):
 root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False)
 write_json(root/'request.json',{'command':command,'created':time.time(),'cwd':os.getcwd()})
 reader,writer=os.pipe()
 with (root/'supervisor.log').open('ab',buffering=0) as log:
  process=subprocess.Popen([sys.executable,'-m','tplmachine.research.jobs','worker',str(root)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(writer,),env=dict(os.environ,TPL_READY_FD=str(writer)))
 os.close(writer)
 try:ready=os.read(reader,4096)
 finally:os.close(reader)
 if not ready:raise InputError('supervisor failed before readiness; inspect '+str(root))
 return {'supervisor_pid':process.pid,'job':str(root),'completion':'python -m tplmachine.research.jobs wait '+str(root)}


def worker(root):
 root=Path(root);request=read_json(root/'request.json');signal.signal(signal.SIGHUP,signal.SIG_IGN)
 child=None
 def stop(sig,frame):
  (root/'stop.requested').touch()
  if child is not None:
   try:os.killpg(child.pid,signal.SIGTERM)
   except ProcessLookupError:pass
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 started=time.time();result={'status':'failed','started':started}
 try:
  with (root/'worker.log').open('ab',buffering=0) as log:
   child=subprocess.Popen(request['command'],cwd=request['cwd'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   write_json(root/'running.json',{'supervisor_pid':os.getpid(),'child_pid':child.pid,'started':started,'host':os.uname().nodename,'proc_start':_process_identity(os.getpid())[0],'boot_id':_boot_id()})
   ready=os.environ.pop('TPL_READY_FD',None)
   if ready is not None:
    try:os.write(int(ready),b'ready\n')
    except BrokenPipeError:pass
    finally:os.close(int(ready))
   code=wait_process(child)
   result.update(status='completed' if code==0 else ('crashed' if code<0 else 'failed'),returncode=code,signal=signal.Signals(-code).name if code<0 else None)
 except BaseException as exc:
  result.update(error=type(exc).__name__,message=str(exc)[:1000])
  if child is not None and child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM);child.wait()
 finally:
  result.update(finished=time.time(),wall_s=time.time()-started,job=str(root));write_json(root/'result.json',result)
 return 0 if result['status']=='completed' else 1


def wait(root):
 root=Path(root)
 if (root/'result.json').exists():return read_json(root/'result.json')
 # Startup readiness is a pipe event in the manager; CLI wait may be called before it.
 request=read_json(root/'request.json')
 if not (root/'running.json').exists():
  # No polling: use Linux inotify to wait for atomic running/result receipt creation.
  import ctypes,struct
  libc=ctypes.CDLL(None,use_errno=True);fd=libc.inotify_init1(os.O_CLOEXEC)
  if fd<0:raise OSError('inotify unavailable')
  try:
   wd=libc.inotify_add_watch(fd,os.fsencode(root),0x00000100|0x00000080)
   if wd<0:raise OSError('inotify watch failed')
   while not (root/'running.json').exists() and not (root/'result.json').exists():os.read(fd,4096)
  finally:os.close(fd)
 if (root/'result.json').exists():return read_json(root/'result.json')
 snapshot=status(root)
 if snapshot['status']!='running':return snapshot
 meta=read_json(root/'running.json');pid=meta['supervisor_pid']
 try:fd=pidfd_open(pid)
 except ProcessLookupError:
  return status(root)
 try:
  # Recheck after opening pidfd so a reused PID cannot make us wait for an
  # unrelated process that appeared between the first check and pidfd_open.
  snapshot=status(root)
  if snapshot['status']!='running':return snapshot
  select.select([fd],[],[])
 finally:os.close(fd)
 return status(root)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['start','worker','wait','status','stop']);p.add_argument('root');p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args();root=Path(a.root)
 if a.action=='start':result=launch(root,a.command[1:] if a.command[:1]==['--'] else a.command)
 elif a.action=='worker':return worker(root)
 elif a.action=='wait':result=wait(root)
 elif a.action=='stop':
  if status(root)['status']!='running':raise InputError('supervisor is not verified running; refusing to signal')
  meta=read_json(root/'running.json');pid=meta['supervisor_pid']
  if meta['host']!=os.uname().nodename or _process_identity(pid)[0]!=meta['proc_start']:raise InputError('supervisor identity changed; refusing to signal')
  (root/'stop.requested').touch();os.kill(pid,signal.SIGTERM);result={'stop_requested':True}
 else:result=status(root)
 print(json.dumps(result),flush=True);return 0

if __name__=='__main__':raise SystemExit(main())
