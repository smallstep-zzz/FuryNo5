"""Pause only our recorded corpus child; guardian resumes it even if coordinator dies."""
import contextlib,os,signal,subprocess,sys,time
from pathlib import Path
from ..io import read_json,InputError
from .jobs import wait_process

def identity(pid):
 return Path('/proc/'+str(pid)+'/stat').read_text().split()[21]

def resume(pid,start):
 try:
  if identity(pid)==start and os.getpgid(pid)==pid:os.killpg(pid,signal.SIGCONT)
 except (FileNotFoundError,ProcessLookupError):pass

@contextlib.contextmanager
def pause_background(job):
 if not job or not Path(job).exists() or (Path(job)/'result.json').exists():yield {'paused':False,'reason':'no active background job'};return
 meta=read_json(Path(job)/'running.json');supervisor=meta['supervisor_pid'];pid=meta['child_pid']
 if meta['host']!=os.uname().nodename or identity(supervisor)!=meta['proc_start'] or os.getpgid(pid)!=pid:
  raise InputError('background job identity/ownership changed')
 start=identity(pid);reader,writer=os.pipe()
 guardian=subprocess.Popen([sys.executable,'-m','tplmachine.research.isolation',str(reader),str(pid),start],pass_fds=(reader,),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
 os.close(reader)
 try:
  os.killpg(pid,signal.SIGSTOP)
  # Existing parent cannot emit a stop acknowledgement. This bounded kernel-state
  # handshake is machine-local, never a training/LLM status polling loop.
  deadline=time.monotonic()+3
  while True:
   state=next(v for v in Path('/proc/'+str(pid)+'/status').read_text().splitlines() if v.startswith('State:'))
   if '\tT' in state or '\tt' in state:break
   if time.monotonic()>deadline:raise InputError('CPU background did not acknowledge pause')
   time.sleep(.01)
  yield {'paused':True,'pid':pid,'acknowledgement':'kernel stopped state'}
 finally:
  os.close(writer);wait_process(guardian,10)

if __name__=='__main__':
 fd,pid=int(sys.argv[1]),int(sys.argv[2]);start=sys.argv[3]
 signal.signal(signal.SIGHUP,signal.SIG_IGN)
 try:os.read(fd,1)
 finally:resume(pid,start)
