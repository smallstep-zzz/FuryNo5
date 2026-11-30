import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib import request, error

work = Path(__file__).resolve().parent
run = work / ('http-' + str(time.time_ns()))
run.mkdir()
oracle = json.loads((work / 'cpu-reference.json').read_text())['rows']
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
base = f'http://127.0.0.1:{port}/v1'
def fetch(path, payload=None, deadline=5):
    req = request.Request(base+path, data=None if payload is None else json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    try:
        with request.urlopen(req, timeout=deadline) as res:
            return json.load(res)
    except error.HTTPError as ex:
        raise RuntimeError(f'{ex.code}: {ex.read().decode()[:3500]}') from ex

relative = 'examples/fury-opt-serving'
script = '/work/' + relative + '/serve_recipe.py'
recipe = '/work/' + relative + '/qwen3-1.7b-opt.fxbx'
argv = ['taskset','-c','85,86','nice','-n','12',str(work/'guest.sh'),'env','HF_HUB_OFFLINE=1','FURIOSA_VISIBLE_CHIPS=2','PYTHONPATH=/work/src','PATH=/cache/http/vllm/bin:/usr/bin:/bin','VLLM_NO_USAGE_STATS=1','DO_NOT_TRACK=1','OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=1','RAYON_NUM_THREADS=2','TOKENIZERS_PARALLELISM=false','VLLM_LOGGING_LEVEL=INFO','FXBEX_NPU_LOCK=/root/.cache/fxbex/npu.lock','/cache/http/vllm/bin/python',script,recipe,'--port',str(port)]
report = {'status':'failed','port':port,'run':str(run),'requests':[],'cpu_affinity':'85,86','vllm_launcher':argv}
print(str(run),flush=True)
with (run/'service.log').open('w') as log:
    start = time.monotonic()
    p = subprocess.Popen(argv, cwd=work, stdout=log, stderr=subprocess.STDOUT,start_new_session=True)
    try:
        while p.poll() is None:
            try:
                models=fetch('/models')
                break
            except error.URLError:
                if time.monotonic()-start > 720:
                    raise TimeoutError('vLLM did not become ready within 12 minutes')
                time.sleep(2)
        else:
            raise RuntimeError(f'server terminated during startup (status {p.returncode})')
        report['ready_s'] = time.monotonic()-start
        report['models'] = models
        report['smi_ps'] = subprocess.check_output(['furiosa-smi','ps'],text=True)
        (run/'report.json').write_text(json.dumps(report,indent=2))
        model='Qwen/Qwen3-1.7B'
        assert any(m['id']==model for m in models['data'])
        def infer(item):
            payload={'model':model,'messages':[{'role':'user','content':item['prompt']}],
                     'temperature':0,'max_tokens':20,'return_token_ids':True,'stream':False}
            ts = time.monotonic()
            r=fetch('/chat/completions',payload,180)
            dt=time.monotonic()-ts
            c=r['choices'][0]
            i={'prompt':item['prompt'],'latency_s':dt,'text':c['message'].get('content'),'expected_text':item['text'],'token_ids':c.get('token_ids'),'reference_token_ids':item['output_ids'],'finish':c.get('finish_reason'),'prompt_ids_match':r.get('prompt_token_ids')==item['input_ids'],'text_match':c['message'].get('content')==item['text'],'token_ids_match':c.get('token_ids')==item['output_ids'],'usage':r.get('usage')}
            return i
        for item in oracle:
            i=infer(item)
            report['requests'].append(i)
            print(json.dumps(i,ensure_ascii=False),flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            report['concurrent']=list(pool.map(infer,oracle))
        rows = report['requests'] + report['concurrent']
        report['status'] = 'passed' if all(
            item['text_match'] and item['token_ids_match'] and item['prompt_ids_match']
            and item['finish'] == 'stop' for item in rows
        ) else 'output_difference'
    except Exception as ex:
        report['error']=repr(ex)
    finally:
        if p.poll() is None:
            log_path = run / 'service.log'
            frontend = re.search(r'\(APIServer pid=(\d+)\)', log_path.read_text())
            if frontend and os.getpgid(int(frontend[1])) == p.pid:
                os.kill(int(frontend[1]), signal.SIGTERM)
            else:
                report['status'] = 'frontend_not_identified'
                os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=65)
            except subprocess.TimeoutExpired:
                report['status'] = 'shutdown_timeout'
                os.killpg(p.pid,signal.SIGKILL)
                p.wait(timeout=10)
        report['launcher_exitcode'] = p.returncode
        log_text = (run / 'service.log').read_text()
        report['shutdown_errors'] = [line for line in log_text.splitlines() if any(
            word in line.lower() for word in ('traceback (most recent', 'logging error', 'force-killing')
        )]
        if p.returncode or report['shutdown_errors'] or 'Application shutdown complete' not in log_text:
            report['status'] = 'shutdown_failed'
        report['smi_after'] = subprocess.check_output(['furiosa-smi','ps'],text=True)
        (run/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:report[k] for k in ('status','run','ready_s','error') if k in report}),flush=True)
sys.exit(0 if report['status']=='passed' else 1)
