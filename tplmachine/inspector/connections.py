"""Local SSH registry. Private keys never leave the controller computer."""
import base64
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import tarfile
import threading
import time
from urllib.request import build_opener, ProxyHandler
from uuid import uuid4

from .worker import save

REMOTE_ROOT = '/root/dongjin/furyno5-inspector-agent'
AGENT_PORT = 8877
BRIDGE_PORT = 8879

GATEWAY = r'''
import json,os,signal
from pathlib import Path
r=json.load(__import__('sys').stdin)
p=Path('/root/.cache/furyno5-inspector/gateway-owner.json');p.parent.mkdir(parents=True,exist_ok=True)
def identity(pid):
 q=Path('/proc')/str(pid)
 return {'start':q.joinpath('stat').read_text().rsplit(')',1)[1].split()[19],
         'command':q.joinpath('cmdline').read_bytes().decode(errors='replace')}
if r['action']=='prepare':
 if p.is_file():
  old=json.loads(p.read_text())
  if old.get('controller')==r['controller']:
   try:
    actual=identity(old['pid'])
    if actual['start']==old['start'] and actual['command'].startswith('sshd: '):os.kill(old['pid'],signal.SIGTERM)
   except FileNotFoundError:pass
 print('{}')
else:
 inodes=set()
 for name in ('tcp','tcp6'):
  for line in Path('/proc/net/'+name).read_text().splitlines()[1:]:
   v=line.split()
   if int(v[1].rsplit(':',1)[1],16)==8879 and v[3]=='0A':inodes.add('socket:['+v[9]+']')
 owners=[]
 for q in Path('/proc').glob('[0-9]*'):
  try:
   if q.joinpath('comm').read_text().strip()!='sshd':continue
   if any(os.readlink(fd) in inodes for fd in q.joinpath('fd').iterdir()):owners.append(int(q.name))
  except OSError:pass
 if len(owners)!=1:raise RuntimeError('Cannot identify the Inspector SSH gateway owner')
 actual=identity(owners[0]);record={'controller':r['controller'],'pid':owners[0],'start':actual['start']}
 p.write_text(json.dumps(record));print('{}')
'''


class SSHError(RuntimeError):
    def __init__(self, message, returncode):
        super().__init__(message)
        self.returncode = returncode

BOOT = r'''
import json,os,subprocess,sys,time,urllib.request
from pathlib import Path
root=Path('/root/dongjin/furyno5-inspector-agent')
request=json.load(sys.stdin)
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
 h=json.load(opener.open('http://127.0.0.1:8877/api/health',timeout=2))
except Exception:h=None
if (h and h.get('api_version')==3 and h.get('server_id')==request['id']
    and h.get('source_stamp')==request['source_stamp']):
 print(json.dumps(h));sys.exit(0)
if h and h.get('active_job'):raise RuntimeError('Inspector upgrade waits for the active benchmark to finish')
old_pid=None
if h:
 pid=h.get('pid')
 old=Path('/root/dongjin/furyno5-inspector-20261126/server.pid')
 if not pid and old.is_file():pid=int(old.read_text())
 if not pid or b'inspect-web' not in Path('/proc/%s/cmdline'%pid).read_bytes():
  raise RuntimeError('Port 8877 is owned by an unrecognized service')
 old_pid=pid
python=sys.executable
old=Path('/root/dongjin/furyno5-inspector-20261126/launch.json')
env=dict(os.environ,PYTHONPATH=str(root))
profiles=None
timeout=1800
if old.is_file():
 saved=json.loads(old.read_text());python=saved['argv'][0]
 if '--timeout' in saved['argv']:
  timeout=int(saved['argv'][saved['argv'].index('--timeout')+1])
  if not 1<=timeout<=1800:raise ValueError('Host benchmark timeout must be 1..1800 seconds')
 extra=saved.get('pythonpath','').split(':')[1:]
 env['PYTHONPATH']=':'.join([str(root)]+extra)
 p=old.parent/'profiles.json'
 if p.is_file():profiles=p
candidates=[Path(python)]
settings=Path('/root/.config/fxbex/config.json')
if settings.is_file():
 candidate=json.loads(settings.read_text()).get('runtime_python')
 if candidate:candidates.append(Path(candidate))
if profiles:
 for profile in json.loads(profiles.read_text()).values():
  candidate=profile.get('runtime',{}).get('python')
  if candidate:candidates.append(Path(candidate))
candidates += [Path('/root/miniconda3/envs/furiosa/bin/python'),Path('/root/miniconda3/bin/python3')]
for candidate in dict.fromkeys(candidates):
 if not candidate.is_absolute() or not candidate.is_file():continue
 probe=subprocess.run([str(candidate),'-c','import fxbex.settings,furiosa.torch'],env=env,capture_output=True,timeout=20)
 if probe.returncode==0:python=str(candidate);break
else:raise RuntimeError('No host SDK interpreter with fxbex.settings and furiosa.torch; configure runtime_python or a host profile')
cache=Path('/root/.cache/fxbex/models')
roots=[cache] if cache.is_dir() and next(cache.rglob('*.fxbx'),None) else [Path('/root/dongjin')]
samples=Path('/root/.cache/furyno5-inspector/samples')
if samples.is_dir() and samples not in roots:roots.append(samples)
args=[python,'-m','tplmachine','inspect-web','--server-id',request['id'],'--port','8877','--timeout',str(timeout)]
for p in roots:args+=['--root',str(p)]
for p in (Path('/root/.cache/tclmachine-artifacts'),Path('/root/.local/share/tclmachine/artifacts')):
 if p.is_dir():args+=['--tcl-root',str(p)]
if profiles:args+=['--profiles',str(profiles)]
if old_pid:os.kill(old_pid,15);time.sleep(.5)
with (root/'server.log').open('a') as log:
 p=subprocess.Popen(args,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
(root/'server.pid').write_text(str(p.pid))
(root/'launch.json').write_text(json.dumps({'argv':args,'pythonpath':env['PYTHONPATH']}))
for attempt in range(250):
 try:
  h=json.load(opener.open('http://127.0.0.1:8877/api/health',timeout=1));print(json.dumps(h));break
 except Exception:time.sleep(.2)
else:raise RuntimeError('Inspector startup failed; read '+str(root/'server.log'))
'''


def auth_info(path):
    path = Path(path).expanduser()
    if not path.is_file():
        return {'status': 'key_missing', 'renewal_required': True, 'file': path.name}
    result = subprocess.run(['ssh-keygen', '-l', '-f', str(path)], capture_output=True, text=True, timeout=5)
    if result.returncode:
        return {'status': 'invalid_key', 'renewal_required': True, 'file': path.name}
    info = {'status': 'key_present', 'renewal_required': False, 'file': path.name,
            'fingerprint': result.stdout.split()[1], 'modified_at': path.stat().st_mtime,
            'kind': 'ssh_key', 'expires_at': None}
    cert = Path(str(path)+'-cert.pub')
    if cert.is_file():
        result = subprocess.run(['ssh-keygen', '-L', '-f', str(cert)], capture_output=True, text=True,
                                env=dict(os.environ, TZ='UTC'), timeout=5)
        if result.returncode:
            return {**info, 'status': 'invalid_certificate', 'renewal_required': True}
        info['kind'] = 'ssh_certificate'
        match = re.search(r'Valid: from \S+ to (\S+)', result.stdout)
        if match:
            expiration = datetime.fromisoformat(match[1]).replace(tzinfo=timezone.utc)
            info['expires_at'] = expiration.isoformat()
            if expiration.timestamp() <= time.time():
                info.update(status='certificate_expired', renewal_required=True)
            elif expiration.timestamp() - time.time() < 86400:
                info.update(status='certificate_expiring', renewal_required=True)
    return info


def classify_error(message):
    if 'REMOTE HOST IDENTIFICATION HAS CHANGED' in message:
        return 'host_key_changed'
    if 'Host key verification failed' in message:
        return 'host_key_verification_required'
    if 'Permission denied' in message or 'incorrect passphrase' in message:
        return 'authentication_failed'
    if 'expired' in message.lower():
        return 'certificate_expired'
    return 'connection_failed'


class Connections:
    def __init__(self, data, *, bridge_local_port=8891):
        self.root = Path(data).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        self.registry = self.root/'servers.json'
        self.records = json.loads(self.registry.read_text()) if self.registry.exists() else {}
        self.runtime = {}
        self.locks = {}
        self.guard = threading.Lock()
        self.bridge_local_port = bridge_local_port
        self.controller = sha256((str(self.root)+':'+socket.gethostname()).encode()).hexdigest()[:24]
        self.closing = False
        self.opener = build_opener(ProxyHandler({}))

    def persist(self):
        save(self.registry, self.records)
        os.chmod(self.registry, 0o600)

    def seed(self):
        for number, alias in [(3, 'furiosa-npu3'), (5, 'furiosa-npu'), (9, 'furiosa-npu9'),
                              (19, 'furiosa-npu19'), (25, 'furiosa-npu25')]:
            if str(number) in self.records:
                continue
            result = subprocess.run(['ssh', '-G', alias], capture_output=True, text=True, timeout=5)
            values = {}
            for line in result.stdout.splitlines():
                key, _, value = line.partition(' ')
                values.setdefault(key, value)
            path = Path(values.get('identityfile', '')).expanduser()
            if result.returncode or not path.is_file():
                continue
            self.records[str(number)] = {'id': str(number), 'name': f'{number}번 서버',
                'host': values['hostname'], 'user': values.get('user', 'root'), 'port': int(values['port']),
                'identity': str(path), 'known_hosts': values.get('userknownhostsfile', '').split()[0],
                'strict': 'yes'}
        self.persist()

    def public(self, server_id):
        row = self.records[server_id]
        status = self.runtime.get(server_id, {})
        credential = auth_info(row['identity'])
        reason = status.get('error_code')
        if reason in ('authentication_failed', 'certificate_expired'):
            credential.update(status=reason, renewal_required=True)
        return {'id': row['id'], 'name': row['name'], 'host': row['host'], 'port': row['port'],
                'credential': credential, 'status': status.get('status', 'not_checked'),
                'health': status.get('health'), 'error_code': reason,
                'error': status.get('error'), 'renewal_available': bool(row.get('renew_command'))}

    def listing(self):
        return [self.public(k) for k in self.records]

    def add(self, payload):
        name, port = payload.get('name'), payload.get('port')
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
            raise ValueError('Server name must be 1..80 characters')
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError('SSH port must be 1..65535')
        host = payload.get('host') or 'eval2.nxt.furiosa.ai'
        user = payload.get('user') or 'root'
        if not re.fullmatch(r'[A-Za-z0-9.-]+', host) or not re.fullmatch(r'[A-Za-z0-9_-]+', user):
            raise ValueError('Invalid SSH host/user')
        if any(r['host'] == host and r['port'] == port and r['user'] == user for r in self.records.values()):
            raise ValueError('This server is already registered; update its authentication file instead')
        server_id = 's_'+uuid4().hex[:12]
        path = self._store_key(server_id, payload)
        self.records[server_id] = {'id': server_id, 'name': name.strip(), 'host': host, 'port': port,
            'user': user, 'identity': str(path), 'known_hosts': str(self.root/'known_hosts'), 'strict': 'accept-new'}
        self.persist()
        return self.public(server_id)

    def _store_key(self, server_id, payload):
        encoded = payload.get('key_base64')
        if not isinstance(encoded, str) or len(encoded) > 180000:
            raise ValueError('Choose an authentication file of at most 128 KiB')
        try:
            raw = base64.b64decode(encoded, validate=True)
        except ValueError as error:
            raise ValueError('Invalid authentication upload') from error
        if len(raw) > 131072 or b'PRIVATE KEY-----' not in raw[:200]:
            raise ValueError('Expected an OpenSSH/PEM private key file')
        keys = self.root/'keys'
        keys.mkdir(mode=0o700, exist_ok=True)
        path = keys/(server_id+'-'+uuid4().hex[:12])
        with path.open('xb') as stream:
            os.chmod(path, 0o600)
            stream.write(raw)
        if auth_info(path)['status'] == 'invalid_key':
            path.unlink()
            raise ValueError('Authentication file is not a valid SSH key')
        return path

    def update_key(self, server_id, payload):
        row = self.records[server_id]
        path = self._store_key(server_id, payload)
        # Retain the previous key; replacement never overwrites an external file.
        row['previous_identity'] = row['identity']
        row['identity'] = str(path)
        self.close(server_id)
        self.persist()
        return self.connect(server_id)

    def renew(self, server_id):
        row = self.records[server_id]
        command = row.get('renew_command')
        if command:
            if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
                raise ValueError('Invalid host-owned renewal command')
            result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=60)
            if result.returncode:
                raise RuntimeError('Configured credential renewal failed; see provider diagnostics')
        elif self.runtime.get(server_id, {}).get('error_code') in ('authentication_failed', 'certificate_expired'):
            return {'status': 'replacement_required', 'action': 'choose_authentication_file'}
        self.close(server_id)
        return self.connect(server_id)

    def ssh_args(self, row):
        return ['ssh', '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes',
                '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3',
                '-o', 'StrictHostKeyChecking='+row.get('strict', 'yes'),
                '-o', 'UserKnownHostsFile='+row['known_hosts'], '-i', row['identity'],
                '-p', str(row['port'])]

    def remote(self, row, command, *, data=None, timeout=90):
        result = subprocess.run(self.ssh_args(row)+[row['user']+'@'+row['host'], command],
                                input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        if result.returncode:
            raise SSHError(result.stderr.decode(errors='replace')[-1800:], result.returncode)
        return result.stdout

    def archive(self):
        root = Path(__file__).resolve().parents[2]
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode='w:gz') as archive:
            def include(info):
                return None if '__pycache__' in info.name or '/._' in info.name else info
            archive.add(root/'tplmachine', arcname='tplmachine', filter=include)
            archive.add(root/'tclmachine', arcname='tclmachine', filter=include)
        return stream.getvalue()

    def connect(self, server_id):
        from . import source_stamp
        expected_source=source_stamp()
        if server_id not in self.records:
            raise KeyError(server_id)
        with self.guard:
            lock = self.locks.setdefault(server_id, threading.Lock())
        with lock:
            current = self.runtime.get(server_id, {})
            if current.get('process') is not None and current['process'].poll() is None:
                try:
                    health = json.load(self.opener.open(current['url']+'/api/health', timeout=3))
                    if health.get('source_stamp')==expected_source or health.get('active_job'):
                        return {'server': self.public(server_id), 'health': health,
                                'update_pending':health.get('source_stamp')!=expected_source}
                    self.close(server_id)
                except Exception:
                    self.close(server_id)
            row = self.records[server_id]
            self.runtime[server_id] = {'status': 'connecting'}
            try:
                credential = auth_info(row['identity'])
                if credential['status'] in ('key_missing', 'invalid_key', 'certificate_expired', 'invalid_certificate'):
                    raise RuntimeError('Authentication file requires replacement: '+credential['status'])
                probe = "python3 -c " + shlex.quote("import json,urllib.request; print(json.dumps(json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:8877/api/health',timeout=2))))")
                try:
                    health = json.loads(self.remote(row, probe, timeout=15))
                except SSHError as error:
                    text = str(error)
                    if error.returncode == 255 or classify_error(text) != 'connection_failed':
                        raise
                    health = None
                if (not health or health.get('api_version') != 3 or health.get('server_id') != server_id
                        or health.get('source_stamp')!=expected_source):
                    if health and health.get('active_job'):
                        raise BlockingIOError('Inspector update deferred until the active measurement completes')
                    self.remote(row, 'mkdir -p '+REMOTE_ROOT+' && tar -xzf - -C '+REMOTE_ROOT,
                                data=self.archive())
                    health = json.loads(self.remote(row, 'python3 -c '+shlex.quote(BOOT),
                                                    data=json.dumps({'id': server_id,'source_stamp':expected_source}).encode(), timeout=90))
                with socket.socket() as socket_:
                    socket_.bind(('127.0.0.1', 0))
                    local_port = socket_.getsockname()[1]
                log = (self.root/('ssh-'+server_id+'.log')).open('ab')
                self.remote(row, 'python3 -c '+shlex.quote(GATEWAY),
                            data=json.dumps({'controller': self.controller, 'action': 'prepare'}).encode())
                command = self.ssh_args(row)+['-N', '-o', 'ExitOnForwardFailure=yes',
                    '-L', f'127.0.0.1:{local_port}:127.0.0.1:{AGENT_PORT}',
                    '-R', f'127.0.0.1:{BRIDGE_PORT}:127.0.0.1:{self.bridge_local_port}',
                    row['user']+'@'+row['host']]
                url = 'http://127.0.0.1:'+str(local_port)
                with self.guard:
                    if self.closing:
                        log.close()
                        raise RuntimeError('Controller is shutting down')
                    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                    log.close()
                    self.runtime[server_id] = {'status': 'connecting', 'process': process, 'url': url, 'health': health}
                for _ in range(80):
                    if process.poll() is not None:
                        raise RuntimeError((self.root/('ssh-'+server_id+'.log')).read_text()[-1800:])
                    try:
                        health = json.load(self.opener.open(url+'/api/health', timeout=.5))
                        if health.get('server_id') != server_id:
                            raise RuntimeError('Connected Inspector server identity differs')
                        self.remote(row, 'python3 -c '+shlex.quote(GATEWAY),
                                    data=json.dumps({'controller': self.controller, 'action': 'record'}).encode())
                        self.runtime[server_id].update(status='connected', health=health)
                        return {'server': self.public(server_id), 'health': health}
                    except (OSError, ValueError):
                        time.sleep(.1)
                raise RuntimeError('SSH forwarding did not become ready')
            except Exception as error:
                self.close(server_id)
                self.runtime[server_id] = {'status': 'error', 'error': str(error)[-1800:],
                                          'error_code': classify_error(str(error))}
                raise

    def endpoint(self, server_id):
        current = self.runtime.get(server_id, {})
        process = current.get('process')
        if current.get('status') == 'connected' and process is not None and process.poll() is None:
            return current['url']
        self.connect(server_id)
        return self.runtime[server_id]['url']

    def close(self, server_id):
        process = self.runtime.get(server_id, {}).get('process')
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def close_all(self):
        with self.guard:
            self.closing = True
            servers = list(self.runtime)
        for server_id in servers:
            self.close(server_id)
