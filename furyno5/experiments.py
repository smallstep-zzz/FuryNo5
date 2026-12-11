"""Local, transactional experiment reuse and automatic scoped calibration.

No compiler, NPU, network or LLM calls. Executors supply actual evidence.
"""
import json
import os
from pathlib import Path
import socket
import sqlite3
import time
from .io import InputError,digest,write_json


def measurement_contract(value):
    required={'backend','compiler_version','measurement_scope','unit','clock_domain',
              'completion_confirmed','end_bound','phase','context_length','cache_state',
              'profiling_enabled','cluster'}
    if not isinstance(value,dict) or set(value)!=required:
        raise InputError('measurement requires explicit backend/time/completion/workload fields')
    if value['backend'] not in ('torch_runnable','furiosa_opt_native'):
        raise InputError('unknown measurement backend')
    for key in ('compiler_version','measurement_scope','clock_domain','cache_state'):
        if not isinstance(value[key],str) or not value[key] or len(value[key])>256:
            raise InputError('invalid measurement '+key)
    if (value['unit'] not in ('ns','cycles') or value['end_bound'] not in ('exact','upper_bound')
            or value['phase'] not in ('feature','prefill','decode','inference','transfer','load')
            or type(value['context_length']) is not int or value['context_length']<0
            or any(type(value[k]) is not bool for k in ('completion_confirmed','profiling_enabled'))
            or value['cluster'] is not None and not isinstance(value['cluster'],str)):
        raise InputError('invalid measurement semantics')
    if value['unit']=='cycles' and (not value['cluster'] or value['clock_domain']=='host_monotonic'):
        raise InputError('cycle labels require cluster and explicit device clock domain')
    return dict(value)


class ExperimentStore:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS trials (key TEXT PRIMARY KEY, scope TEXT, candidate TEXT, '
                       'status TEXT, host TEXT, pid INTEGER, updated REAL, result TEXT, measurement TEXT, calibration TEXT)')

    def connect(self):
        return sqlite3.connect(self.path,timeout=30)

    def claim(self,scope,candidate,*,retry_failed=False):
        key=digest({'scope':scope,'candidate':candidate})
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT status,host,pid FROM trials WHERE key=?',(key,)).fetchone()
            if old:
                status,host,pid=old
                if status=='running':
                    if host!=socket.gethostname():return None
                    try:os.kill(pid,0);return None
                    except ProcessLookupError:pass
                    except PermissionError:return None
                elif status!='stale' and (status!='failed' or not retry_failed):return None
            db.execute('INSERT OR REPLACE INTO trials VALUES (?,?,?,?,?,?,?,?,?,?)',
                (key,json.dumps(scope,sort_keys=True),json.dumps(candidate,sort_keys=True),'running',
                 socket.gethostname(),os.getpid(),time.time(),None,None,None))
        return key

    def finish(self,key,status,result,*,measurement=None,calibration=None):
        if status not in ('measured','failed'):raise InputError('invalid experiment status')
        if measurement is not None:measurement=measurement_contract(measurement)
        if calibration is not None and (status!='measured' or measurement is None):
            raise InputError('calibration requires measured result and explicit semantics')
        payload=json.dumps(result,allow_nan=False)
        if len(payload)>16*1024**2:raise InputError('experiment summary exceeds 16 MiB')
        with self.connect() as db:
            changed=db.execute('UPDATE trials SET status=?,updated=?,result=?,measurement=?,calibration=? '
                'WHERE key=? AND status=? AND host=? AND pid=?',
                (status,time.time(),payload,json.dumps(measurement),json.dumps(calibration),key,
                 'running',socket.gethostname(),os.getpid())).rowcount
            if changed!=1:raise InputError('experiment not claimed by this executor')

    def lookup(self,scope,candidate):
        key=digest({'scope':scope,'candidate':candidate})
        with self.connect() as db:
            row=db.execute('SELECT status,result FROM trials WHERE key=?',(key,)).fetchone()
        return None if row is None else {'status':row[0],'result':json.loads(row[1]) if row[1] else None}

    def invalidate(self,scope,candidate):
        """Missing/modified evidence permits a fresh test, never cache approval."""
        key=digest({'scope':scope,'candidate':candidate})
        with self.connect() as db:
            db.execute('UPDATE trials SET status=?,updated=? WHERE key=? AND status=?',
                       ('stale',time.time(),key,'measured'))

    def checkpoint(self,key,payload):
        with self.connect() as db:
            changed=db.execute('UPDATE trials SET result=?,updated=? WHERE key=? AND status=? AND host=? AND pid=?',
                (json.dumps(payload,allow_nan=False),time.time(),key,'running',socket.gethostname(),os.getpid())).rowcount
            if changed!=1:raise InputError('checkpoint requires owned running experiment')

    def train_ready(self,output):
        """Fit only enough independent, exact-label records. Never activate a model."""
        from .calibration import environment_key,fit
        partitions={};excluded=0
        with self.connect() as db:
            rows=db.execute('SELECT measurement,calibration FROM trials WHERE status=?',('measured',)).fetchall()
        for semantics,record in rows:
            semantics,record=json.loads(semantics),json.loads(record)
            if record is None or semantics is None:excluded+=1;continue
            contract=measurement_contract(semantics)
            if not contract['completion_confirmed'] or contract['end_bound']!='exact' or record.get('source')!='hardware':
                excluded+=1;continue
            record=dict(record,environment=dict(record['environment']))
            record['environment']['scope']=digest({'original_scope':record['environment']['scope'],
                                                 'measurement':contract})
            partitions.setdefault(environment_key(record),[]).append(record)
        results=[]
        for key,records in partitions.items():
            groups=len({r['group'] for r in records})
            if groups<30:
                results.append({'scope':key,'status':'collecting','independent_groups':groups,'minimum':30});continue
            try:model=fit(records)
            except InputError as exc:
                results.append({'scope':key,'status':'rejected','reason':str(exc)});continue
            path=Path(output)/(key+'-'+model['data_hash']+'.json');write_json(path,model)
            results.append({'scope':key,'status':'fitted','path':str(path),
                            'recommended':model['recommended'],'heldout':model['heldout']})
        return {'schema':'tplmachine.training-feedback.v1','partitions':results,
                'excluded_records':excluded,'automatic_activation':False,
                'reason_if_empty':'no eligible exact measured labels with an analytical prediction' if not partitions else None}
