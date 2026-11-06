"""Use the supplied Catalog API unchanged; SQL stores research and local evidence separately."""
import importlib,sys,json,sqlite3,time
from pathlib import Path
from ..io import digest,InputError


def catalog(pack):
 pack=Path(pack).resolve();sys.path.insert(0,str(pack));module=importlib.import_module('tpl_catalog')
 if Path(module.__file__).resolve()!=pack/'tpl_catalog.py':raise InputError('Different Catalog already imported')
 return module.Catalog(pack)


def connect(root):
 root=Path(root);root.mkdir(parents=True,exist_ok=True);db=sqlite3.connect(root/'catalog_results.sqlite');db.execute('PRAGMA journal_mode=WAL')
 db.executescript('''CREATE TABLE IF NOT EXISTS imports(pack_hash TEXT PRIMARY KEY,hashes TEXT,summary TEXT);
 CREATE TABLE IF NOT EXISTS research(pack_hash TEXT,kind TEXT,id TEXT,payload TEXT,state TEXT,PRIMARY KEY(pack_hash,kind,id));
 CREATE TABLE IF NOT EXISTS seeds(pack_hash TEXT,id TEXT,candidate_id TEXT,parameters TEXT,state TEXT,reason TEXT,PRIMARY KEY(pack_hash,id));
 CREATE TABLE IF NOT EXISTS rules(id TEXT PRIMARY KEY,scenario TEXT,backend TEXT,source_hash TEXT,evidence TEXT);
 CREATE TABLE IF NOT EXISTS local_results(id TEXT,query_id TEXT,protocol TEXT,environment_hash TEXT,binding TEXT,status TEXT,duration_ns REAL,path TEXT,PRIMARY KEY(id,protocol,environment_hash,binding));
 CREATE TABLE IF NOT EXISTS repairs(parent_id TEXT,child_id TEXT,rule TEXT,result TEXT,PRIMARY KEY(parent_id,child_id,rule));''')
 return db


def import_catalog(c,root):
 db=connect(root);hashes=c.input_hashes();identity=digest(hashes);summary=c.summary()
 with db:
  db.execute('INSERT OR IGNORE INTO imports VALUES(?,?,?)',(identity,json.dumps(hashes),json.dumps(summary)))
  for kind in ('candidate','scenario','source'):
   offset=0
   while True:
    page=c.find(kind,limit=20,offset=offset)
    for short in page['items']:
     row=c.get(short['id'],detail=True)
     db.execute('INSERT OR IGNORE INTO research VALUES(?,?,?,?,?)',(identity,kind,row['id'],json.dumps(row),'research_only_not_runtime_validation'))
    if page['next_offset'] is None:break
    offset=page['next_offset']
  for family in ('F01','F02'):
   for seed in c.iter_seeds(family):
    if not seed['do_not_train_as_local_y'] or seed['local_rngd_validated']:raise InputError('Upstream seed safety flags changed')
    db.execute('INSERT OR IGNORE INTO seeds VALUES(?,?,?,?,?,?)',(identity,seed['seed_id'],family,json.dumps(seed['parameters']),'pending','native generation/ABI not validated; no local negative or timing label'))
 counts={table:db.execute('SELECT count(*) FROM '+table).fetchone()[0] for table in ('research','seeds','local_results')};db.close()
 return {'pack_hash':identity,'counts':counts,'validation':summary,'upstream_Y_imported':False}


def ingest(root,records):
 from ..evidence import admit
 db=connect(root);accepted=0
 with db:
  for r in records:
   good=r.get('status')=='measured' and admit(r,r.get('expected_environment',{}))['accepted']
   if good:accepted+=1
   db.execute('INSERT OR IGNORE INTO local_results VALUES(?,?,?,?,?,?,?,?)',(r['candidate_id'],r['query_id'],r.get('measurement_protocol_version','unknown'),digest(r.get('observed_environment',{})),r.get('input_binding_sha256','unknown'),r.get('status','failed'),r['duration_ns'] if good else None,r.get('source_path','unknown')))
 db.close();return accepted
