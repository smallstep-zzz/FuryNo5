#!/usr/bin/env python3
"""Quiescent data relocation with checksum-verified cross-device copy and aliases."""
import argparse,json,os,shutil,subprocess,time,hashlib,stat,concurrent.futures as cf
from pathlib import Path


def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,path)


def tree_signature(root):
 root=Path(root);h=hashlib.sha256();groups={};links={}
 for p in [root,*sorted(root.rglob('*'))]:
  s=p.lstat();item=[str(p.relative_to(root)),stat.S_IMODE(s.st_mode),s.st_uid,s.st_gid,s.st_mtime_ns]
  if p.is_symlink():item+=['link',os.readlink(p)]
  elif p.is_file():
   digest=hashlib.sha256()
   with p.open('rb') as stream:
    for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
   key=(s.st_dev,s.st_ino);groups.setdefault(key,len(groups));item+=['file',s.st_size,digest.hexdigest(),groups[key]]
  elif p.is_dir():item+=['directory']
  else:raise RuntimeError('Refuse special file in data tree: '+str(p))
  h.update(json.dumps(item).encode()+b'\n')
 return h.hexdigest()

def move_tree(source,target,force_copy=False):
 source=Path(source);target=Path(target)
 if source.is_symlink():
  if source.resolve()==target.resolve():return {'source':str(source),'target':str(target),'status':'already_linked'}
  raise RuntimeError('Unexpected existing source alias: '+str(source))
 if not source.is_dir():raise RuntimeError('Source is not a directory: '+str(source))
 if target.exists() or target.is_symlink():raise RuntimeError('Refuse destination merge: '+str(target))
 if target.resolve().is_relative_to(source.resolve()):raise RuntimeError('Destination lies inside source')
 target.parent.mkdir(parents=True,exist_ok=True)
 old=source.stat();same=old.st_dev==target.parent.stat().st_dev and not force_copy
 if same:
  os.rename(source,target)
  try:source.symlink_to(target,target_is_directory=True)
  except BaseException:os.rename(target,source);raise
  assert target.stat().st_ino==old.st_ino
 else:
  staging=target.with_name(target.name+'.copying');backup=source.with_name(source.name+'.relocation-backup')
  if staging.exists() or backup.exists():raise RuntimeError('Prior interrupted migration needs inspection')
  staging.mkdir()
  subprocess.run(['cp','-a',str(source)+'/.',str(staging)+'/'],check=True)
  if tree_signature(source)!=tree_signature(staging):raise RuntimeError('Full checksum/metadata/hardlink verification differs; original preserved')
  os.rename(staging,target);os.rename(source,backup)
  try:source.symlink_to(target,target_is_directory=True)
  except BaseException:os.rename(backup,source);raise
  # Original deletion is permitted only after full checksum/metadata verification.
  shutil.rmtree(backup)
 assert source.resolve()==target.resolve()
 return {'source':str(source),'target':str(target),'same_filesystem':same,'verification':'directory inode preserved' if same else 'full-file SHA256, metadata and hardlink groups','status':'moved_with_compatibility_alias'}


def protected(path):
 return any(part in ('reports','report','source','source_snapshots','snapshots','predictors','checkpoints','reproduction') or part.startswith('source-v') or part=='report-source' for part in Path(path).parts)


def data_plan(project,destination):
 roots=[(Path(project)/'data','project-data'),(Path('/root/.cache/tplmachine-collections'),'collections')];plan=[]
 for root,label in roots:
  if not root.exists():continue
  for folder,dirs,files in os.walk(root,followlinks=False):
   base=Path(folder);dirs[:]=[n for n in dirs if not (base/n).is_symlink() and not protected(base/n)]
   if protected(base):dirs[:]=[];continue
   if base.name in ('tensors','compiler_cache','replay'):
    identity=hashlib.sha256(str(base.parent.resolve()).encode()).hexdigest()[:16]
    plan.append((base,Path(destination)/base.name/identity,'directory'));dirs[:]=[];continue
   if base.name=='full_model':
    for name in ('fixture.pt',):
     p=base/name
     if p.is_file() and not p.is_symlink() and p.stat().st_size>=1024**2:
      plan.append((base,Path(destination)/'training-fixtures'/label/base.relative_to(root),'fixture_folder'))
 return plan


def move_fixture_folder(source,target):
 source=Path(source);target=Path(target);staging=target.with_name(target.name+'.copying')
 if target.exists() or staging.exists():raise RuntimeError('Refuse fixture-folder merge')
 target.parent.mkdir(parents=True,exist_ok=True);staging.mkdir()
 subprocess.run(['cp','-a',str(source)+'/.',str(staging)+'/'],check=True)
 if tree_signature(source)!=tree_signature(staging):raise RuntimeError('Folder checksum differs; original preserved')
 # Reports, exported snapshots and all model states remain in the original folder.
 for p in staging.iterdir():
  if p.name=='fixture.pt':continue
  if p.is_dir() and not p.is_symlink():shutil.rmtree(p)
  else:p.unlink()
 os.rename(staging,target);(source/'fixture.pt').unlink();(source/'fixture.pt').symlink_to(target/'fixture.pt')
 return {'source':str(source),'target':str(target),'status':'folder_copied_and_verified_only_training_input_relocated','retained':'all reports/source/snapshots/model states'}


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='/root/TPLMachine');p.add_argument('--destination',default='/root/.cache/TCLMachine');p.add_argument('--apply',action='store_true');a=p.parse_args();project=Path(a.project);destination=Path(a.destination)
 plan=data_plan(project,destination)
 if not a.apply:print(json.dumps({'data_only':True,'plan':[(str(s),str(t),kind) for s,t,kind in plan]},indent=2));return 0
 destination.mkdir(parents=True,exist_ok=True);destination.chmod(0o700);os.chdir(project)
 receipt=project/'reports/storage_relocation.json'
 if receipt.exists():receipt=project/'reports'/('storage_relocation_'+str(time.time_ns())+'.json')
 state={'started':time.time(),'status':'running','scope':'training tensors, compiler/replay caches and large input fixtures ONLY','moves':[],'reports_sources_snapshots_preserved':True};write(receipt,state)
 for root in (project/'data',Path('/root/.cache/tplmachine-collections')):
  for running in root.rglob('running.json'):
   if (running.parent/'result.json').exists():continue
   try:d=json.loads(running.read_text())
   except (ValueError,OSError):continue
   pid=d.get('supervisor_pid');proc=Path(f'/proc/{pid}/stat') if pid else None
   if proc and proc.exists() and (not d.get('proc_start') or proc.read_text().split()[21]==str(d['proc_start'])):raise RuntimeError('Owned job still active: '+str(running.parent))
 # Preserve compact pinned-model recipes independently of disposable data.
 recipes=project/'reproduction';kept=[]
 for root,label in ((project/'data','project-data'),(Path('/root/.cache/tplmachine-collections'),'collections')):
  for folder,dirs,files in os.walk(root,followlinks=False):
   base=Path(folder);dirs[:]=[n for n in dirs if not (base/n).is_symlink() and n not in ('tensors','compiler_cache','source_snapshots') and not n.startswith('source-v')]
   for name in files:
    if name not in ('collection_manifest.json','measurement_policy.json','source_evidence.json','source_manifest.json','provenance.json','authorization.json'):continue
    path=base/name
    if path.stat().st_size>2*1024**2:continue
    out=recipes/label/path.relative_to(root);out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,out);kept.append(str(out))
 state['retained_recipes']=kept;write(receipt,state)
 def execute(item):
  source,target,kind=item
  if protected(source):raise RuntimeError('Protected report/source/snapshot path in plan')
  return move_tree(source,target) if kind=='directory' else move_fixture_folder(source,target)
 with cf.ThreadPoolExecutor(max_workers=4) as pool:
  for future in cf.as_completed([pool.submit(execute,item) for item in plan]):
   state['moves'].append(future.result());write(receipt,state)
 state.update(status='completed_paused',finished=time.time(),numeric_and_proof_files_not_rewritten=True);write(receipt,state)
 print(json.dumps({'status':state['status'],'data_moves':len(state['moves']),'receipt':str(receipt),'retained_recipe_files':len(kept)}));return 0

if __name__=='__main__':raise SystemExit(main())
