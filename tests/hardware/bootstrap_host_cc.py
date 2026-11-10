"""Download/unpack official host build tools privately; install nothing system-wide."""
import hashlib,json,os,pathlib,subprocess,sys
root=pathlib.Path('/root/.cache/TCLMachine/build-tools/host-cc-20261111')
archives=root/'archives';prefix=root/'sysroot';binpath=root/'bin'
for p in (archives,prefix,binpath):p.mkdir(parents=True,exist_ok=True)
packages=['gcc-11','cpp-11','libgcc-11-dev','binutils-x86-64-linux-gnu','libc6-dev','linux-libc-dev','libbinutils','libctf-nobfd0','libctf0']
subprocess.run(['apt-get','download',*packages],cwd=archives,check=True)
receipts=[]
for deb in sorted(archives.glob('*.deb')):
 subprocess.run(['dpkg-deb','-x',str(deb),str(prefix)],check=True)
 receipts.append({'file':deb.name,'sha256':hashlib.sha256(deb.read_bytes()).hexdigest(),'bytes':deb.stat().st_size})
for dest in (prefix/'lib/x86_64-linux-gnu',prefix/'usr/lib/x86_64-linux-gnu'):
 dest.mkdir(parents=True,exist_ok=True)
 for lib in pathlib.Path('/lib/x86_64-linux-gnu').glob('*.so*'):
  target=dest/lib.name
  if not target.exists() and not target.is_symlink():target.symlink_to(lib)
lib64=prefix/'lib64'
if not lib64.exists():lib64.symlink_to('/lib64')
for name in ('ld','as'):
 tool=binpath/name
 if not tool.exists():tool.symlink_to(prefix/('usr/bin/x86_64-linux-gnu-'+name))
compiler=prefix/'usr/bin/x86_64-linux-gnu-gcc-11'
cc=binpath/'cc'
cc.write_text('#!/bin/sh\nexport LD_LIBRARY_PATH='+str(prefix/'usr/lib/x86_64-linux-gnu')+':${LD_LIBRARY_PATH:-}\nexec '+str(compiler)+' --sysroot='+str(prefix)+' -B'+str(prefix/'usr/bin')+'/ -B'+str(prefix/'usr/lib/gcc/x86_64-linux-gnu/11')+'/ -B'+str(prefix/'usr/lib/x86_64-linux-gnu')+'/ "$@"\n')
cc.chmod(0o755)
env=dict(os.environ,PATH=str(binpath)+':'+str(prefix/'usr/bin')+':'+os.environ['PATH'])
c=root/'smoke.c';c.write_text('#include <stdio.h>\nint main(void){puts("isolated-host-cc-ok");return 0;}\n')
subprocess.run([str(cc),str(c),'-o',str(root/'host-smoke')],env=env,check=True)
smoke=subprocess.check_output([str(root/'host-smoke')],text=True).strip()
rust=root/'smoke.rs';rust.write_text('fn main(){println!("isolated-host-rust-ok");}\n')
subprocess.run(['/root/.cargo/bin/rustc','-C','linker='+str(cc),str(rust),'-o',str(root/'rust-smoke')],env=env,check=True)
rust_smoke=subprocess.check_output([str(root/'rust-smoke')],text=True).strip()
record={'status':'passed','root':str(root),'cc':str(cc),'path_prepend':[str(binpath),str(prefix/'usr/bin')],'packages':receipts,'c_smoke':smoke,'rust_smoke':rust_smoke,'system_install':False,'sdk_changed':False}
(root/'summary.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
