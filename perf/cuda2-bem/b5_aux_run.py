#!/usr/bin/env python3
"""Run bounded auxiliary B5 correctness/physical prototypes with exact provenance."""
import fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[2];out=root/'perf/cuda2-bem';tmp=Path.home()/'tmp/cuda2-bem'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
cases=[('physical-sources','cuda2_b5_physical_sources',[],True),('recycle-policy','cuda2_b5_recycle_policy',['1'],False)]
manifest={'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'attempts':[]}
for name,example,args,gpu in cases:
 binary=tmp/'b5-target/release/examples'/example;source=root/'crates/sonium-bem/examples'/f'{example}.rs'
 command=['taskset','-c','48-49',str(binary),*args];env=dict(os.environ,TMPDIR=str(tmp),TMP=str(tmp),TEMP=str(tmp),RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',SONIUM_REQUIRE_CUDA='1')
 monitor=[];artifact=out/f'b5-{name}.json';log=out/'logs'/f'b5-{name}.log'
 with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as cpu:
  fcntl.flock(cpu,fcntl.LOCK_EX)
  with (Path.home()/'tmp/sonium-cuda2-gpu.lock').open('a+') as lock:
   if gpu:fcntl.flock(lock,fcntl.LOCK_EX)
   start=time.monotonic()
   with artifact.open('w') as stdout,log.open('w') as stderr:
    process=subprocess.Popen(command,cwd=root,env=env,stdout=stdout,stderr=stderr)
    while process.poll() is None:
     if gpu:monitor.append(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip())
     if time.monotonic()-start>300:process.kill();break
     time.sleep(1)
    rc=process.wait()
 manifest['attempts'].append({'case':name,'command':command,'exit_code':rc,'elapsed_seconds':time.monotonic()-start,'binary_sha256':sha(binary),'source_sha256':sha(source),'artifact':artifact.name,'artifact_sha256':sha(artifact),'gpu_monitor':monitor,
  'timing_scope':'single bounded physical/correctness diagnostic only; no performance promotion'})
 (out/'b5-aux-runs.json').write_text(json.dumps(manifest,indent=2)+'\n');print(name,rc,flush=True)
 if rc:raise SystemExit(rc)
