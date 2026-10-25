#!/usr/bin/env python3
"""Bounded correctness/cost study for genuine independent Arnoldi batching."""
import argparse,fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--binary',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[2];out=root/'perf/cuda2-bem';tmp=Path.home()/'tmp/cuda2-bem'
binary=a.binary.resolve() if a.binary else tmp/'b5-target/release/examples/cuda2_b5_independent_batch'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source=root/'crates/sonium-bem/examples/cuda2_b5_independent_batch.rs'
manifest={'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'binary':str(binary),'binary_sha256':sha(binary),'source_sha256':sha(source),
 'scope':'correctness and explicit cost diagnostic only; no performance promotion, including under competing GPU load','attempts':[]}
for sub,width in [(0,1),(0,4),(0,16),(0,64),(1,4),(2,4),(3,4)]:
 name=f'independent-batch-s{sub}-r{width}';artifact=out/f'b5-{name}.json';log=out/'logs'/f'b5-{name}.log'
 command=['taskset','-c','48-49',str(binary),str(sub),str(width)]
 env=dict(os.environ,TMPDIR=str(tmp),TMP=str(tmp),TEMP=str(tmp),RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',SONIUM_REQUIRE_CUDA='1')
 monitor=[]
 with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as cpu:
  fcntl.flock(cpu,fcntl.LOCK_EX)
  with (Path.home()/'tmp/sonium-cuda2-gpu.lock').open('a+') as gpu:
   fcntl.flock(gpu,fcntl.LOCK_EX);started=time.monotonic()
   with artifact.open('w') as stdout,log.open('w') as stderr:
    process=subprocess.Popen(command,cwd=root,env=env,stdout=stdout,stderr=stderr)
    while process.poll() is None:
     monitor.append(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip())
     if time.monotonic()-started>300:process.kill();break
     time.sleep(1)
    rc=process.wait()
 manifest['attempts'].append({'case':name,'command':command,'exit_code':rc,'elapsed_seconds':time.monotonic()-started,'artifact':artifact.name,'artifact_sha256':sha(artifact),
  'gpu_monitor':monitor,'eligible_for_performance_promotion':False,'reason':'single bounded diagnostic, all controller/packing/H2D/D2H included, no resident claim'})
 (out/'b5-independent-batch-runs.json').write_text(json.dumps(manifest,indent=2)+'\n');print(name,rc,flush=True)
 if rc:raise SystemExit(rc)
