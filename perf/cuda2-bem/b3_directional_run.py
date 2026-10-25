#!/usr/bin/env python3
"""Reproduce the bounded full-kernel B3 directional interpolation experiment."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
p=argparse.ArgumentParser()
p.add_argument('--binary',type=Path,default=Path.home()/'tmp/cuda2-bem/b3-target/debug/examples/cuda2_b3_directional')
p.add_argument('--side',type=int,default=16)
a=p.parse_args()
binary=a.binary.resolve()
sources=['crates/sonium-bem/examples/cuda2_b3_directional.rs','crates/sonium-bem/src/core/integration/regular.rs','crates/sonium-bem/src/core/integration/gauss.rs','crates/sonium-bem/src/core/types.rs','Cargo.lock']
if not binary.is_file() or binary.stat().st_mtime_ns<max((ROOT/s).stat().st_mtime_ns for s in sources):
    p.error('build cuda2_b3_directional before collecting evidence')
command=['taskset','-c','24-27',str(binary),str(a.side)]
tmp=str(Path.home()/'tmp/cuda2-bem')
env=dict(os.environ,TMPDIR=tmp,TMP=tmp,TEMP=tmp,RAYON_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
metadata={'command':command,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'source_sha256':{s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources},'source_diff_sha256':hashlib.sha256(subprocess.check_output(['git','diff','HEAD','--',*sources],cwd=ROOT)).hexdigest(),'environment':{k:env[k] for k in ['TMPDIR','TMP','TEMP','RAYON_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']},'cpu_lock':str(Path.home()/'tmp/sonium-cuda2-cpu.lock'),'timing_scope':'bounded CPU diagnostic; no production performance promotion'}
with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    start=time.monotonic()
    with (HERE/'b3-directional-interpolation.json').open('w') as output,(HERE/'logs/b3-directional-interpolation-run.log').open('w') as log:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=output,stderr=log,timeout=600)
    artifact=HERE/'b3-directional-interpolation.json'
    metadata.update(exit_code=result.returncode,elapsed_seconds=time.monotonic()-start,artifact=artifact.name,artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
(HERE/'b3-directional-interpolation-run.json').write_text(json.dumps(metadata,indent=2)+'\n')
raise SystemExit(result.returncode)
