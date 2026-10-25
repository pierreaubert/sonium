#!/usr/bin/env python3
"""Build/guard the standalone B1 derivative and chart-pipeline experiment."""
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
TMP=Path.home()/'tmp/cuda2-bem'
parser=argparse.ArgumentParser()
parser.add_argument('--phase',choices=['build','smoke','run','memcheck','racecheck'],default='run')
parser.add_argument('--allow-contended-correctness',action='store_true')
args=parser.parse_args()
if args.allow_contended_correctness and args.phase not in ['smoke','memcheck','racecheck']:
    raise SystemExit('contention is permitted only for correctness/sanitizer phases')
env=dict(os.environ,TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
binary=TMP/'b7-b1-probe'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def processes():
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
    return [line.strip() for line in text.splitlines() if line.strip()]
manifest={'schema':'sonium.cuda2-bem.b7-b1-run/v1','phase':args.phase,
          'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'production_kernel_sha256':sha(ROOT/'crates/sonium-compute/src/cuda/kernels/bem_kernels.cu'),
          'probe_source_sha256':sha(HERE/'b7-b1-probe.cu'),'generator_sha256':sha(HERE/'b7-b1-generate.py'),'runner_sha256':sha(Path(__file__)),
          'contract_sha256':sha(HERE/'b7-b1-contract.md'),'environment':{k:env[k] for k in ['TMPDIR','TMP','TEMP','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},
          'hardware':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
          'observations':[]}
path=HERE/f'b7-b1-{args.phase}-manifest.json'
if path.exists():
    old=json.loads(path.read_text())
    history=HERE/f'b7-b1-{args.phase}-attempts.json'
    attempts=json.loads(history.read_text()) if history.exists() else []
    attempts.append(old)
    history.write_text(json.dumps(attempts,indent=2)+'\n')
log=HERE/f'b7-b1-{args.phase}.stderr.log'
output=HERE/f'b7-b1-{args.phase}.stdout.log'
if args.phase=='build':
    subprocess.run(['python3',str(HERE/'b7-b1-generate.py')],cwd=ROOT,env=env,check=True)
    command=['nvcc','-std=c++17','-O3','-arch=sm_120','-Xptxas=-v','-I',str(ROOT/'crates/sonium-compute/src/cuda/kernels'),'-I',str(TMP),str(HERE/'b7-b1-probe.cu'),'-o',str(binary)]
else:
    manifest['binary_sha256']=sha(binary)
    command=['taskset','-c','40',str(binary)]+([] if args.phase=='run' else ['smoke'])
    if args.phase in ['memcheck','racecheck']:
        command=['compute-sanitizer','--tool',args.phase,'--error-exitcode','99']+command
manifest['command']=command
with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as cpu, (Path.home()/'tmp/sonium-cuda2-gpu.lock').open('a+') as gpu:
    fcntl.flock(cpu,fcntl.LOCK_EX)
    if args.phase!='build':
        fcntl.flock(gpu,fcntl.LOCK_EX)
        before=processes()
        util=int(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip())
        manifest.update(external_before=before,utilization_before=util)
        if (before or util>5) and not args.allow_contended_correctness:
            manifest.update(state='deferred',external_before=before,utilization_before=util)
            path.write_text(json.dumps(manifest,indent=2)+'\n')
            raise SystemExit(75)
    start=time.monotonic()
    with output.open('w') as out,log.open('w') as err:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err)
        manifest.update(pid=child.pid,state='running')
        path.write_text(json.dumps(manifest,indent=2)+'\n')
        while child.poll() is None:
            if args.phase!='build':
                # Sanitizer may own a different inferior PID. Keep those exact
                # executable contexts as owned, and retain any other context.
                other=[line for line in processes() if not line.endswith(str(binary)) and int(line.split(',')[0])!=child.pid]
                if other:manifest['observations'].append({'seconds':time.monotonic()-start,'external':other})
            time.sleep(.5)
        manifest.update(state='terminal',exit_code=child.returncode,elapsed_seconds=time.monotonic()-start,
                        controlled=not manifest['observations'] and not manifest.get('external_before') and manifest.get('utilization_before',0)<=5)
if args.phase in ['run','smoke'] and manifest['exit_code']==0:
    data=json.loads(output.read_text())
    result=HERE/f'b7-b1-{args.phase}-raw.json'
    result.write_text(json.dumps(data,indent=2)+'\n')
    manifest.update(raw_artifact=result.name,raw_sha256=sha(result))
if args.phase=='build' and manifest['exit_code']==0:manifest['binary_sha256']=sha(binary)
manifest.update(stdout_sha256=sha(output),stderr_sha256=sha(log))
path.write_text(json.dumps(manifest,indent=2)+'\n')
print(args.phase,manifest['exit_code'],manifest['elapsed_seconds'],'controlled',manifest['controlled'],flush=True)
raise SystemExit(manifest['exit_code'])
