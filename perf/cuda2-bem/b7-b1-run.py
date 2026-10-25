#!/usr/bin/env python3
"""Build/guard the standalone B1 derivative and chart-pipeline experiment."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TMP=Path.home()/'tmp/cuda2-bem'
parser=argparse.ArgumentParser()
parser.add_argument('--phase',choices=['build','smoke','run','correctness','memcheck','racecheck'],default='run')
parser.add_argument('--allow-contended-correctness',action='store_true')
parser.add_argument('--tag',default='')
args=parser.parse_args()
if args.tag and not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag): raise SystemExit('invalid tag')
suffix='-'+args.tag if args.tag else ''
if args.allow_contended_correctness and args.phase not in ['smoke','correctness','memcheck','racecheck']:
    raise SystemExit('contention is permitted only for correctness/sanitizer phases')
env=dict(os.environ,TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
binary=TMP/'b7-b1-probe'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def processes():
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
    return [line.strip() for line in text.splitlines() if line.strip()]
def owned_process(pid, root):
    # Follow actual parents instead of trusting an executable path: another
    # unrelated invocation of this same probe is still a competing context.
    seen=set()
    while pid and pid not in seen:
        if pid == root: return True
        seen.add(pid)
        try:
            status=(Path('/proc')/str(pid)/'status').read_text()
            pid=int(next(line.split()[1] for line in status.splitlines() if line.startswith('PPid:')))
        except (OSError,StopIteration,ValueError): return False
    return False

manifest={'schema':'sonium.cuda2-bem.b7-b1-run/v1','phase':args.phase,
          'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'production_kernel_sha256':sha(ROOT/'crates/sonium-compute/src/cuda/kernels/bem_kernels.cu'),
          'probe_source_sha256':sha(HERE/'b7-b1-probe.cu'),'generator_sha256':sha(HERE/'b7-b1-generate.py'),'runner_sha256':sha(Path(__file__)),
          'contract_sha256':sha(HERE/'b7-b1-contract.md'),'environment':{k:env[k] for k in ['TMPDIR','TMP','TEMP','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},
          'hardware':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
          'measurement_role':'controlled_timing_candidate' if args.phase=='run' else 'correctness_or_setup_diagnostic','nvcc':subprocess.check_output(['nvcc','--version'],text=True).strip(),'dtype':'c64','fast_math':'nvcc -O3; no --use_fast_math; default FMA contraction','observations':[]}
path=HERE/f'b7-b1-{args.phase}{suffix}-manifest.json'
if path.exists():
    old=json.loads(path.read_text())
    history=HERE/f'b7-b1-{args.phase}{suffix}-attempts.json'
    attempts=json.loads(history.read_text()) if history.exists() else []
    attempts.append(old)
    history.write_text(json.dumps(attempts,indent=2)+'\n')
log=HERE/f'b7-b1-{args.phase}{suffix}.stderr.log'
output=HERE/f'b7-b1-{args.phase}{suffix}.stdout.log'
if args.phase=='build':
    subprocess.run(['python3',str(HERE/'b7-b1-generate.py')],cwd=ROOT,env=env,check=True)
    command=['nvcc','-std=c++17','-O3','-arch=sm_120','-Xptxas=-v','-I',str(ROOT/'crates/sonium-compute/src/cuda/kernels'),'-I',str(TMP),str(HERE/'b7-b1-probe.cu'),'-o',str(binary)]
else:
    manifest['binary_sha256']=sha(binary)
    command=['taskset','-c','40',str(binary)]+([] if args.phase in ['run','correctness'] else ['smoke'])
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
        manifest.update(pid=child.pid,state='running',started_utc=datetime.now(timezone.utc).isoformat())
        path.write_text(json.dumps(manifest,indent=2)+'\n')
        while child.poll() is None:
            if args.phase!='build':
                # Sanitizer inferiors are identified through actual ancestry.
                other=[line for line in processes() if not owned_process(int(line.split(',')[0]),child.pid)]
                if other:manifest['observations'].append({'seconds':time.monotonic()-start,'external':other})
            time.sleep(.5)
        manifest.update(state='terminal',finished_utc=datetime.now(timezone.utc).isoformat(),exit_code=child.returncode,elapsed_seconds=time.monotonic()-start,
                        controlled=not manifest['observations'] and not manifest.get('external_before') and manifest.get('utilization_before',0)<=5)
if args.phase in ['run','smoke','correctness'] and manifest['exit_code']==0:
    data=json.loads(output.read_text())
    result=HERE/f'b7-b1-{args.phase}{suffix}-raw.json'
    result.write_text(json.dumps(data,indent=2)+'\n')
    manifest.update(raw_artifact=result.name,raw_sha256=sha(result))
if args.phase=='build' and manifest['exit_code']==0:manifest['binary_sha256']=sha(binary)
manifest.update(stdout_sha256=sha(output),stderr_sha256=sha(log))
path.write_text(json.dumps(manifest,indent=2)+'\n')
print(args.phase,manifest['exit_code'],manifest['elapsed_seconds'],'controlled',manifest['controlled'],flush=True)
raise SystemExit(manifest['exit_code'])
