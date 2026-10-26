#!/usr/bin/env python3
"""Build/export/guard complete-operator grouped cuBLAS comparisons."""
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
parser.add_argument('--phase',choices=['export','build','smoke','run','correctness','memcheck','racecheck'],default='run')
parser.add_argument('--case',choices=['sphere','ellipsoid'],default='sphere')
parser.add_argument('--allow-contended-correctness',action='store_true')
parser.add_argument('--tag',default='')
parser.add_argument('--rank-cap',type=int,default=32)
args=parser.parse_args()
if args.tag and not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag): raise SystemExit('invalid tag')
suffix='-'+args.tag if args.tag else ''
if args.allow_contended_correctness and args.phase not in ['smoke','correctness','memcheck','racecheck']:raise SystemExit('contention is correctness-only')
env=dict(os.environ,TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP),RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
binary=TMP/'b7-b2-lazy';data=TMP/f'b7-b2-{args.case}.bin'
exporter=TMP/'b7-review-target/release/examples/cuda2_b7_b2_export'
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

manifest={'schema':'sonium.cuda2-bem.b7-b2-lazy-run/v1','phase':args.phase,'case':args.case,'rank_cap':args.rank_cap,
 'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
 'included_onchip_sha256':sha(HERE/'b7-b2-onchip.cu'),'probe_sha256':sha(HERE/'b7-b2-lazy.cu'),'contract_sha256':sha(HERE/'b7-b2-lazy-contract.md'),'runner_sha256':sha(Path(__file__)),
 'export_source_sha256':sha(ROOT/'crates/sonium-bem/examples/cuda2_b7_b2_export.rs'),
 'production_custom_kernel_sha256':sha(ROOT/'crates/sonium-compute/src/cuda/kernels/hmatrix_batched.cu'),
 'environment':{k:env[k] for k in ['TMPDIR','TMP','TEMP','RAYON_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},'measurement_role':'controlled_timing_candidate' if args.phase=='run' else 'correctness_or_setup_diagnostic','nvcc':subprocess.check_output(['nvcc','--version'],text=True).strip(),'dtype':'c64','fast_math':'nvcc -O3; no --use_fast_math; default FMA contraction','observations':[]}
stem=f'b7-b2-lazy-{args.phase}-{args.case}{suffix}'
path=HERE/f'{stem}-manifest.json';outpath=HERE/f'{stem}.stdout.log';errpath=HERE/f'{stem}.stderr.log'
if path.exists():
 history=HERE/f'{stem}-attempts.json';attempts=json.loads(history.read_text()) if history.exists() else [];attempts.append(json.loads(path.read_text()));history.write_text(json.dumps(attempts,indent=2)+'\n')
if args.phase=='export':command=['taskset','-c','40',str(exporter),'3' if args.case=='sphere' else '2',args.case,str(data)];manifest['exporter_binary_sha256']=sha(exporter)
elif args.phase=='build':command=['nvcc','-std=c++17','-O3','-arch=sm_120','-Xptxas=-v','-I',str(ROOT/'crates/sonium-compute/src/cuda/kernels'),str(HERE/'b7-b2-lazy.cu'),'-lcublas','-o',str(binary)]
else:
 manifest.update(binary_sha256=sha(binary),operand_sha256=sha(data),operand_path=str(data))
 command=['taskset','-c','40',str(binary),str(data),'run' if args.phase in ['run','correctness'] else 'smoke',str(args.rank_cap)]
 if args.phase in ['memcheck','racecheck']:command=['compute-sanitizer','--tool',args.phase,'--error-exitcode','99']+command
manifest['command']=command
if args.phase not in ['export','build']:
 manifest['linked_libraries']=subprocess.check_output(['ldd',str(binary)],text=True).strip()
 manifest['hardware']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as cpu,(Path.home()/'tmp/sonium-cuda2-gpu.lock').open('a+') as gpu:
 fcntl.flock(cpu,fcntl.LOCK_EX)
 native=args.phase not in ['export','build']
 if native:
  fcntl.flock(gpu,fcntl.LOCK_EX);before=processes();util=int(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip());manifest.update(external_before=before,utilization_before=util)
  if (before or util>5) and not args.allow_contended_correctness:
   manifest.update(state='deferred');path.write_text(json.dumps(manifest,indent=2)+'\n');raise SystemExit(75)
 start=time.monotonic()
 with outpath.open('w') as out,errpath.open('w') as err:
  child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err);manifest.update(state='running',pid=child.pid,started_utc=datetime.now(timezone.utc).isoformat());path.write_text(json.dumps(manifest,indent=2)+'\n')
  while child.poll() is None:
   if native:
    other=[line for line in processes() if not owned_process(int(line.split(',')[0]),child.pid)]
    if other:manifest['observations'].append({'seconds':time.monotonic()-start,'external':other})
   time.sleep(.5)
  manifest.update(state='terminal',finished_utc=datetime.now(timezone.utc).isoformat(),exit_code=child.returncode,elapsed_seconds=time.monotonic()-start,
                  controlled=not manifest['observations'] and not manifest.get('external_before') and manifest.get('utilization_before',0)<=5)
if manifest['exit_code']==0 and args.phase in ['smoke','run','correctness','export']:
 payload=json.loads(outpath.read_text());payload.update(layout_extent=1280,storage_pitch=1280,output_padding_reset='outside all action timers',certificate_D2H='outside all action timers');artifact=HERE/f'{stem}-raw.json';artifact.write_text(json.dumps(payload,indent=2)+'\n');manifest.update(artifact=artifact.name,artifact_sha256=sha(artifact))
if manifest['exit_code']==0 and args.phase=='build':manifest['binary_sha256']=sha(binary)
if manifest['exit_code']==0 and args.phase=='export':manifest.update(operand_sha256=sha(data),operand_path=str(data))
manifest.update(stdout_sha256=sha(outpath),stderr_sha256=sha(errpath))
path.write_text(json.dumps(manifest,indent=2)+'\n');print(args.phase,args.case,manifest['exit_code'],manifest['elapsed_seconds'],'controlled',manifest['controlled'],flush=True)
raise SystemExit(manifest['exit_code'])
