#!/usr/bin/env python3
"""Run the frozen CUDA2-BEM characterization corpus; preserve every attempt."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--binary', type=Path, required=True)
parser.add_argument('--cuda', action='store_true')
parser.add_argument('--heavy', action='store_true')
parser.add_argument('--timeout', type=int, default=600)
parser.add_argument('--resume', action='store_true', help='Continue an identical binary/harness corpus without repeating recorded cases')
args = parser.parse_args()
corpus = [(s,k,'sphere',16) for s in [1,2,3] for k in [.1,1,10]]
corpus += [(2,k,g,16) for g in ['ellipsoid','separated','gap','graded','interior'] for k in [1,10]]
# A coarse high-frequency diagnostic is retained, explicitly inadmissible physics.
corpus += [(2,50,'sphere',16),(3,1,'sphere',4),(3,1,'sphere',64)]
if args.heavy:
    corpus += [(4,k,'sphere',32) for k in [.1,10,50]]
    corpus += [(5,10,'sphere',32)]
env = os.environ.copy()
env.update(TMPDIR=str(Path.home()/'tmp/cuda2-bem'), RAYON_NUM_THREADS='4', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', SONIUM_REQUIRE_CUDA='1')
Path(env['TMPDIR']).mkdir(parents=True, exist_ok=True)
metadata = {'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
    'binary':str(args.binary.resolve()),'binary_sha256':hashlib.sha256(args.binary.read_bytes()).hexdigest(),
    'harness_sha256':hashlib.sha256((ROOT/'crates/sonium-bem/examples/cuda2_bem_baseline.rs').read_bytes()).hexdigest(),
    'rustc':subprocess.check_output(['rustc','-Vv'],text=True),'cpu':subprocess.check_output(['lscpu'],text=True),
    'cuda':args.cuda,'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'environment':{k:env[k] for k in ['TMPDIR','RAYON_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},'cpu_affinity':'8-11','rows':[]}
mode = 'cuda' if args.cuda else 'cpu'
manifest_path = HERE / f'b0-{mode}-runs.json'
if args.resume and manifest_path.exists():
    previous = json.loads(manifest_path.read_text())
    for key in ['binary_sha256', 'harness_sha256', 'cuda', 'environment', 'cpu_affinity']:
        if previous[key] != metadata[key]:
            raise SystemExit(f'Resume refused: {key} differs from the recorded run')
    previous.setdefault('resumptions', []).append({
        'timestamp': metadata['timestamp'], 'coordinator_commit': metadata['commit'],
        'reason': 'Original worker process confirmed absent; preserve completed cases',
    })
    metadata = previous
completed_commands = {tuple(row['command']) for row in metadata['rows']}
with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as cpu_lock:
    fcntl.flock(cpu_lock, fcntl.LOCK_EX)
    gpu_lock = (Path.home()/'tmp/sonium-cuda2-gpu.lock').open('a+') if args.cuda else None
    if gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        utilization=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True)
        metadata['gpu_before']=utilization
        metadata['gpu_compute_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
        if metadata['gpu_compute_processes'].strip():
            raise SystemExit('GPU has unrelated compute processes; postpone characterization')
    for s,k,g,leaf in corpus:
        name=f'b0-{mode}-{g}-s{s}-kd{k:g}-leaf{leaf}'
        command=['taskset','-c','8-11',str(args.binary.resolve()),str(s),str(k),g,str(leaf)]
        if args.cuda: command.append('cuda')
        if s>=5: command.append('compressed')
        if tuple(command) in completed_commands:
            continue
        start=time.monotonic()
        try:
            result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=args.timeout)
            (HERE/f'{name}.stderr.log').write_text(result.stderr)
            (HERE/f'{name}.stdout.log').write_text(result.stdout)
            row={'command':command,'elapsed_seconds':time.monotonic()-start,'exit_code':result.returncode}
            if result.returncode==0:
                try:
                    data=json.loads(result.stdout)
                    (HERE/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
                    row['artifact']=f'{name}.json'
                except json.JSONDecodeError as error:
                    row['parse_error']=str(error)
        except subprocess.TimeoutExpired as error:
            (HERE/f'{name}.stdout.log').write_text((error.stdout or b'').decode() if isinstance(error.stdout,bytes) else error.stdout or '')
            (HERE/f'{name}.stderr.log').write_text((error.stderr or b'').decode() if isinstance(error.stderr,bytes) else error.stderr or '')
            row={'command':command,'elapsed_seconds':time.monotonic()-start,'exit_code':None,'timeout_seconds':args.timeout}
        metadata['rows'].append(row)
        (HERE/f'b0-{mode}-runs.json').write_text(json.dumps(metadata,indent=2)+'\n')
        print(name,row.get('exit_code'),round(row['elapsed_seconds'],2),flush=True)
    if gpu_lock: gpu_lock.close()
