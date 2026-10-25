#!/usr/bin/env python3
"""Guard whole-public-solve measurements; never stop unrelated GPU work."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOME_TMP = Path.home() / 'tmp'
BINARY = ROOT / 'target/release/examples/cuda2_b7_public_sessions'
parser=argparse.ArgumentParser()
parser.add_argument('--cached',action='store_true')
args=parser.parse_args()
stem='b7-public-cached' if args.cached else 'b7-public'

def gpu_processes():
    text = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True)
    return [line.strip() for line in text.splitlines() if line.strip()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

env = dict(os.environ, TMPDIR=str(HOME_TMP / 'cuda2-bem'), TMP=str(HOME_TMP / 'cuda2-bem'), TEMP=str(HOME_TMP / 'cuda2-bem'),
           RAYON_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', SONIUM_REQUIRE_CUDA='1')
manifest = {'schema':'sonium.cuda2-bem.public-run/v1',
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'binary_sha256':sha(BINARY),
            'harness_sha256':sha(ROOT/'crates/sonium-bem/examples/cuda2_b7_public_sessions.rs'),
            'environment':{k:env[k] for k in ['TMPDIR','TMP','TEMP','RAYON_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','SONIUM_REQUIRE_CUDA']},
            'command':['taskset','-c','56',str(BINARY),'3','0.5'] + (['cached'] if args.cached else []),
            'hardware':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
            'observations':[]}
path = HERE/f'{stem}-run.json'
with (HOME_TMP/'sonium-cuda2-cpu.lock').open('a+') as cpu, (HOME_TMP/'sonium-cuda2-gpu.lock').open('a+') as gpu:
    fcntl.flock(cpu,fcntl.LOCK_EX)
    fcntl.flock(gpu,fcntl.LOCK_EX)
    before = gpu_processes()
    util = int(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip())
    if before or util > 5:
        manifest.update(state='deferred',competing_before=before,utilization_before=util)
        path.write_text(json.dumps(manifest,indent=2)+'\n')
        raise SystemExit(75)
    started=time.monotonic()
    with (HERE/f'logs/{stem}-workflow.stdout.log').open('w') as out, (HERE/f'logs/{stem}-workflow.stderr.log').open('w') as err:
        child=subprocess.Popen(manifest['command'],cwd=ROOT,env=env,stdout=out,stderr=err)
        manifest.update(pid=child.pid,state='running')
        path.write_text(json.dumps(manifest,indent=2)+'\n')
        while child.poll() is None:
            competing=[line for line in gpu_processes() if int(line.split(',')[0]) != child.pid]
            if competing:
                manifest['observations'].append({'seconds':time.monotonic()-started,'competing':competing})
                path.write_text(json.dumps(manifest,indent=2)+'\n')
            time.sleep(2)
        manifest.update(state='terminal',exit_code=child.returncode,elapsed_seconds=time.monotonic()-started,
                        valid_for_timing=child.returncode==0 and not manifest['observations'])
        if child.returncode == 0:
            result=json.loads((HERE/f'logs/{stem}-workflow.stdout.log').read_text())
            artifact=HERE/f'{stem}-sphere-full.json'
            artifact.write_text(json.dumps(result,indent=2)+'\n')
            manifest.update(artifact=artifact.name,artifact_sha256=sha(artifact))
    path.write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:v for k,v in manifest.items() if k not in ['observations','environment']},indent=2))
raise SystemExit(manifest['exit_code'])
