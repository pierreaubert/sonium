#!/usr/bin/env python3
"""Run the complete dense multi-RHS slice in a coordinator-reserved window.

The caller holds $HOME/tmp/sonium-cuda2-gpu.lock for CUDA runs. CPU runs require an
otherwise idle bandwidth window; this script does not evict unrelated work.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('backend', choices=['cpu', 'cuda'])
parser.add_argument('binary', type=Path)
parser.add_argument('--threads', type=int, default=1)
parser.add_argument('--cpus', default='0-15')
args = parser.parse_args()
env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
output = Path(__file__).parent
label = args.backend + (f'-t{args.threads}' if args.backend == 'cpu' else '')
meta = {'backend': args.backend, 'threads': args.threads, 'affinity': args.cpus,
        'environment': {key: env[key] for key in ['RAYON_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']},
        'commit': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(), 'commands': []}
for n in (256,1024,4096):
    for nrhs in (1,4,16,32):
        command = ['taskset','-c',args.cpus,str(args.binary.resolve()),args.backend,str(n),str(nrhs),'10']
        result = subprocess.run(command, env=env, text=True, capture_output=True)
        meta['commands'].append({'command': command,'returncode':result.returncode,'stderr':result.stderr})
        (output / f'p4-dense-apply-{label}-{n}-{nrhs}.json').write_text(result.stdout)
        (output / f'p4-dense-apply-{label}-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
        if result.returncode:
            raise SystemExit(result.stderr or result.returncode)
        print(label,n,nrhs,flush=True)
