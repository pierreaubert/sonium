#!/usr/bin/env python3
"""Run bounded physical refinement separately from fixed-kh scaling diagnosis."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--phase',choices=['ppw','high','all'],default='all')
parser.add_argument('--timeout',type=int,default=600)
parser.add_argument('--resume',action='store_true')
parser.add_argument('--tag',default='scattered')
parser.add_argument('--diagnostic-under-load',action='store_true')
args=parser.parse_args()
if not args.tag.replace('-','').isalnum(): raise SystemExit('invalid tag')
TMP=Path.home()/'tmp/cuda2-bem'
env=dict(os.environ,TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP),CARGO_BUILD_JOBS='6',RAYON_NUM_THREADS='4',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',SONIUM_REQUIRE_CUDA='1')
binary=ROOT/'target/release/examples/cuda2_b7_high_frequency'
with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    with (HERE/'logs/b7-highfreq-build.log').open('w') as log:
        result=subprocess.run(['cargo','build','-p','sonium-bem','--features','cuda','--release','--example','cuda2_b7_high_frequency','--offline'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
if result.returncode: raise SystemExit(result.returncode)
metadata={'schema':'sonium.cuda2-bem.highfreq-runs/v1','phase':args.phase,'tag':args.tag,'timeout_seconds':args.timeout,
          'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
          'harness_sha256':hashlib.sha256((ROOT/'crates/sonium-bem/examples/cuda2_b7_high_frequency.rs').read_bytes()).hexdigest(),
          'environment':{k:env[k] for k in ['TMPDIR','TMP','TEMP','RAYON_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','SONIUM_REQUIRE_CUDA']},
          'physical_target':.01,'sampled_residual_target':.001,
          'scope':'single cold diagnostic workflows; failure or resource limit is a no-go, no timing promotion',
          'diagnostic_under_load':args.diagnostic_under_load,
          'fixed_ppw_definition':'on quasiuniform sphere kD doubles when panel count quadruples; measured k sqrt(area) distributions reported rather than exact edge-length equality',
          'rows':[]}
path=HERE/f'b7-highfreq-{args.tag}-{args.phase}-runs.json'
if args.resume:
    previous=json.loads(path.read_text())
    for key in ['binary_sha256','harness_sha256','environment','phase','tag','timeout_seconds','diagnostic_under_load']:
        assert previous[key]==metadata[key],f'resume mismatch: {key}'
    metadata=previous
completed={tuple(row['case']) for row in metadata['rows'] if row.get('state')=='terminal'}
cases=[]
if args.phase in ['ppw','all']: cases += [(1,5),(2,10),(3,20),(4,40)]
if args.phase in ['high','all']: cases += [(3,50),(4,50),(5,50)]
for subdivision,kd in cases:
    if (subdivision,kd) in completed: continue
    stem=f'b7-highfreq-{args.tag}-s{subdivision}-kd{kd}'
    reference=HERE/f'b7-mie-kd{kd}.json'
    command=['taskset','-c','24-27',str(binary),str(subdivision),str(kd),str(reference)]
    row={'case':[subdivision,kd],'command':command,'state':'running','parameter_hash':hashlib.sha256(json.dumps([subdivision,kd,metadata['environment']],sort_keys=True).encode()).hexdigest()}
    with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as cpu, (Path.home()/'tmp/sonium-cuda2-gpu.lock').open('a+') as gpu:
        fcntl.flock(cpu,fcntl.LOCK_EX);fcntl.flock(gpu,fcntl.LOCK_EX)
        competing=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        row['competing_before']=competing.splitlines()
        row['timing_valid_for_promotion']=False
        if competing and not args.diagnostic_under_load:
            row.update(state='deferred',competing_before=competing)
            metadata['rows'].append(row);path.write_text(json.dumps(metadata,indent=2)+'\n')
            print(stem,'deferred external GPU',flush=True)
            raise SystemExit(75)
        start=time.monotonic()
        metadata['rows'].append(row);path.write_text(json.dumps(metadata,indent=2)+'\n')
        with (HERE/'logs'/f'{stem}.stdout.log').open('w') as out, (HERE/'logs'/f'{stem}.stderr.log').open('w') as err:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err,start_new_session=True)
            try:
                row['exit_code']=child.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
                row.update(exit_code=None,resource_limit='explicit wall-time cap; own process group terminated; no numerical pass; external-load mode cannot establish idle capacity' if args.diagnostic_under_load else 'explicit wall-time cap; own process group terminated; no numerical pass')
        row.update(state='terminal',elapsed_seconds=time.monotonic()-start)
    if row['exit_code']==0:
        artifact=HERE/f'{stem}.json'
        artifact.write_text(json.dumps(json.loads((HERE/'logs'/f'{stem}.stdout.log').read_text()),indent=2)+'\n')
        row.update(artifact=artifact.name,artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
    path.write_text(json.dumps(metadata,indent=2)+'\n')
    print(stem,row['exit_code'],round(row['elapsed_seconds'],2),flush=True)
metadata['state']='terminal'
path.write_text(json.dumps(metadata,indent=2)+'\n')
