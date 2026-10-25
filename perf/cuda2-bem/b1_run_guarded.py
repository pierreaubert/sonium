#!/usr/bin/env python3
"""Run B1 native timings only on an idle GPU; record competing processes."""
import fcntl
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TMP=pathlib.Path.home()/'tmp'
os.environ['TMPDIR']=str(TMP/'cuda2-bem')
os.environ['SONIUM_REQUIRE_CUDA']='1'
os.environ['RAYON_NUM_THREADS']='4'

def snapshot():
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
    processes=[]
    for line in output.strip().splitlines():
        pid,name,memory=line.split(',',2)
        processes.append({'pid':int(pid),'name':name.strip(),'memory':memory.strip()})
    utilization=int(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])
    return {'time':time.time(),'processes':processes,'utilization_percent':utilization}

with (TMP/'sonium-cuda2-cpu.lock').open('a') as cpu, (TMP/'sonium-cuda2-gpu.lock').open('a') as gpu:
    fcntl.flock(cpu,fcntl.LOCK_EX)
    fcntl.flock(gpu,fcntl.LOCK_EX)
    before=snapshot()
    if before['processes'] or before['utilization_percent']>5:
        (HERE/'b1-timing-guard.json').write_text(json.dumps({'decision':'postpone','before':before},indent=2)+'\n')
        print('GPU has competing processes; timings postponed',file=sys.stderr)
        sys.exit(75)
    raw=HERE/'b1-assembly-raw.json'
    log=HERE/'logs/b1-assembly-guarded.log'
    with raw.open('w') as out,log.open('w') as err:
        binary=ROOT/'target/release/examples/cuda2_b1_assembly'
        process=subprocess.Popen([str(binary)],stdout=out,stderr=err,cwd=ROOT)
        observations=[before]
        contaminated=False
        while process.poll() is None:
            snap=snapshot()
            observations.append(snap)
            if any(p['pid']!=process.pid for p in snap['processes']):
                contaminated=True
            time.sleep(1)
        result=process.returncode
    record={'decision':'valid' if result==0 and not contaminated else 'reject','exit_code':result,
            'contaminated':contaminated,'observations':observations,
            'source_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
    (HERE/'b1-timing-guard.json').write_text(json.dumps(record,indent=2)+'\n')
    if result!=0 or contaminated:
        raw.rename(HERE/'b1-assembly-rejected.json')
        sys.exit(result or 76)
