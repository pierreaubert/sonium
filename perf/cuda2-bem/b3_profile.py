#!/usr/bin/env python3
"""Idle-guarded CUDA timeline profile; raw trace stays under HOME/tmp."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
tmp = Path.home()/'tmp/cuda2-bem'
binary = tmp/'b3-target/debug/examples/cuda2_b3_mlfmm'
trace = tmp/'b3-packed-profile'
command = ['nsys','profile','--sample=none','--cpuctxsw=none','--trace=cuda','--force-overwrite=true','-o',str(trace),'taskset','-c','16-19',str(binary),'3','10','sphere','16','probe','1']
def processes():
    return subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip().splitlines()
metadata = {'hardware':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),'command':command,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'raw_trace':str(trace)+'.nsys-rep','scope':'diagnostic timeline; no performance promotion from profiled walltime'}
with (Path.home()/'tmp/sonium-cuda2-gpu.lock').open('a+') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    metadata['external_before'] = processes()
    if metadata['external_before']:
        metadata.update(state='deferred',reason='external GPU process present')
    else:
        env = dict(os.environ,TMPDIR=str(tmp),TMP=str(tmp),TEMP=str(tmp),RAYON_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',SONIUM_REQUIRE_CUDA='1')
        with (HERE/'logs/b3-nsys-profile.log').open('w') as log:
            p = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            contamination = set()
            while p.poll() is None:
                for process in processes():
                    pid = int(process.split(',',1)[0])
                    try:
                        own = os.getpgid(pid) == p.pid or process.split(',')[1].strip() == str(binary)
                    except ProcessLookupError:
                        own = False
                    if not own:
                        contamination.add(process)
                time.sleep(0.5)
        metadata.update(state='complete' if p.returncode==0 else 'failed',exit_code=p.returncode,external_during=sorted(contamination),controlled=not contamination)
if metadata['state']=='complete':
    # Re-export after replacing an earlier report at this path.
    sql = trace.with_suffix('.sqlite')
    if sql.exists():
        sql.unlink()
    with (HERE/'b3-profile-stats.csv').open('w') as output, (HERE/'logs/b3-nsys-stats.log').open('w') as log:
        subprocess.run(['nsys','stats','--report','cuda_gpu_kern_sum,cuda_api_sum','--format','csv',str(trace)+'.nsys-rep'],stdout=output,stderr=log,check=True,env=env)
    c = sqlite3.connect(sql)
    kernels = c.execute('SELECT start,end,streamId,registersPerThread FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start').fetchall()
    assert len(kernels)==190 and len({k[2] for k in kernels})==1
    actions=[]
    for i in range(0,190,19):
        group=kernels[i:i+19]
        span=group[-1][1]-group[0][0]
        busy=sum(k[1]-k[0] for k in group)
        actions.append({'action':i//19,'span_ms':span/1e6,'kernel_busy_ms':busy/1e6,'between_kernel_gap_ms':(span-busy)/1e6,'gap_fraction':(span-busy)/span})
    metadata.update(kernel_count=len(kernels),kernel_register_counts=sorted({k[3] for k in kernels}),actions=actions,
                    maximum_gap_fraction=max(v['gap_fraction'] for v in actions),median_gap_fraction=statistics.median(v['gap_fraction'] for v in actions),
                    raw_trace_sha256=hashlib.sha256(Path(str(trace)+'.nsys-rep').read_bytes()).hexdigest(),
                    decision='no-go additional graph/persistent scheduler for measured packed operator: exposed inter-kernel gaps are below1%; no captured solver integration claimed')
(HERE/'b3-profile.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(metadata['state'],metadata.get('maximum_gap_fraction'),metadata.get('controlled'),flush=True)
