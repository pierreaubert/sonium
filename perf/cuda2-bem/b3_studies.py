#!/usr/bin/env python3
"""Bounded CPU-only B3 formulation studies, serialized with the home CPU lock."""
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
p = argparse.ArgumentParser()
p.add_argument('--binary', type=Path, required=True)
p.add_argument('--group', choices=['grid','lowfreq','directional','far','all'], default='all')
a = p.parse_args()
binary = a.binary.resolve()
source_paths = ['crates/sonium-bem/examples/cuda2_b3_mlfmm.rs', 'crates/sonium-bem/src/core/assembly/mlfmm.rs', 'crates/sonium-bem/src/core/integration/singular.rs', 'Cargo.lock']
manifest = {'binary':str(binary),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'source_sha256':{s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in source_paths},
            'source_diff_sha256':hashlib.sha256(subprocess.check_output(['git','diff','HEAD','--',*source_paths],cwd=ROOT)).hexdigest(),
            'timing_scope':'bounded CPU diagnosis only; not controlled performance promotion', 'rows':[]}
cases = []
if a.group in ['grid','all']:
    for leaf in [8,16,32]:
        for order in [1,1.5]:
            for angle in [1,1.5]:
                cases.append((f'grid-sphere320-leaf{leaf}-order{order}-angle{angle}', ['2','10','sphere',str(leaf),'algorithm','3',str(order),str(angle)]))
    for geom in ['ellipsoid','separated']:
        for sep in [3,4]:
            cases.append((f'grid-{geom}-sep{sep}', ['2','10',geom,'16','algorithm',str(sep),'1.5','1.5']))
if a.group in ['lowfreq','all']:
    for n, kd, geom, leaf in [(2,1,'sphere',8),(3,1,'sphere',16),(3,1,'sphere',4),(2,1,'separated',32),(2,1,'separated',64),(3,1.9,'sphere',16),(3,2.1,'sphere',16)]:
        cases.append((f'lowfreq-{geom}-s{n}-kd{kd}-leaf{leaf}',[str(n),str(kd),geom,str(leaf),'lowfreq','1']))
if a.group in ['directional','all']:
    for geom in ['sphere','ellipsoid']:
        for rotation in [0,0.01,0.4,0.8,1.57]:
            cases.append((f'directional-{geom}-r{rotation}', ['2','50',geom,'8','directional',str(rotation)]))
if a.group in ['far','all']:
    for leaf in [8,16,32]:
        for order,angle in [(1,1),(1.5,1.5)]:
            cases.append((f'far-grid-sphere1280-leaf{leaf}-order{order}-angle{angle}', ['3','10','sphere',str(leaf),'algorithm','3',str(order),str(angle)]))
    for order,angle in [(1,1.5),(1.5,1)]:
        cases.append((f'far-grid-sphere1280-leaf16-order{order}-angle{angle}', ['3','10','sphere','16','algorithm','3',str(order),str(angle)]))
    for leaf in [128,512]:
        cases.append((f'lowfreq-separated-s2-kd1-leaf{leaf}', ['2','1','separated',str(leaf),'lowfreq','1']))
    for rotation in [0,0.01,0.4]:
        cases.append((f'directional-sphere1280-r{rotation}', ['3','50','sphere','16','directional',str(rotation)]))
env = dict(os.environ,TMPDIR=str(Path.home()/'tmp/cuda2-bem'),TMP=str(Path.home()/'tmp/cuda2-bem'),TEMP=str(Path.home()/'tmp/cuda2-bem'),RAYON_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
manifest_path = HERE / f'b3-studies-{a.group}-runs.json'
for name, args in cases:
    artifact = HERE / f'b3-study-{name}.json'
    log = HERE / 'logs' / f'b3-study-{name}.log'
    command = ['taskset','-c','24-27',str(binary),*args]
    with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        start = time.monotonic()
        with artifact.open('w') as output, log.open('w') as stderr:
            try:
                result = subprocess.run(command,cwd=ROOT,env=env,stdout=output,stderr=stderr,timeout=600)
                rc = result.returncode
            except subprocess.TimeoutExpired:
                rc = 124
        row = {'case':name,'command':command,'exit_code':rc,'elapsed_seconds':time.monotonic()-start,'artifact':artifact.name,'sha256':hashlib.sha256(artifact.read_bytes()).hexdigest()}
    manifest['rows'].append(row)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(name,rc,flush=True)
    if rc:
        raise SystemExit(rc)
