#!/usr/bin/env python3
"""Run required integration gates with terminal outcomes and source fingerprints."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--phase',choices=['cpu','cuda','qa','all'],default='all')
parser.add_argument('--tag',default='final')
args=parser.parse_args()
if not re.fullmatch(r'[a-zA-Z0-9_-]+',args.tag):
    raise SystemExit('invalid tag')
home_tmp=Path.home()/'tmp'
env=dict(os.environ,TMPDIR=str(home_tmp/'cuda2-bem'),TMP=str(home_tmp/'cuda2-bem'),TEMP=str(home_tmp/'cuda2-bem'),
         CARGO_BUILD_JOBS='6',RAYON_NUM_THREADS='4',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
         SONIUM_REQUIRE_CUDA='1',SONIUM_OUTPUT_DIR=str(HERE/f'b7-qa-{args.tag}-output'))

def source_hash():
    digest=hashlib.sha256()
    names=subprocess.check_output(['git','ls-files','-z','Cargo.toml','Cargo.lock','crates','scripts'],cwd=ROOT).split(b'\0')
    for name in sorted(names):
        if not name: continue
        path=ROOT/os.fsdecode(name)
        if path.is_file() and (path.suffix in ['.rs','.cu','.ptx','.toml','.lock','.sh','.py']):
            digest.update(name+b'\0'+path.read_bytes())
    return digest.hexdigest()

cpu=[
 ('check','cargo check -p sonium-bem -p sonium-compute --offline'),
 ('clippy','cargo clippy -p sonium-bem -p sonium-compute --all-targets --offline'),
 ('bem-lib','cargo test -p sonium-bem --lib --offline'),
 ('workspace-check','cargo check --offline'),
 ('workspace-clippy','cargo clippy --offline'),
 ('solvers-core','cargo test -p sonium-solvers-core --offline'),
 ('solvers-iterative','cargo test -p sonium-solvers-iterative --offline'),
 ('solvers-preconditioners','cargo test -p sonium-solvers-preconditioners --offline'),
 ('solvers-facade','cargo test -p sonium-solvers --offline'),
 ('speaker-product-worker','cargo test -p sonium-sim-speaker --test product_worker --offline'),
 ('speaker-boundary','cargo test -p sonium-sim-speaker --lib product_port_is_consumed_by_exterior_mesh_and_bem_boundary --offline'),
 ('speaker-reciprocity','cargo test -p sonium-sim-speaker --lib radiation_matrix_is_reciprocal_and_passive --offline'),
 ('speaker-block-load','cargo test -p sonium-sim-speaker --lib block_unit_load_solve_matches_sequential_z_rad --offline')]
cuda=[
 ('cuda-check','cargo check -p sonium-bem --features cuda --offline'),
 ('cuda-clippy','cargo clippy -p sonium-bem --features cuda --all-targets --offline'),
 ('bem-cuda','cargo test -p sonium-bem --features cuda --offline'),
 ('compute-cuda','cargo test -p sonium-compute --features cuda --offline')]
commands=[]
if args.phase in ['cpu','all']: commands += [(n,c.split(),False) for n,c in cpu]
if args.phase in ['cuda','all']: commands += [(n,c.split(),True) for n,c in cuda]
if args.phase in ['qa','all']:
    inventory=json.loads((HERE/'b7-qa-inventory.json').read_text())
    bins=[entry['name'] for row in inventory['bins'] for entry in row['cargo_bins']]
    command=['cargo','build','-p','sonium-qa','--features','qa-binaries,legacy-sims,cuda','--release','--offline']
    for name in bins: command += ['--bin',name]
    commands.append(('qa-build',command,False))
    commands += [(name,[str(ROOT/'target/release'/name)],True) for name in bins]
manifest={'schema':'sonium.cuda2-bem.verification/v1','tag':args.tag,'phase':args.phase,
          'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'source_sha256':source_hash(),'rustc':subprocess.check_output(['rustc','--version'],text=True).strip(),
          'environment':{k:env[k] for k in ['TMPDIR','TMP','TEMP','CARGO_BUILD_JOBS','RAYON_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','SONIUM_REQUIRE_CUDA','SONIUM_OUTPUT_DIR']},
          'rows':[],'state':'running'}
if 'RUST_TEST_THREADS' in env:
    manifest['environment']['RUST_TEST_THREADS']=env['RUST_TEST_THREADS']
    manifest['test_harness_scope']='Serial/native test harness isolation does not disable concurrency exercised inside individual tests; all selected tests and required-CUDA assertions still run.'
output=HERE/f'b7-{args.tag}-{args.phase}-verification.json'
output.write_text(json.dumps(manifest,indent=2)+'\n')
for name,command,native in commands:
    log=HERE/'logs'/f'b7-{args.tag}-{name}.log'
    with (home_tmp/'sonium-cuda2-cpu.lock').open('a+') as cpu_lock, (home_tmp/'sonium-cuda2-gpu.lock').open('a+') as gpu_lock:
        fcntl.flock(cpu_lock,fcntl.LOCK_EX)
        if native: fcntl.flock(gpu_lock,fcntl.LOCK_EX)
        started=time.monotonic()
        with log.open('w') as stream:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    text=log.read_text(errors='replace')
    row={'name':name,'command':command,'exit_code':result.returncode,'elapsed_seconds':time.monotonic()-started,
         'log':str(log.relative_to(HERE)),'log_sha256':hashlib.sha256(log.read_bytes()).hexdigest(),
         'test_results':re.findall(r'test result:.*',text),
         'native_skip_lines':[line for line in text.splitlines() if re.search(r'(?i)(skip.*cuda|cuda.*skip)',line)]}
    if name.startswith('speaker-'):
        row['executed_test_count']=sum(int(v) for v in re.findall(r'(\d+) passed;',text))
        row['nonempty_test_gate']=row['executed_test_count']>0
    if Path(command[0]).is_file(): row['binary_sha256']=hashlib.sha256(Path(command[0]).read_bytes()).hexdigest()
    manifest['rows'].append(row)
    output.write_text(json.dumps(manifest,indent=2)+'\n')
    print(name,result.returncode,round(row['elapsed_seconds'],2),flush=True)
    if result.returncode or row.get('nonempty_test_gate') is False: break
manifest.update(state='terminal',source_sha256_after=source_hash())
manifest['passed']=len(manifest['rows'])==len(commands) and all(row['exit_code']==0 and row.get('nonempty_test_gate',True) for row in manifest['rows']) and manifest['source_sha256']==manifest['source_sha256_after']
output.write_text(json.dumps(manifest,indent=2)+'\n')
raise SystemExit(0 if manifest['passed'] else 1)
