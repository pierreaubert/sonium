#!/usr/bin/env python3
"""Measure conditioning of matching private production C1 assembly branches."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TMP=Path.home()/'tmp/cuda2-bem'
env=dict(os.environ,TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP),RAYON_NUM_THREADS='1',CARGO_BUILD_JOBS='6')
manifest={'schema':'sonium.cuda2-bem.c1-conditioning/v1',
          'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'numpy_version':np.__version__,'scope':'coarse matched C1 matrices; independent full singular-value decomposition, no timing promotion',
          'rows':[],'state':'running'}
output=HERE/'b7-c1-conditioning.json'
with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    with (HERE/'logs/b7-c1-conditioning-build.log').open('w') as err:
        build=subprocess.run(['cargo','test','-p','sonium-bem','--features','cuda','--lib','--no-run','--message-format=json','--offline'],cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=err)
if build.returncode:
    manifest.update(state='build-failed',build_exit_code=build.returncode)
    output.write_text(json.dumps(manifest,indent=2)+'\n')
    raise SystemExit(build.returncode)
binaries=[json.loads(line)['executable'] for line in build.stdout.splitlines() if line.startswith('{') and json.loads(line).get('reason')=='compiler-artifact' and json.loads(line).get('executable')]
assert len(binaries)==1,binaries
binary=Path(binaries[0]);manifest['binary_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest()
manifest['exporter_sha256']=hashlib.sha256((ROOT/'crates/sonium-bem/src/core/bem_solver_c1_study.rs').read_bytes()).hexdigest()
cases=[(g,b,basis) for g in ['sphere','quad','nonsmooth'] for b in (['soft'] if g=='nonsmooth' else ['rigid','soft']) for basis in ['constant','linear','quadratic']]
for geometry,boundary,basis in cases:
    stem=f'b7-c1-condition-{geometry}-{boundary}-{basis}'
    matrix_path=TMP/f'{stem}.json'
    trial_env=dict(env,SONIUM_CUDA2_C1_EXPORT=str(matrix_path),SONIUM_CUDA2_C1_GEOMETRY=geometry,SONIUM_CUDA2_C1_BOUNDARY=boundary,SONIUM_CUDA2_C1_BASIS=basis)
    command=['taskset','-c','56',str(binary),'core::bem_solver::c1_study::export_c1_production_matrix_for_conditioning','--exact','--ignored','--nocapture']
    row={'geometry':geometry,'boundary':boundary,'basis':basis,'command':command}
    with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        start=time.monotonic()
        with (HERE/'logs'/f'{stem}.log').open('w') as log:
            try:
                result=subprocess.run(command,cwd=ROOT,env=trial_env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
                row['exit_code']=result.returncode
            except subprocess.TimeoutExpired:
                row.update(exit_code=None,timeout_seconds=180)
        row['elapsed_seconds']=time.monotonic()-start
        if row['exit_code']==0:
            payload=json.loads(matrix_path.read_text());n=payload['N']
            values=np.asarray(payload['matrix_row_major'],dtype=np.float64)
            matrix=(values[:,0]+1j*values[:,1]).reshape(n,n)
            start=time.monotonic();singular=np.linalg.svd(matrix,compute_uv=False);svd_ms=1e3*(time.monotonic()-start)
            condition=float(singular[0]/singular[-1]) if singular[-1]>0 else None
            discrepancy=abs(float(np.linalg.norm(matrix,'fro')**2/np.dot(singular,singular))-1)
            assert discrepancy < 1e-12
            raw=matrix_path.read_bytes();artifact=HERE/f'{stem}.json.gz'
            artifact.write_bytes(gzip.compress(raw,mtime=0))
            row.update({k:payload[k] for k in ['N','panels','assembly_including_quadrature_ms','matrix_bytes','compression_rank','compression_rank_reason','soft_galerkin_quadrature_order']})
            row.update(condition_number_2=condition,smallest_singular_value=float(singular[-1]),largest_singular_value=float(singular[0]),
                       svd_ms=svd_ms,frobenius_svd_consistency_error=discrepancy,
                       geometry_hash=hashlib.sha256(json.dumps([payload['geometry_nodes'],payload['geometry_connectivity']],separators=(',',':')).encode()).hexdigest(),
                       raw_artifact=artifact.name,raw_sha256=hashlib.sha256(raw).hexdigest(),compressed_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
    manifest['rows'].append(row);output.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(stem,row['exit_code'],row.get('condition_number_2'),flush=True)
manifest.update(state='terminal',all_cases_completed=all(row['exit_code']==0 for row in manifest['rows']))
output.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
raise SystemExit(0 if manifest['all_cases_completed'] else 1)
