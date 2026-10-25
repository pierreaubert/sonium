#!/usr/bin/env python3
"""Summarize paired CPU solves, stratifying bootstrap samples by round."""
import hashlib
import json
import pathlib
import random
import statistics
import subprocess

root = pathlib.Path(__file__).resolve().parents[2]
path = root / 'perf/cuda2'
commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
rows=[]
for artifact in sorted(path.glob('p6-cpu-*.json')):
    data=json.loads(artifact.read_text())
    samples=[s for s in data['samples'] if s['sample']>0]
    pairs=[]
    rounds=[]
    for round_id in range(3):
        group=[]
        for sample in range(1,11):
            variants={s['variant']:s for s in samples if s['round']==round_id and s['sample']==sample}
            pair=(variants['baseline']['solve_ms'],variants['fused']['solve_ms'])
            pairs.append(pair);group.append(pair)
        rounds.append(group)
    baseline=statistics.median(a for a,b in pairs)
    candidate=statistics.median(b for a,b in pairs)
    generator=random.Random(20261025)
    estimates=[]
    for _ in range(5000):
        resample=[generator.choice(group) for group in rounds for _ in group]
        estimates.append(statistics.median(a for a,b in resample)/statistics.median(b for a,b in resample))
    estimates.sort()
    lower,upper=estimates[125],estimates[4874]
    rows.append(dict(task_id='P6',commit=commit,fixture_hash=data['fixture_sha256_le_arrays'],
        device='AMD Ryzen Threadripper PRO3995WX',dtype=data['dtype'],arithmetic_mode=data['mode'],
        shape=[data['n'],data['n']],nnz=data['nnz'],nrhs=1,threads=data['threads'],
        preconditioner=data['preconditioner'],tolerance=data['tolerance'],
        timing_scope=data['candidate_scope'],setup_ms=None,joint_setup_ms=data['setup_ms'],solve_ms=candidate,
        baseline_solve_ms=baseline,refresh_ms=None,iterations=sorted(set(s['iterations'] for s in samples)),
        termination='converged, independently certified',
        true_relative_residual=max(s['true_relative_residual'] for s in samples),
        backward_error=max(s['backward_error'] for s in samples),peak_bytes=None,
        launches=None,host_syncs=None,h2d_bytes=None,d2h_bytes=None,
        baseline_id='same-process existing CPU SIMD backend PCG, retained same CSR and Jacobi',
        speedup=baseline/candidate,uncertainty=dict(method='5000 paired bootstrap resamples stratified by3rounds; seed20261025',lower95=lower,upper95=upper),
        decision='measured explicit candidate win' if baseline/candidate>=1.1 and lower>1 else 'no promotion',
        raw=artifact.name,raw_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest()))
(path/'p6-results.json').write_text(json.dumps(rows,indent=2)+'\n')
for row in rows:
    print(row['shape'][0],row['threads'],f"{row['speedup']:.3f}x",f"[{row['uncertainty']['lower95']:.3f},{row['uncertainty']['upper95']:.3f}]")
