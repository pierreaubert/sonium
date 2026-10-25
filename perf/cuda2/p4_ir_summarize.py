#!/usr/bin/env python3
"""Report cuSOLVER precision variants separately from implementation fusion."""
import glob
import json
import random
import statistics
from pathlib import Path
root = Path(__file__).parent
rows = []
for filename in sorted(glob.glob(str(root / 'p4-ir-[0-9]*.json'))):
    data = json.loads(Path(filename).read_text())
    baseline = [s for s in data['samples'] if s['path']=='fp64_LU']
    candidate = [s for s in data['samples'] if s['path']=='fp32_factor_fp64_IR']
    pairs = {}
    for sample in data['samples']:
        pairs.setdefault((sample['round'],sample['sample']),{})[sample['path']] = sample['total_factor_solve_ms']
    pairs = list(pairs.values())
    rng = random.Random(20261025)
    bootstrap = []
    for _ in range(4000):
        draw = rng.choices(pairs,k=len(pairs))
        bootstrap.append(statistics.median(p['fp64_LU'] for p in draw)/statistics.median(p['fp32_factor_fp64_IR'] for p in draw))
    bootstrap.sort()
    fp64 = statistics.median(s['total_factor_solve_ms'] for s in baseline)
    ir = statistics.median(s['total_factor_solve_ms'] for s in candidate)
    rows.append(dict(task_id='P4.2.5',commit='ce582db',family=data['family'],fixture_hash=data['fixture_hash'],
        device=data['device'],dtype='f64 input/output',arithmetic_mode='precision variant: fp32 factorization + fp64 iterative refinement, vendor fp64 fallback enabled',
        shape=[data['n'],data['n']],nrhs=1,preconditioner=None,tolerance=1e-12,
        timing_scope='resident numeric factorization plus solve; one final device synchronize; input reset/certification excluded',
        setup_ms=data['prepare_ms'],setup_note='joint allocation/query/upload setup, one observation, no per-path amortization claim',
        baseline_id='vendor full-precision Dgetrf+Dgetrs, same matrix/RHS, matched scope',baseline_solve_ms=fp64,solve_ms=ir,
        fp64_factor_diagnostic_ms=statistics.median(s['factor_ms'] for s in baseline),
        fp64_solve_diagnostic_ms=statistics.median(s['solve_ms'] for s in baseline),
        fp64_retained_resident_solve_ms=statistics.median(s['retained_solve_ms'] for s in baseline),
        speedup=fp64/ir,uncertainty={'paired_bootstrap_95pct':[bootstrap[100],bootstrap[3899]],'draws':4000,'seed':20261025},
        termination='vendor fp64 fallback certified' if any(s['fp64_fallback'] for s in candidate) else 'refinement converged, independently certified',
        vendor_niters=sorted(set(s['niters'] for s in candidate)),fallback_samples=sum(s['fp64_fallback'] for s in candidate),samples_per_path=len(candidate),
        true_relative_residual=max(s['true_relative_residual'] for s in candidate),backward_error=max(s['backward_error'] for s in candidate),
        max_forward_error=max(s['max_forward_error'] for s in candidate),
        fp64_workspace_bytes=data['fp64_workspace_bytes'],ir_workspace_bytes=data['ir_workspace_bytes'],
        peak_bytes=None,launches=None,host_syncs=None,h2d_bytes=None,d2h_bytes=None,
        unavailable_metrics='vendor internal launches, syncs, transfers and peak scratch not instrumented; reported workspaces are queried allocations',
        decision='no production precision dispatch; isolated cold-solve win only' if fp64/ir>1.1 else 'reject for this cold-solve regime; retain full precision',
        raw_artifact=Path(filename).name))
(root/'p4-ir-results.json').write_text(json.dumps(rows,indent=2)+'\n')
for row in rows:
    print(row['shape'][0],row['family'],row['speedup'],row['uncertainty']['paired_bootstrap_95pct'],row['vendor_niters'])
