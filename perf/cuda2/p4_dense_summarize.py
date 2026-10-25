#!/usr/bin/env python3
"""Summarize paired dense apply observations and separate preparation scopes."""
import glob
import json
import math
import random
import statistics
from pathlib import Path

root = Path(__file__).parent
rows = []
for filename in sorted(glob.glob(str(root / 'p4-dense-apply-*.json'))):
    data = json.loads(Path(filename).read_text())
    if not isinstance(data,dict) or 'samples' not in data:
        continue
    pairs = {}
    for sample in data['samples']:
        pairs.setdefault((sample['round'],sample['sample']),{})[sample['path']] = sample['solve_ms']
    pairs = list(pairs.values())
    vector = statistics.median(p['gemv_loop'] for p in pairs)
    block = statistics.median(p['gemm'] for p in pairs)
    bootstrap = []
    rng = random.Random(20261025)
    for _ in range(2000):
        draw = rng.choices(pairs,k=len(pairs))
        bootstrap.append(statistics.median(p['gemv_loop'] for p in draw)/statistics.median(p['gemm'] for p in draw))
    bootstrap.sort()
    penalty = data['block_prepare_ms'] - data['vector_prepare_ms']
    saving = vector - block
    row = dict(task_id='P4.2.1/P6.5',commit='573ff33',backend=data['backend'],
        dtype='f64',arithmetic_mode='unchanged f64 kernels, beta=0',shape=[data['n'],data['n']],
        nrhs=data['nrhs'],rayon_threads=data['rayon_threads'],fixture_hash=data['fixture_hash'],
        timing_scope=data['timing_scope'],fixture_ms=data['fixture_ms'],packing_ms=data['packing_ms'],
        matrix_prepare_ms=data['matrix_prepare_ms'],vector_prepare_ms=data['vector_prepare_ms'],
        block_prepare_ms=data['block_prepare_ms'],baseline_id='same packed A, repeated checked GEMV',
        baseline_solve_ms=vector,solve_ms=block,speedup=vector/block,
        uncertainty={'paired_bootstrap_95pct':[bootstrap[50],bootstrap[1949]],'draws':2000,'seed':20261025},
        break_even_repeats=math.ceil(penalty/saving) if penalty>0 and saving>0 else None,
        break_even_note='single setup observation; no statistical setup claim; common matrix packing cancels',
        max_scaled_error=max(s['max_scaled_error'] for s in data['samples']),
        relative_output_error=max(s['relative_output_error'] for s in data['samples']),
        peak_pool_bytes=data['peak_pool_bytes'],host_syncs=1,launches=None,peak_vendor_scratch_bytes=None,
        iterations=None,termination='dense apply independently certified, not a solver',
        decision='existing dispatch unchanged; workload-specific reuse evidence',raw_artifact=Path(filename).name)
    rows.append(row)
(root / 'p4-dense-apply-results.json').write_text(json.dumps(rows,indent=2)+'\n')
for r in rows:
    print(r['backend'],r['rayon_threads'],r['shape'][0],r['nrhs'],f"{r['speedup']:.3f}")
