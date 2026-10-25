#!/usr/bin/env python3
"""Summarize paired retained-LU samples without promoting application dispatch."""
import glob
import json
import random
import statistics
from pathlib import Path

rows = []
for filename in sorted(glob.glob(str(Path(__file__).with_name('p4-dense-*.json')))):
    data = json.loads(Path(filename).read_text())
    samples = data['samples']
    paired = {}
    for sample in samples:
        paired.setdefault((sample['round'], sample['sample']), {})[sample['path']] = sample['solve_ms']
    pairs = list(paired.values())
    rng = random.Random(20261025)
    bootstrap = []
    for _ in range(4000):
        draws = rng.choices(pairs, k=len(pairs))
        bootstrap.append(statistics.median(p['vector'] for p in draws) / statistics.median(p['block'] for p in draws))
    bootstrap.sort()
    vector = statistics.median(p['vector'] for p in pairs)
    block = statistics.median(p['block'] for p in pairs)
    rows.append({
        'task_id': 'P4', 'commit': 'c4b5112', 'fixture_hash': data['fixture_hash'],
        'device': 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition',
        'dtype': 'c64', 'arithmetic_mode': 'full precision, same retained pivoted LU',
        'shape': [data['n'], data['n']], 'nrhs': data['nrhs'], 'nnz': None,
        'preconditioner': None, 'tolerance': 1e-12,
        'timing_scope': data['scope'], 'setup_ms': None, 'joint_setup_ms': data['cold_joint_setup_ms'],
        'solve_ms': block, 'baseline_solve_ms': vector, 'refresh_ms': None,
        'iterations': None, 'termination': 'direct solve, true residual certified',
        'true_relative_residual': max(s['true_relative_residual'] for s in samples),
        'backward_error': max(s['backward_error'] for s in samples),
        'peak_bytes': None, 'launches': None, 'host_syncs': 1,
        'allocation_operations': max(s['allocation_operations'] for s in samples),
        'h2d_bytes': max(s['h2d_bytes'] for s in samples),
        'd2h_bytes': max(s['d2h_bytes'] for s in samples),
        'baseline_id': 'same-process retained single-RHS solves',
        'speedup': vector / block, 'uncertainty': {'paired_bootstrap_95pct': [bootstrap[100], bootstrap[3899]], 'draws': 4000, 'seed': 20261025},
        'decision': 'explicit candidate API; no automatic dispatch promotion',
        'unavailable_metrics': 'separate setup scopes, numeric refresh, kernel launches, vendor peak workspace not measured in this local apply experiment',
        'raw_artifact': Path(filename).name,
    })
Path(__file__).with_name('p4-results.json').write_text(json.dumps(rows, indent=2) + '\n')
for row in rows:
    print(row['shape'][0], row['nrhs'], f"{row['speedup']:.3f}", row['uncertainty']['paired_bootstrap_95pct'])
