#!/usr/bin/env python3
"""Summarize paired CUDA2 PCG samples; unavailable counters remain null."""
import json
from pathlib import Path
import random
import statistics
import sys

root = Path(__file__).resolve().parent
paths = [Path(value) for value in sys.argv[1:]] if sys.argv[1:] else sorted(root.glob('p2-[0-9]*.json'))
reports = []
for path in paths:
    data = json.loads(path.read_text())
    groups = {}
    for row in data['samples']:
        if row['round']:
            key = row['round'], row['sample']
            samples = groups.setdefault(row['mode'], {})
            if key in samples:
                raise ValueError(f'duplicate sample in {path}: {key}')
            samples[key] = row
    baseline = groups['baseline_unfused_host_scalars']
    keys = sorted(baseline)
    strata = [[index for index, key in enumerate(keys) if key[0] == round_id]
              for round_id in sorted({key[0] for key in keys})]
    if len(strata) < 3 or any(len(stratum) < 10 for stratum in strata):
        raise ValueError('require three interleaved rounds of ten paired samples')
    for mode, samples in groups.items():
        if samples.keys() != baseline.keys():
            raise ValueError(f'unpaired samples: {path} {mode}')
        rows = [samples[key] for key in keys]
        base = [baseline[key]['solve_ms'] for key in keys]
        times = [row['solve_ms'] for row in rows]
        if any(value <= 0 for value in base + times):
            raise ValueError('nonpositive timing')
        ratio = statistics.median(base) / statistics.median(times)
        rng = random.Random(20261025)
        draws = []
        for _ in range(10000):
            indices = [rng.choice(stratum) for stratum in strata for _ in stratum]
            draws.append(statistics.median(base[index] for index in indices) /
                         statistics.median(times[index] for index in indices))
        draws.sort()
        reports.append({'source': str(path), 'shape': data['shape'], 'mode': mode,
                        'median_ms': statistics.median(times), 'speedup': ratio,
                        'paired_bootstrap_95_ci': [draws[249], draws[9749]],
                        'uncertainty': 'paired bootstrap stratified by round; 10000 draws; seed20261025',
                        'median_improvement_fraction': 1 - 1 / ratio,
                        'samples': len(rows),
                        'iterations': sorted({row['iterations'] for row in rows}),
                        'maximum_true_relative_residual': max(row['true_relative_residual'] for row in rows),
                        'allocation_operations': sorted({row['allocation_operations'] for row in rows}),
                        'decision': 'baseline' if mode.startswith('baseline') else
                        'experimental_only_pending_application_and_boundary_gates'})
if not sys.argv[1:]:
    (root / 'p2-summary.json').write_text(json.dumps(reports, indent=2) + '\n')
print(json.dumps(reports, indent=2))
