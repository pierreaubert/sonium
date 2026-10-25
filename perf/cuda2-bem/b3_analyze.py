#!/usr/bin/env python3
"""Summarize retained B3 raw evidence without running benchmarks."""
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
manifest = json.loads((HERE / 'b3-timing-runs.json').read_text())
rng = random.Random(173)
rows = []
for run in manifest['rows']:
    if run['state'] != 'complete':
        rows.append({'case': run['case'], 'state': run['state'], 'reason': run.get('reason')})
        continue
    data = json.loads((HERE / run['artifact']).read_text())
    result = data['result']
    samples = result['samples']
    rounds = [[v for v in samples if v['round'] == r] for r in range(3)]
    ratios = []
    for _ in range(10000):
        draw = [rng.choice(group) for group in rng.choices(rounds, k=3) for _ in range(10)]
        ratios.append(statistics.median(v['baseline_ms'] for v in draw) / statistics.median(v['candidate_ms'] for v in draw))
    ratios.sort()
    baseline_ms = statistics.median(v['baseline_ms'] for v in samples)
    candidate_ms = statistics.median(v['candidate_ms'] for v in samples)
    stages = {stage: statistics.median(v['milliseconds'] for v in result['stage_samples'] if v['stage'] == stage) for stage in ['near', 'far', 'full']}
    parity = max(v['relative_error'] for v in result['parity'])
    independent = max(v['relative_error'] for v in result['independent_production_tbem_error'])
    baseline_bytes = result['legacy_pool_bytes'] or result['scalar_batch_pool_bytes']
    baseline_setup = result['legacy_setup_ms'] or result['scalar_batch_setup_ms']
    row = {'case':run['case'], 'controlled':run['controlled'], 'N':data['N'], 'kD':data['kD'], 'nrhs':result['nrhs'],
           'far_by_level':data['far_translations_by_level'], 'near_fraction':data['near_fraction'],
           'sample_count':len(samples), 'rounds':3, 'pairs_per_round':10,
           'baseline_kind':result['baseline_kind'], 'baseline_median_ms':baseline_ms, 'candidate_median_ms':candidate_ms,
           'speedup':baseline_ms/candidate_ms, 'speedup_ci95':[ratios[250],ratios[9749]],
           'ci_method':'seed173 hierarchical paired bootstrap; resample3rounds then10pairs/round,10000draws; ratio of medians',
           'stage_median_ms':stages, 'baseline_pool_bytes':baseline_bytes,
           'candidate_width1_pool_bytes':result['batch_pool_bytes'], 'candidate_width_pool_bytes':result['batch_bytes_at_rhs'],
           'process_peak_host_rss_bytes':data['peak_host_rss_bytes'], 'host_peak_scope':data['peak_host_scope'],
           'baseline_setup_ms':baseline_setup, 'candidate_setup_ms':result['batch_setup_ms'], 'backend_setup_ms':result['backend_setup_ms'],
           'tree_setup_ms':data['setup_ms'], 'cpu_native_parity_max':parity, 'block_column_parity_max':max(result['block_parity']),
           'independent_operator_error_max':independent, 'operator_budget':data['operator_error_budget'],
           'warm_allocations':result['warm_allocations'], 'warm_kernel_launches':result['kernel_launches'],
           'field_error':None, 'field_error_reason':result['field_error_reason'],
           'sample_source':run['artifact'], 'source_sha256':run['sha256']}
    row['promotion_within_measured_operator_scope'] = bool(run['controlled'] and independent <= data['operator_error_budget'] and parity <= data['candidate_parity_budget'] and row['block_column_parity_max'] <= data['candidate_parity_budget'] and row['speedup_ci95'][0] > 1)
    row['promotion_scope'] = 'explicit opt-in resident constant-panel checked operator; no automatic defaults or whole-solve/field promotion'
    rows.append(row)
report = {'schema':'sonium.cuda2-bem.b3-summary/v1','commit':manifest['commit'],'binary_sha256':manifest['binary_sha256'],
          'source_sha256':manifest['source_sha256'],'worktree_diff_sha256':manifest['worktree_diff_sha256'],
          'baseline_tree':'same corrected exactly-once interaction partition and complete singular quadrature for baseline/candidate',
          'memory_scope':'pool-owned retained allocations; excludes driver modules/context; process host peak includes comparators/reference',
          'rows':rows}
(HERE / 'b3-summary.json').write_text(json.dumps(report, indent=2)+'\n')
for row in rows:
    if 'speedup' in row:
        print(row['case'], f"{row['speedup']:.3f}x", row['speedup_ci95'], 'accuracy', row['independent_operator_error_max'], 'scope_pass',row['promotion_within_measured_operator_scope'])
