#!/usr/bin/env python3
"""Read-only summary of restricted directional interpolation measurements."""
import json
from pathlib import Path
import random
import statistics

HERE=Path(__file__).resolve().parent
raw=json.loads((HERE/'b3-directional-interpolation.json').read_text())
rng=random.Random(311)
rows=[]
for r in raw['rows']:
    samples=r['samples']
    groups=[[s for s in samples if s['round']==i] for i in range(3)]
    ratios=[]
    for _ in range(2000):
        draw=[rng.choice(group) for group in rng.choices(groups,k=3) for _ in range(10)]
        ratios.append(statistics.median(s['baseline_ms'] for s in draw)/statistics.median(s['candidate_ms'] for s in draw))
    ratios.sort()
    row={key:r[key] for key in ['case','k','rotation','direction_offset','directional','q','N_target','N_source','tensor_nodes','admitted','parabolic_k_diameter2_over_gap','direction_k_diameter_error','maximum_error','error_budget','checked_selected_interpolation','checked_dense_fallback','dense_four_channel_bytes','prototype_retained_bytes','prototype_setup_ms','direct_setup_ms','construction_live_lower_bound_bytes','direct_quadrature_audit']}
    row['channel_max_errors']={channel:max(e['relative_errors'][i] for e in r['errors']) for i,channel in enumerate(r['kernel_channels'])}
    row['raw_trial_baseline_median_ms']=statistics.median(s['baseline_ms'] for s in samples)
    row['raw_trial_interpolation_median_ms']=statistics.median(s['candidate_ms'] for s in samples)
    row['raw_trial_speedup']=row['raw_trial_baseline_median_ms']/row['raw_trial_interpolation_median_ms']
    row['raw_trial_speedup_ci95']=[ratios[50],ratios[1949]]
    row['raw_trial_retained_reduction']=r['dense_four_channel_bytes']/r['prototype_retained_bytes']
    rows.append(row)
summary={'schema':'sonium.cuda2-bem.b3-directional-interpolation-summary/v1','rows':rows,'primitive_selected_count':sum(r['checked_selected_interpolation'] for r in rows),'precision':'num_complex::Complex64, f64 real and imaginary parts (16 bytes)','peak_host_rss_bytes':raw['peak_host_rss_bytes'],'accuracy_scope':raw['scope'],'timing_scope':'CPU diagnostic complete four kernel actions and two coefficient combinations; raw interpolant trials include rejected cases and do not time a public checked production fallback','ci_method':'hierarchical paired bootstrap,3roundsx10pairs,seed311,2000draws; diagnostic only','decision':raw['decision']}
(HERE/'b3-directional-interpolation-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for r in rows:
 print(r['case'],r['directional'],r['q'],'admitted',r['admitted'],'error',r['maximum_error'],'selected',r['checked_selected_interpolation'],'storage',r['raw_trial_retained_reduction'],'speedup',r['raw_trial_speedup'])
