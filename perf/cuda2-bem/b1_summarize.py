#!/usr/bin/env python3
"""Summarize paired measurements and independent quadrature evidence."""
import hashlib
import json
import pathlib
import random
import statistics
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()

raw_path = HERE / 'b1-assembly-raw.json'
contaminated = not raw_path.exists()
if contaminated:
    raw_path = HERE / 'b1-assembly-contaminated.json'
raw = json.loads(raw_path.read_text())
measured_revision = 'dffc593' if contaminated else json.loads((HERE/'b1-timing-guard.json').read_text())['source_revision']
rng = random.Random(873624)
rows = []
for row in raw['rows']:
    baseline = [x['baseline_ms'] for x in row['samples']]
    candidate = [x['candidate_ms'] for x in row['samples']]
    rounds = [[x for x in row['samples'] if x['round'] == r] for r in range(3)]
    boots = []
    for _ in range(10000):
        sample = [rng.choice(group) for group in rounds for _ in group]
        boots.append(statistics.median(x['baseline_ms'] for x in sample) /
                     statistics.median(x['candidate_ms'] for x in sample))
    boots.sort()
    bm, cm = statistics.median(baseline), statistics.median(candidate)
    speedup = bm / cm
    ci = [boots[249], boots[9749]]
    recipe = {
        'generator': 'generate_icosphere_mesh', 'radius': 1.0,
        'subdivision': 1 if row['N'] == 80 else 2,
        'generator_source_sha256': sha(ROOT / 'crates/sonium-bem/src/core/mesh/generators.rs'),
    }
    fixture = dict(recipe, kD=row['kD'], boundary_recipe_sha256=sha(ROOT / 'crates/sonium-bem/examples/cuda2_b1_assembly.rs'))
    rows.append(dict(row,
        commit=measured_revision,
        geometry_hash=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest(),
        geometry_hash_method='deterministic generator recipe including generator source hash',
        fixture_hash=hashlib.sha256(json.dumps(fixture,sort_keys=True).encode()).hexdigest(),
        baseline_ms=bm,candidate_ms=cm,speedup=speedup,uncertainty={'method':'stratified paired bootstrap within three rounds, 10000 resamples, seed873624','speedup_95ci':ci},
        timing_gate_passed=(speedup >= 1/0.9 and ci[0]>1) if not contaminated else None,
        contaminated=contaminated,
        timing_gate_reason="unrelated live main-repo demo process during samples" if contaminated else "guarded native run",
        setup_break_even_updates=(max(0,row['candidate_setup_ms']-row['baseline_setup_ms'])/(bm-cm) if bm>cm else None),
        physical_gate_passed=None,
        physical_gate_reason='matrix parity does not establish acoustic observable accuracy; B0/B7 independently own that gate',
        decision='opt-in experiment; no default dispatch promotion',
        peak_host_bytes=None,peak_device_bytes=None,
        missing_metrics_reason={'peak_host_bytes':'not instrumented','peak_device_bytes':'extra pooled scratch measured; baseline retained raw buffers not peak-instrumented','runtime_arms':'per-arm launches, syncs, allocation operations and transfer bytes are recorded in runtime_arms; retained peak is combined across both plans','HBM_traffic':'hardware counters unavailable in this run'},
    ))
quad_path=HERE/'b1-quadrature-raw.json'
quad=json.loads(quad_path.read_text())
qrows=quad['rows']
legacy_path=HERE/'b1-quadrature-legacy-raw.json'
legacy=json.loads(legacy_path.read_text())['rows']
fallback=[new for old,new in zip(legacy,qrows) if not old['complete_partition']]
assert len(legacy)==len(qrows)==60
assert all(r['reference_resolved'] and r['complete_partition'] for r in qrows)
assert all(max(r['adaptive_relative_by_channel'])<1e-6 for r in fallback)
summary={'schema':'sonium.cuda2-bem.b1-summary/v1','source_revision':command('git','rev-parse','HEAD'),
 'hardware':command('nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'),
 'rustc':command('rustc','--version'),
 'raw_artifacts':{p.name:sha(p) for p in [raw_path,quad_path,HERE/'b1-quadrature-legacy-raw.json']},'rows':rows,
 'quadrature':{'cases':len(qrows),'independent_reference_resolved':sum(r['reference_resolved'] for r in qrows),
 'incomplete_adaptive_partitions':sum(not r['complete_partition'] for r in qrows),
 'legacy_incomplete_partitions':len(fallback),
 'corrected_fallback_max_relative_channel_error':max(max(r['adaptive_relative_by_channel']) for r in fallback),
 'fallback_relative_budget':1e-6,
 'fallback_max_leaves_observed':max(r['subelements'] for r in fallback),
 'correctness_run_affinity':'core56 RAYON_NUM_THREADS1; overlapping B0 diagnostic characterization, no timing claim',
 'capped_partitions':sum(r['cap_hit'] for r in qrows),
 'adjacent_false_accepts':sum(x['false_accept'] for r in qrows for x in r['adjacent_estimates']),
 'remaining_legacy_limitation':'Legacy infallible generator now wraps complete checked generation and explicitly panics on exhaustion. Checked CUDA callers propagate typed failures. Adjacent-order diagnostics are not a mathematical global error bound.'}}
(HERE/'b1-results.json').write_text(json.dumps(summary,indent=2)+'\n')
for row in rows:
    print(row['N'],row['kD'],round(row['speedup'],3),row['uncertainty']['speedup_95ci'],row['timing_gate_passed'])
print(summary['quadrature'])
