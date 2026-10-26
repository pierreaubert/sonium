#!/usr/bin/env python3
"""Normalize measured task summaries without upgrading their evidence scope."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIELDS = '''task commit geometry_hash formulation basis geometry_order backend dtype N kD
kh_summary target_distance_summary method near_entries far_translations rank_summary
dense_fallback quadrature_policy compression_budget solver_tolerance nrhs frequency_count
setup_ms refresh_ms apply_ms solve_ms certification_ms field_ms total_ms iterations
operator_error represented_residual independent_residual_scope field_error peak_host_bytes
peak_device_bytes launches syncs transfer_bytes baseline_id speedup uncertainty decision'''.split()
rows = []


def load(name):
    return json.loads((HERE / name).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add(task, artifact, pointer, values, scope, reasons=None):
    row = dict.fromkeys(FIELDS)
    row.update(values)
    row.update(task=task, artifact=artifact, artifact_sha256=sha(HERE / artifact),
               source_pointer=pointer, evidence_scope=scope)
    reasons = reasons or {}
    row['null_reasons'] = {
        field: reasons.get(field, f'Not reported for {scope}; inspect {artifact}{pointer}.')
        for field in FIELDS if row[field] is None
    }
    row['id'] = f'{task}-{len(rows):04d}'
    rows.append(row)


def median(samples, key):
    values = [s[key] for s in samples if s.get(key) is not None]
    return statistics.median(values) if values else None


for index, source in enumerate(load('baseline.json')['rows']):
    for method in ['tbem', 'hmatrix', 'mlfmm']:
        value = source.get(method)
        if not value:
            continue
        add('B0', 'baseline.json', f'/rows/{index}/{method}', {
            **{k: source.get(k) for k in ['commit', 'geometry_hash', 'N', 'kD', 'kh_summary']},
            'backend': 'CPU', 'method': method,
            **{k: value.get(k) for k in ['setup_ms', 'apply_ms', 'operator_error', 'rank_summary', 'near_entries', 'far_translations']},
            'independent_residual_scope': source['independent_residual_scope'],
            'decision': source['decision'],
        }, 'historical baseline operator characterization; no physical workflow or implementation promotion')

for index, source in enumerate(load('b1-results.json')['rows']):
    runtime = next(v for v in source['runtime_arms'] if v['arm'] == 'candidate')
    add('B1', 'b1-results.json', f'/rows/{index}', {
        **{k: source.get(k) for k in FIELDS if k in source},
        'method': 'explicit fused prepared pair assembly',
        'setup_ms': source['candidate_setup_ms'], 'apply_ms': source['candidate_ms'],
        'operator_error': source['matrix_error'], 'launches': runtime['launches'],
        'syncs': runtime['syncs'],
        'transfer_bytes': {'h2d': runtime['h2d_bytes'], 'd2h': runtime['d2h_bytes']},
        'baseline_id': 'same prepared charts and quadrature, separate pair-channel evaluation',
    }, source['timing_scope'], source.get('missing_metrics_reason'))

b2 = load('b2-results.json')
b2_provenance = load('b2-final-gpu-runs.json')
for index, group in enumerate(b2['native']):
    original = load(group['artifact'])
    for offset, source in enumerate(group['rows']):
        add('B2', 'b2-results.json', f'/native/{index}/rows/{offset}', {
            **{k: original.get(k) for k in ['geometry_hash', 'formulation', 'basis', 'geometry_order', 'kD', 'kh_summary']},
            'commit': b2_provenance['commit'], 'N': group['N'], 'backend': 'native CUDA',
            'dtype': 'c64', 'nrhs': source['rhs'], 'method': 'packed native Hmatrix action',
            'setup_ms': group['packed_setup_ms'], 'apply_ms': source['packed_ms'],
            'launches': source['packed_launch_counts'], 'speedup': source['legacy_over_packed'],
            'uncertainty': {'paired_bootstrap95': source['paired_bootstrap_ratio_95pct']},
            'operator_error': source['max_represented_error'],
            'independent_residual_scope': 'represented operator parity; independent corrected direct probes in original artifact',
            'baseline_id': 'legacy scalar-column block launches',
            'decision': 'explicit operator optimization only; physical workflow and automatic dispatch gates separate',
        }, 'controlled resident operator comparison; no whole-solve or field claim', {
            'peak_device_bytes': 'Coexisting comparator pool peak is available in raw data, not a per-arm or whole-driver peak.',
        })

b3 = load('b3-summary.json')
for index, source in enumerate(b3['rows']):
    original = load(source['sample_source'])
    add('B3', 'b3-summary.json', f'/rows/{index}', {
        **{k: source.get(k) for k in FIELDS if k in source},
        **{k: original.get(k) for k in ['geometry_hash', 'formulation', 'basis', 'geometry_order', 'dtype']},
        'commit': b3['commit'], 'backend': 'native CUDA', 'method': 'batched MLFMM',
        'setup_ms': source['candidate_setup_ms'], 'apply_ms': source['candidate_median_ms'],
        'operator_error': source['independent_operator_error_max'],
        'far_translations': sum(source['far_by_level']),
        'launches': source['warm_kernel_launches'],
        'uncertainty': {'bootstrap95': source['speedup_ci95'], 'method': source['ci_method']},
        'baseline_id': source['baseline_kind'],
        'scope_metadata': {k: source[k] for k in ['controlled', 'near_fraction', 'far_by_level', 'promotion_scope', 'host_peak_scope'] if k in source},
        'speedup': source['speedup'] if source['controlled'] else None,
        'decision': source['promotion_scope'] if source['promotion_within_measured_operator_scope'] else 'no promotion: ' + ('external GPU contamination' if not source['controlled'] else 'independent operator gate fails'),
    }, 'explicit resident operator comparison; per-row controlled flag and all-near/real-far classification remain in original artifact', {
        'peak_device_bytes': 'Per-path retained pool byte counts exclude driver allocations; no whole-driver peak.',
        'speedup': 'Contaminated timing is retained only in the task raw diagnostic, excluded from comparable speedups.',
    })

for index, group in enumerate(b2['cpu']):
    original = load(group['artifact'])
    for offset, source in enumerate(group['rows']):
        add('B2', 'b2-results.json', f'/cpu/{index}/rows/{offset}', {
            **{k: original.get(k) for k in ['geometry_hash', 'formulation', 'basis', 'geometry_order', 'kD', 'kh_summary']},
            'N': group['N'], 'backend': 'CPU',
            'dtype': 'c64 operator' + ('; factor storage ' + source['storage'] if source['storage'] else ''), 'method': source['variant'],
            'setup_ms': source['setup_ms'], 'apply_ms': source['apply_ms'],
            'operator_error': source['max_direct_probe_error'],
            'rank_summary': source['diagnostics']['rank'],
            'dense_fallback': {k: v for k, v in source['diagnostics'].items() if k.startswith('dense_fallback')},
            'independent_residual_scope': 'Independent complete direct operator probes, not a physical solve',
            'decision': 'bounded compression/precision/recompression study; no precision or automatic policy promotion',
        }, 'CPU compression study; direct accuracy and recompression costs retained separately in task summary')

for index, source in enumerate(load('b3-studies-summary.json')['rows']):
    add('B3', 'b3-studies-summary.json', f'/rows/{index}', {
        **{k: source.get(k) for k in ['geometry_hash', 'N', 'kD', 'near_entries']},
        'backend': 'CPU', 'method': source['mode'],
        'far_translations': sum(source['far_translations_by_level']),
        'operator_error': source.get('candidate_error_max'),
        'setup_ms': source.get('candidate_setup_ms'),
        'decision': 'bounded algorithm diagnosis only; no production promotion',
    }, 'bounded operator/tree parameter study; exact pair coverage and numerical accuracy are separate checks')

for artifact in ['b7-b1-summary.json', 'b7-b2-summary.json', 'b7-b2-onchip-summary.json', 'b7-b2-lazy-summary.json']:
    for index, source in enumerate(load(artifact)['rows']):
        values = {k: source[k] for k in FIELDS if k in source}
        controlled = source.get('controlled_timing', False)
        if not controlled:
            values.update(speedup=None, uncertainty=None)
        values['scope_metadata'] = {k: source[k] for k in ['controlled_timing', 'pair_count', 'memory_scope', 'fixture_parameters', 'source_global_dofs', 'source_block', 'orientation', 'layout_extent', 'storage_pitch', 'cache_setup', 'resources', 'timing_scope'] if k in source}
        add(source['task'], artifact, f'/rows/{index}', values,
            'controlled standalone native chart/operator comparison; no complete acoustic workflow claim' if controlled else 'standalone native correctness/resource comparison; contended diagnostic timings do not support promotion',
            {**source.get('missing_metrics_reason', {}),
             'speedup': 'Controlled primary timing unavailable; contended observations remain only in the task artifact.'})

for index, source in enumerate(load('b4-results.json')['rows']):
    add('B4', 'b4-results.json', f'/rows/{index}', {
        **{k: source[k] for k in FIELDS if k in source},
        'scope_metadata': {k: v for k, v in source.items() if k.endswith('_scope') or k in ['historical', 'quadrature_generation', 'preparation_policy', 'raw_artifact', 'case', 'fixture_hash', 'parameter_hash']},
    }, source.get('decision', 'bounded preconditioner study'), source.get('null_reasons'))

if (HERE / 'b5-canonical-results.json').exists():
    for index, source in enumerate(load('b5-canonical-results.json')['rows']):
        add('B5', 'b5-canonical-results.json', f'/rows/{index}', {
            **{k: source[k] for k in FIELDS if k in source},
            'scope_metadata': {k: v for k, v in source.items() if k.endswith('_scope') or k == 'parameter_hash'},
            'original_artifact': source['artifact'],
            'original_artifact_sha256': source['artifact_sha256'],
        }, source.get('independent_residual_scope') or source['decision'], source.get('missing_metrics_reason'))

if (HERE / 'b5-physical-workflow.json').exists():
    source = load('b5-physical-workflow.json')
    summary = load('b5-physical-summary.json')
    samples = [r for r in source['rows'] if not r['warmup'] and r['arm'] == 'packed_block']
    comparison = summary['comparison']
    add('B5', 'b5-physical-workflow.json', '/rows (packed_block, warmup=false)', {
        **{k: source.get(k) for k in ['geometry_hash', 'formulation', 'basis', 'geometry_order', 'dtype', 'N', 'nrhs', 'frequency_count']},
        'commit': load('b5-physical-runs.json')['commit'], 'backend': 'native CUDA',
        'kD': source['kD_exact_sphere'], 'method': 'packed block GMRES, Jacobi',
        'solver_tolerance': 1e-8, 'setup_ms': source['candidate_setup_ms'],
        'solve_ms': median(samples, 'solve_download_ms'),
        'certification_ms': median(samples, 'certification_ms'),
        'field_ms': median(samples, 'field_ms'), 'total_ms': comparison['candidate_median_ms'],
        'independent_residual_scope': summary['scope'],
        'field_error': summary['maximum_field_error'], 'speedup': comparison['speedup'],
        'uncertainty': {'bootstrap95': comparison['bootstrap95_speedup'], 'method': comparison['bootstrap']},
        'baseline_id': comparison['baseline'],
        'decision': 'controlled combined packed-operator/block-solver gain; best packed scalar comparison is separate',
        'launches': median(samples, 'launches'), 'syncs': median(samples, 'syncs'),
    }, summary['scope'], {'peak_device_bytes': 'Combined pool peak cannot establish per-arm VRAM savings.'})

if (HERE / 'b6-workflow-summary.json').exists():
    for case in load('b6-workflow-summary.json')['cases']:
        artifact = Path(case['artifact']).name
        source = load(artifact)
        guard_path = artifact + '.guard.json'
        guard = load(guard_path)
        samples = [s for s in source['warm'] if s['arm'] == 'prepared']
        if not samples:
            samples = [s for s in source['cold'] if s['arm'] == 'prepared']
        ratio = case.get('total_ms', {}).get('candidate_over_baseline')
        ratio_ci = case.get('total_ms', {}).get('paired_bootstrap95_ratio')
        add('B6', artifact, '/warm prepared (or cold diagnostic if no warm samples)', {
            'commit': guard['source_commit'], 'geometry_hash': source['geometry_hash'],
            'formulation': 'exterior Cauchy radiation from prescribed monopole normal velocity',
            'basis': 'constant discontinuous Tri3', 'geometry_order': 1,
            'backend': 'native CUDA', 'dtype': 'c64', 'N': source['N'],
            'target_distance_summary': {'mode': source['mode'], 'receiver_geometry': source.get('receiver_geometry'), 'count': source['receivers']},
            'method': 'prepared adaptive receiver field', 'nrhs': 1, 'frequency_count': 1,
            'setup_ms': source['prepared_setup_ms'],
            **{key: median(samples, key) for key in ['solve_ms', 'field_ms', 'total_ms', 'launches', 'syncs']},
            'represented_residual': max(s['relative_residual'] for s in samples),
            'field_error': max(s['physical_error'] for s in samples),
            'baseline_id': source.get('baseline_arm', 'legacy7'),
            'speedup': 1 / ratio if ratio and case['timing_guard_passed'] else None,
            'uncertainty': {'speedup95': [1 / ratio_ci[1], 1 / ratio_ci[0]],
                            'scope': 'inverse of task paired-bootstrap candidate/baseline total-time ratio'} if ratio_ci and case['timing_guard_passed'] else None,
            'decision': 'passes measured far-only prepared-workflow gate; no automatic dispatch change' if case['total_workflow_gate'] else 'no whole-workflow promotion: timing or physical gate fails',
            'scope_metadata': {'comparison': source.get('comparison'), 'guard': guard_path,
                               'timing_admissible': guard['timing_admissible'],
                               'sample_scope': 'warm' if source['warm'] else 'single cold diagnostic'},
        }, 'receiver workflow with analytic outgoing monopole reference; loaded/single-trial observations are not speedup evidence', source.get('missing_metrics'))

for artifact in sorted(HERE.glob('b6-sphere-*-diagnostic.json')):
    source = load(artifact.name)
    guard = load(artifact.name + '.guard.json')
    for index, sample in enumerate(source['rows']):
        add('B6', artifact.name, f'/rows/{index}', {
            'commit': guard['source_commit'], 'formulation': 'exterior ' + source['boundary'] + ' sphere scattering',
            'basis': 'constant discontinuous Tri3', 'geometry_order': 1,
            'backend': 'native CUDA field', 'dtype': 'c64', 'N': source['N'],
            'kD': 2 * source['ka'], 'nrhs': 1, 'frequency_count': 1,
            'method': 'prepared adaptive receiver field',
            'target_distance_summary': {k: v for k, v in sample.items() if 'distance' in k or 'offset' in k or k == 'radius'},
            'field_error': sample['relative_scattered_pressure_error'],
            'decision': 'physical field target passes' if sample['physical_pass'] else 'no-go: physical field target fails',
        }, 'independent analytic scattered sphere field per target-distance group; no performance comparison')

for artifact in sorted(HERE.glob('b7-highfreq-scattered-s*.json')):
    source = load(artifact.name)
    provenance = load('b7-highfreq-scattered-all-runs.json')
    add('B7', artifact.name, '/', {
        **{k: source.get(k) for k in FIELDS if k in source},
        'commit': provenance['commit'], 'frequency_count': 1, 'nrhs': 1,
        'field_error': source['field_relative_l2_error'],
        'solve_ms': source['solve_including_optional_full_certification_ms'],
        'certification_ms': source['sampled_certification_ms'],
    }, 'single bounded physical refinement diagnosis under external GPU load; timings inadmissible for promotion', {
        'peak_device_bytes': 'Retained pool bytes are measured; whole-driver peak is not instrumented.',
    })

if (HERE / 'b7-highfreq-scattered-all-runs.json').exists():
    provenance = load('b7-highfreq-scattered-all-runs.json')
    for index, source in enumerate(provenance['rows']):
        if source['state'] == 'terminal' and source['exit_code'] != 0:
            add('B7', 'b7-highfreq-scattered-all-runs.json', f'/rows/{index}', {
                'commit': provenance['commit'], 'N': 20 * 4 ** source['case'][0],
                'kD': source['case'][1], 'backend': 'native CUDA',
                'method': 'explicit packed Hmatrix, bounded physical refinement',
                'nrhs': 1, 'frequency_count': 1,
                'decision': source.get('resource_limit', 'nonzero process exit; no certified result'),
            }, 'bounded compressed-only case did not finish; no numerical result, time promotion, or idle-capacity conclusion')

c1 = load('b7-c1-summary.json')
for section in ['corrected', 'nonsmooth', 'mapped_quad4']:
    for item in c1[section]:
        source = load(item['artifact'])
        add('C1', item['artifact'], '/', {
            **{k: source.get(k) for k in FIELDS if k in source},
            'method': source['formulation'], 'nrhs': 1, 'frequency_count': 1,
            'field_error': source['field_relative_l2_error'],
            'independent_residual_scope': 'Analytic Mie or manufactured exterior-field reference; not an independent matrix residual',
            'decision': 'physical field target passes for this discretization' if source['physical_accuracy_pass'] else 'no-go: frozen physical field target fails',
        }, 'bounded discretization/geometry refinement, single-trial costs; no performance promotion')

# This is an evidence index, not a completion claim. Dedicated task summaries
# retain richer nested data and all historical failed/contaminated attempts.
artifacts = []
for path in sorted(HERE.rglob('*')):
    volatile = '__pycache__' in path.parts or path.suffix in ['.pyc', '.pyo']
    if path.is_file() and not volatile and path.name not in ['results.json', 'results.csv', 'artifact-index.json']:
        artifacts.append({'path': str(path.relative_to(HERE)), 'bytes': path.stat().st_size, 'sha256': sha(path)})
audit_path = HERE / 'b7-review-requirements.json'
audit = load(audit_path.name) if audit_path.exists() else {}
gates_path = HERE / 'b7-final-gates.json'
gates = load(gates_path.name) if gates_path.exists() else {}
completion_proven = (audit.get('final_completion_proven') is True
                     and gates.get('state') == 'passed'
                     and all(item['state'] == 'proven' for item in audit.get('items', []) if item.get('required')))
header = {
    'schema': 'sonium.cuda2-bem.results/v1',
    'validated_source_sha256': gates.get('current_source_sha256'),
    'validation_revisions': {p['phase']: p.get('source_commit') for p in gates.get('phases', [])},
    'normalizer_sha256': sha(Path(__file__)),
    'completion_proven': completion_proven,
    'requirement_audit': audit_path.name,
    'execution_gates': gates_path.name,
    'scope': 'Normalized baseline, B1/B2/B3/B4/B5/B6, C1 and corrected high-frequency studies. Richer conditional prototypes and all historical attempts remain linked in artifact-index.json; final integration gates and complete requirement reconciliation remain separate.',
    'null_policy': 'Every absent Gate D field is null with a scope-specific reason; retained/coexisting bytes are never renamed peak VRAM.',
    'rows': rows,
}
(HERE / 'results.json').write_text(json.dumps(header, indent=2, allow_nan=False) + '\n')
with (HERE / 'results.csv').open('w', newline='') as output:
    columns = ['id'] + FIELDS + ['artifact', 'source_pointer', 'evidence_scope', 'scope_metadata', 'null_reasons']
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction='ignore')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in row.items()})
(HERE / 'artifact-index.json').write_text(json.dumps({'schema': 'sonium.cuda2-bem.artifacts/v1', 'artifacts': artifacts}, indent=2) + '\n')
print(f'{len(rows)} normalized rows; {len(artifacts)} hashed artifacts; completion_proven={completion_proven}')
