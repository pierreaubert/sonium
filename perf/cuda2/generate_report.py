#!/usr/bin/env python3
"""Build the CUDA2 evidence index without inventing unavailable measurements."""
import hashlib
import json
import pathlib
import re
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = {
    'p2-summary.json': ('P2', '2718379'),
    'p2-boundary-summary.json': ('P2', '2718379'),
    'p2-vector-results.json': ('P2-A', None),
    'p2-safe-graphs-results.json': ('P2-safe', '0e1c9fd'),
    'p3-final-summary.json': ('P3', 'aaa0205'),
    'p3-graphs-results.json': ('P3-graphs', '7d35c81'),
    'p4-results.json': ('P4', 'c4b5112'),
    'p4-dense-apply-results.json': ('P4/P6', '573ff33'),
    'p4-ir-results.json': ('P4-precision', None),
    'p5-results.json': ('P5', '966fa42'),
    'p5-bsr-results.json': ('P5', 'f250dc8'),
    'p6-results.json': ('P6', '7188fe2'),
    'p7-v3-summary.json': ('P7', 'deefc56'),
    'p7-v3-reuse-summary.json': ('P7-reuse', 'deefc56'),
}
FIELDS = '''task_id commit fixture_hash device dtype arithmetic_mode shape nnz nrhs preconditioner tolerance timing_scope setup_ms solve_ms refresh_ms iterations termination true_relative_residual backward_error peak_bytes launches host_syncs h2d_bytes d2h_bytes baseline_id speedup uncertainty decision'''.split()
REVISION = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()

def first(row, *keys):
    return next((row[key] for key in keys if row.get(key) is not None), None)

def raw_context(source):
    name = first(source, 'raw_artifact', 'raw_samples', 'source')
    if not isinstance(name, str):
        return {}
    path = pathlib.Path(name)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        path = HERE / pathlib.Path(name).name
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    if isinstance(data, dict) and isinstance(data.get('rows'), list):
        choices = [row for row in data['rows']
                   if (not source.get('dtype') or row.get('dtype') == source['dtype'])
                   and (not source.get('family') or row.get('family') == source['family'])]
        return choices[0] if len(choices) == 1 else {}
    return data if isinstance(data, dict) else {}

def normalize(source, artifact, task, revision):
    context = raw_context(source)
    row = {key: source.get(key) for key in FIELDS}
    row.update(task_id=task, commit=source.get('commit') or revision or REVISION,
               source_artifact=artifact, reported_metrics=source)
    for key in ('fixture_hash', 'dtype', 'arithmetic_mode', 'nnz', 'preconditioner', 'tolerance', 'termination'):
        if row[key] is None:
            row[key] = context.get(key)
    row['device'] = first(source, 'device', 'backend') or ('CPU' if artifact.startswith(('p6-', 'p5-bsr')) else 'NVIDIA RTX PRO 6000 Blackwell')
    row['dtype'] = row['dtype'] or ('f64' if task.startswith('P2') else None)
    row['shape'] = source.get('shape') or ([source['n'], source['n']] if 'n' in source else None)
    row['nrhs'] = source.get('nrhs', 1)
    row['solve_ms'] = first(source, 'candidate_median_ms', 'median_ms', 'solve_ms')
    row['setup_ms'] = first(source, 'candidate_setup_ms', 'setup_ms')
    if row['setup_ms'] is None:
        row['setup_ms'] = first(context, 'candidate_preparation_ms', 'candidate_setup_ms')
    row['true_relative_residual'] = first(source, 'true_relative_residual', 'maximum_true_relative_residual')
    row['baseline_id'] = source.get('baseline_id') or 'matched baseline in source_artifact/raw_samples'
    row['timing_scope'] = first(source, 'timing_scope', 'scope', 'operation')
    ci = first(source, 'speedup_ci95', 'speedup_bootstrap_95pct', 'paired_bootstrap_95_ci')
    if not ci and isinstance(source.get('uncertainty'), dict):
        ci = first(source['uncertainty'], 'paired_bootstrap_95pct', 'speedup_95_ci', 'speedup_95pct', 'interval')
    row['uncertainty'] = {'ci95': ci, 'method': source.get('uncertainty')} if ci else source.get('uncertainty')
    samples = [sample for sample in context.get('samples', []) if sample.get('round', -1) > 0
               and (sample.get('candidate') is True or sample.get('path') == 'candidate'
                    or (source.get('mode') and sample.get('mode') == source['mode']))]
    if samples:
        for key in ('true_relative_residual', 'backward_error'):
            if row[key] is None and all(key in sample for sample in samples):
                row[key] = max(sample[key] for sample in samples)
        if row['iterations'] is None:
            counts = sorted({sample['iterations'] for sample in samples if 'iterations' in sample})
            row['iterations'] = counts if counts else None
        row['timing_scope'] = row['timing_scope'] or samples[0].get('timing_scope')
        row['termination'] = row['termination'] or samples[0].get('termination')
    if isinstance(source.get('candidate'), dict):
        metrics = source['candidate']
        row.update(setup_ms=metrics.get('preparation_ms'), solve_ms=metrics.get('cold_session_wall_ms'),
                   speedup=source.get('cold_session_wall_ratio'), iterations=metrics.get('total_iterations'),
                   true_relative_residual=metrics.get('max_true_relative_residual'),
                   backward_error=metrics.get('max_backward_error'), termination='certified repeated solves')
    if isinstance(row['iterations'], list) and len(row['iterations']) == 1:
        row['iterations'] = row['iterations'][0]
    # Backend counters count explicit submissions/copies. They do not establish
    # complete vendor-internal kernel launches or host synchronization counts.
    row['launches'] = None
    row['host_syncs'] = None
    row['automatic_dispatch_promoted'] = False
    row['effect'] = 'precision variant' if 'precision' in task else 'implementation/reuse; no new Krylov recurrence'
    if task == 'P7-reuse':
        row['arithmetic_mode'] = f"{row['dtype']} full precision; same public session operator and preconditioner"
        row['tolerance'] = row['tolerance'] if row['tolerance'] is not None else 1e-8
    row['median_time_reduction'] = 1 - 1 / row['speedup'] if row.get('speedup', 0) else None
    if task == 'P7-reuse':
        row['observed_time_reduction'] = row['median_time_reduction']
        row['median_time_reduction'] = None
    row['meets_measured_timing_gate'] = (row['median_time_reduction'] >= 0.1 and ci[0] > 1.0
                                        if ci is not None and row['median_time_reduction'] is not None else None)
    if artifact in ('p2-summary.json', 'p2-boundary-summary.json', 'p2-vector-results.json') and source.get('mode') == 'fused_device_scalars_graph':
        row['decision'] = 'historical single-thread full-capture prototype; superseded by private custom-only replay'
        row['superseded_by'] = 'p2-safe-graphs-results.json'
    row['null_reasons'] = {key: ('total vendor-internal activity unavailable; explicit counters remain in reported_metrics' if key in ('launches', 'host_syncs') else
                                  'not measured/not applicable in this scope; see source artifact and task report')
                           for key in FIELDS if row[key] is None}
    return row

rows = []
manifest = []
for name, (task, revision) in SOURCES.items():
    path = HERE / name
    data = json.loads(path.read_text())
    entries = data['rows'] if isinstance(data, dict) else data
    if not isinstance(entries, list) or not entries:
        raise ValueError(f'empty or unsupported report {name}')
    manifest.append({'artifact': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'rows': len(entries)})
    rows.extend(normalize(entry, name, task, revision) for entry in entries)

validation = json.loads((HERE / 'validation.json').read_text())
if not validation['verified_complete'] or any(check['exit_code'] != 0 for check in validation['checks']):
    raise ValueError('completion validation is missing or failed')
log = (HERE / 'logs/audit-cuda-tests.log').read_text()
groups = [tuple(map(int, match)) for match in re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored', log)]
if not groups or any(failed for _, failed, _ in groups):
    raise ValueError('missing or failing CUDA regression evidence')
changed = subprocess.check_output(['git', 'diff', '--name-only', 'eb67217..HEAD'], cwd=ROOT, text=True).splitlines()
source_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                 for name in changed if pathlib.Path(name).suffix in ('.rs', '.cu', '.cpp', '.toml') and (ROOT / name).is_file()}
source_hashes['Cargo.lock'] = hashlib.sha256((ROOT / 'Cargo.lock').read_bytes()).hexdigest()
result = {
    'schema': 'sonium.cuda2.report/v1',
    'source_revision': REVISION,
    'source_sha256': source_hashes,
    'base_revision': 'eb672174f9812e6dba24d040e50a41312c30e277',
    'temporary_directory': str(pathlib.Path.home() / 'tmp'),
    'temporary_policy': 'temp-policy.md',
    'physical_refresh': 'p7-physical-refresh.json',
    'workers': 8, 'concurrency': 'three implementation workers plus coordinator, in waves',
    'public_dispatch': {'mode': 'explicit opt-in; no default dispatch replacement', 'max_rows': 1024,
                        'admitted': ['f64 CG identity', 'f64/c64 GMRES identity', 'c64 GMRES ILU'],
                        'fallback': 'standard native CUDA on unsupported size/type/action or requested periodic residual checks',
                        'selected_graph_replay': False, 'selection_reason': 'private replay has no material incremental win'},
    'regression': {'suite_groups': len(groups), 'passed': sum(row[0] for row in groups), 'failed': 0,
                   'ignored': sum(row[2] for row in groups), 'log': 'logs/audit-cuda-tests.log',
                   'additional_current_public_checks': 'p7-v3-test.log; requested interval fallback and lifecycle tests'},
    'limitations': ['Nsight Compute hardware counters denied (ERR_NVGPUCTRPERM); no inferred occupancy/HBM/spill measurements',
                    'Unfiltered vendor cuSPARSE racecheck hazards also reproduce in unchanged baseline; not claimed passed',
                    'New custom kernel memcheck/synccheck and filtered race checks passed; see task logs',
                    'Dx/cuDSS unavailable; no mandatory new SDK or precision-changing production dispatch',
                    'Arm64 and cross-NUMA performance not measured; one exposed NUMA node',
                    'Cold setup matters: actual 1/10/100 session diagnostics differ from warm resident speedups',
                    'Cold-session repeat counts are diagnostic single trials, without promotion confidence intervals'],
    'conditional_decisions': 'conditional-decisions.md', 'validation': validation,
    'historical_note': 'Old full shared-stream PCG graph rows are explicitly superseded; final public results are P7 V3.',
    'artifacts': manifest, 'rows': rows,
}
(HERE / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
print(f'Indexed {len(rows)} comparison rows from {len(manifest)} reports')
