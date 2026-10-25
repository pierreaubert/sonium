#!/usr/bin/env python3
"""Report terminal high-frequency accuracy outcomes without promoting timings."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
manifest = HERE / 'b7-highfreq-scattered-all-runs.json'
runs = json.loads(manifest.read_text())
if runs.get('state') != 'terminal' or len(runs['rows']) != 7:
    raise SystemExit('all seven bounded cases must be terminal before summarizing')
rows = []
for run in runs['rows']:
    row = {'case': run['case'], 'exit_code': run['exit_code'],
           'elapsed_seconds': run['elapsed_seconds'], 'timing_promotable': False}
    if run['exit_code'] == 0:
        path = HERE / run['artifact']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == run['artifact_sha256']
        source = json.loads(path.read_text())
        row.update({key: source[key] for key in [
            'N', 'kD', 'kh_summary', 'field_relative_l2_error', 'field_max_absolute_error_pa',
            'represented_residual', 'full_independent_residual', 'sampled_independent_residual',
            'independent_residual_scope', 'low_rank_blocks', 'compression_ratio',
            'physical_accuracy_pass', 'decision', 'reference_terms_relative_change',
            'reference_precision_relative_change']})
        row['artifact'] = run['artifact']
        row['artifact_sha256'] = run['artifact_sha256']
    else:
        row.update(N=20 * 4 ** run['case'][0], kD=run['case'][1],
                   physical_accuracy_pass=None,
                   decision='no-go: bounded experiment did not produce a certified physical result',
                   reason=run.get('resource_limit', 'nonzero process exit; inspect preserved stderr'))
    rows.append(row)
summary = {
    'schema': 'sonium.cuda2-bem.high-frequency-summary/v1',
    'manifest': manifest.name,
    'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
    'measurement_commit': runs['commit'],
    'scope': 'Fixed-points-per-wavelength growth and separate fixed-kD50 refinement; single cold numerical diagnostics, no speed promotion.',
    'physical_target': runs['physical_target'], 'operator_residual_target': runs['sampled_residual_target'],
    'rows': rows,
    'reference_scope': 'Independent scattered-only high-precision Mie series. Original total-field truncation failure is a separate historical reference attempt.',
    'capacity_scope': 'The declared 600s per-case cap is an experimental resource bound, not proof of idle-device hardware infeasibility. External-load runs cannot support time comparisons.',
    'decision': 'No automatic high-frequency admission or representation change. Preserve the frozen field target and report failures/resource limits.',
}
(HERE / 'b7-highfreq-summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
text = ['# High-frequency and fixed-points-per-wavelength diagnosis', '', summary['scope'], '',
        '| N | kD | Field relative L2 error | Independent residual | Outcome |',
        '|---:|---:|---:|---:|---|']
for row in rows:
    field = f"{100 * row['field_relative_l2_error']:.4f}%" if 'field_relative_l2_error' in row else 'unavailable'
    residual = row.get('full_independent_residual')
    label = 'full'
    if residual is None:
        residual = row.get('sampled_independent_residual')
        label = '32 sampled rows'
    check = f'{residual:.3e} ({label})' if residual is not None else 'unavailable'
    outcome = 'passes physical target' if row['physical_accuracy_pass'] else 'fails physical target' if row['physical_accuracy_pass'] is False else row['reason']
    text.append(f"| {row['N']} | {row['kD']} | {field} | {check} | {outcome} |")
text += ['', 'A small linear residual does not imply a resolved physical field. The first four rows keep kD doubling while N quadruples; measured kh distributions remain in the raw records. The last three keep kD50 and refine geometry/basis. No coarse or accuracy-failing row is used to justify a speedup.', '', summary['reference_scope'], '', summary['capacity_scope'], '', summary['decision'], '']
(HERE / 'b7-highfreq.md').write_text('\n'.join(text))
print(f'{len(rows)} terminal cases summarized; no timing promotion')
