"""Audit complete LAW58 nodal accounting without certifying physical conservation."""
import argparse
import json
import math
from pathlib import Path

from diagnose_leak58_histories import CASE, read_run, sha

COMPONENTS = ['pressure', 'shell', 'type7', 'type11', 'support', 'wall']
ROOT = Path(__file__).resolve().parents[1]


def audit(job, baseline):
    names = set(json.loads((ROOT/'crates/sonium-qa/goldens/miniqa'/(CASE+'.json')).read_text())['channels']) - {'TIME STEP'}
    _, summary, path = read_run(job, names)
    _, _, original = read_run(baseline, names)
    if job.get('work_enabled') is not True or job['maximum_dt'] != baseline['maximum_dt']:
        raise ValueError('Matching complete original trajectory with work enabled required')
    if sha(path) != sha(original):
        raise ValueError('Work accounting changed the native trajectory')
    if summary.get('nodal_work_components') != COMPONENTS:
        raise ValueError('All six original nodal-work components required')
    work = summary['nodal_work']
    if work.get('steps') != summary['steps'] or summary['steps'] < math.ceil(40/job['maximum_dt'] - 1e-8):
        raise ValueError('Nodal work must cover every completed drift')
    vectors = [work[n] for n in ['kick_work', 'drift_work', 'kick_drift_difference']]
    if any(len(v) != 6 for v in vectors) or len(work['impulse']) != 6 or any(len(v) != 3 for v in work['impulse']) or len(work['momentum_change']) != 3:
        raise ValueError('Full nodal work or momentum coverage changed')
    scalars = [x for v in vectors for x in v] + [x for v in work['impulse'] for x in v] + work['momentum_change'] + [work[n] for n in ['kinetic_change', 'worst_local_kinetic_defect', 'worst_local_impulse_defect']]
    if any(not math.isfinite(v) for v in scalars):
        raise ValueError('Nonfinite nodal accounting')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    kinetic = lambda r: r['kinetic_translation'] + r['kinetic_rotation']
    defects = dict(kinetic=work['kinetic_change'] - math.fsum(work['kick_work']),
        kinetic_endpoint=work['kinetic_change'] - (kinetic(rows[-1]) - kinetic(rows[0])),
        quadrature=[work['kick_work'][i] - work['drift_work'][i] - work['kick_drift_difference'][i] for i in range(6)],
        impulse=[work['momentum_change'][i] - math.fsum(v[i] for v in work['impulse']) for i in range(3)],
        momentum_endpoint=[work['momentum_change'][i] - (rows[-1]['momentum'][i] - rows[0]['momentum'][i]) for i in range(3)])
    values = [defects['kinetic'], defects['kinetic_endpoint']] + defects['quadrature'] + defects['impulse'] + defects['momentum_endpoint']
    # Algebraic identities only. This is not the full-model physical energy gate.
    if max(map(abs, values)) > 1e-10 or max(work['worst_local_kinetic_defect'], work['worst_local_impulse_defect']) > 1e-12:
        raise ValueError('Independent nodal accounting does not close')
    return dict(case=CASE, full_case_qualified=False, physical_work_certified=False,
        nodal_accounting_passed=True, bit_identical_full_trajectory=True, steps=work['steps'],
        samples=len(rows), physical_histories=36, defects=defects, work=work,
        artifact_sha256={str(p):sha(p) for p in [path, original]}, job=job, baseline=baseline,
        scope='All physical nodes, translational/rotational kinetics, six independently evaluated force/projection impulses and actual drifts through END40. Kinetic accounting closure alone does not certify shell/contact/gas conservation, temporal convergence or case parity.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['job', 'baseline', 'output']: p.add_argument(name, type=Path)
    a = p.parse_args()
    result = audit(json.loads(a.job.read_text()), json.loads(a.baseline.read_text()))
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print({k:result[k] for k in ['steps', 'samples', 'nodal_accounting_passed', 'full_case_qualified']})
