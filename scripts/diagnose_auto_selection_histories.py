"""Audit complete native auto-selection histories and independent work without promotion."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from audit_auto_selection_runtime import canonical, PIN, REFERENCE, STARTER, ENGINE, FIXTURE, audit as runtime_audit
from diagnose_qbat_transient import budget, series

CASE = 'AMS/auto_element_selection'
DIRECTORY = REFERENCE.parent
REFINEMENT = DIRECTORY/'source_refinement_validation_v5.json'
ORIGINAL_REFERENCE_SHA = '7c646e748a6b3a4b719091fd90c68c81f8919117374430b5dce12785e9a221d2'
REFINEMENT_SHA = '54f18c84e82b043b7e773783643eb46732eb1405ef4fa0066849cf49eecdd53d'
DENSE_REFINEMENT = DIRECTORY/'source_dense_refinement_validation_v1.json'
DENSE_REFINEMENT_SHA = '20968470de682415d2f8c997b2586e27981c113fb7838a29b771492b4d91e677'
FINER_REFINEMENT = DIRECTORY/'source_dense_refinement_validation_v2.json'
FINER_REFINEMENT_SHA = 'ef68747faf0749b0c220db47f0a408206cb1e63ce18648661cf06d4848f6d908'
DENSE_V3 = DIRECTORY/'source_dense_refinement_validation_v3.json'
DENSE_V3_SHA = '9563c37dae17e12c02ae25d6b2590971c9aac7645fedb638ebca54a62dc40d4e'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def source(path):
    if sha(REFINEMENT) != REFINEMENT_SHA:
        raise ValueError('Admitted source-refinement proof changed')
    proof = json.loads(REFINEMENT.read_text())
    if (proof['case'] != CASE or proof['source_convergence_passed_histories'] != 175
            or proof['physical_histories'] != 175):
        raise ValueError('All175 audited original-source refinements required')
    allowed = {ORIGINAL_REFERENCE_SHA}
    allowed.update(j['reference_artifact_sha256'] for j in proof['jobs'])
    for proof_path, proof_sha in [(DENSE_REFINEMENT, DENSE_REFINEMENT_SHA),
                                  (FINER_REFINEMENT, FINER_REFINEMENT_SHA), (DENSE_V3, DENSE_V3_SHA)]:
        if sha(proof_path) != proof_sha:
            raise ValueError('Admitted dense source-refinement proof changed')
        dense = json.loads(proof_path.read_text())
        if (dense['case'] != CASE or dense['source_convergence_passed_histories'] != 175
                or dense['physical_histories'] != 175):
            raise ValueError('All175 dense source histories must converge')
        allowed.update(j['reference_artifact_sha256'] for j in dense['jobs'])
    digest = sha(path)
    if digest not in allowed:
        raise ValueError('Source is not an audited original-physical reference')
    with gzip.open(path, 'rt') as f:
        doc = json.load(f)
    meta = doc['meta']
    if digest == ORIGINAL_REFERENCE_SHA:
        # The original archive predates termination metadata. Its later observer
        # rerun proves normal END and preserves every timestamp and channel value.
        with gzip.open(FIXTURE, 'rt') as f:
            fixture = json.load(f)
        runtime_audit(fixture, doc)
        meta = fixture['history']['meta']
    if (doc['case'] != CASE or meta['engine_commit'] != PIN or not meta['normal_termination']
            or meta['threads'] != 1 or meta['np'] != 1 or meta.get('decimation') is not None
            or meta['deck_sha256']['starter'] != STARTER):
        raise ValueError('Changed original source physical identity or completion')
    values = {k: (doc['time'], v) for k, v in canonical(doc).items() if k != 'TIME STEP'}
    if len(values) != 175 or doc['time'][0] != 0. or not .0149 <= doc['time'][-1] <= .015:
        raise ValueError('Incomplete original source histories')
    for value in values.values():
        series(*value)
    return values


def native(path, names):
    job = json.loads(path.read_text())
    if (job['case'] != CASE or job['end'] != .015 or job['factor'] != .7
            or job['physical_histories'] != 175 or job.get('complete') is not True
            or job.get('normal_exit') != 0 or job['source_response_drives_motion'] is not False
            or job['full_case_qualified'] is not False or job['physical_work_certified'] is not False
            or job['executed_input_sha256'] != {'original_starter.rad': STARTER, 'original_engine.rad': ENGINE}):
        raise ValueError('Complete original-scope native job required')
    if sha(Path(job['executable'])) != job['executable_sha256'] or sha(Path(job['history'])) != job['history_sha256']:
        raise ValueError('Native executable/history identity changed')
    snapshot = Path(job['executable']).parent/'snapshot'
    required = {'Cargo.lock', 'Cargo.toml', 'crates/sonium-qa/Cargo.toml',
                'crates/sonium-qa/examples/miniqa_auto_selection_dynamics.rs',
                'crates/sonium-qa/bin/support/auto_selection_dynamics.rs',
                'crates/sonium-qa/bin/support/auto_selection_history.rs',
                'crates/sonium-qa/bin/support/auto_selection_work.rs'}
    hashes = job.get('source_sha256', {})
    if not required <= set(hashes) or any(
            Path(name).is_absolute() or '..' in Path(name).parts
            or not (snapshot/name).is_file() or sha(snapshot/name) != digest
            for name, digest in hashes.items()):
        raise ValueError('Native frozen source snapshot changed or incomplete')
    summary = json.loads(Path(job['summary']).read_text())
    if (summary['time'] != .015 or summary['nodes'] != 786 or summary['shells'] != 322 or summary['springs'] != 7
            or summary['physical_histories'] != 175 or summary['physical_input_only'] is not True
            or summary['source_response_drives_motion'] is not False
            or summary['force_epochs'] != summary['steps']+1 or summary['work_audit']['epochs'] != summary['force_epochs']
            or summary['maximum_dt'] != job['maximum_dt'] or summary['target'] != job['target']
            or summary['factor'] != .7 or summary['output_interval'] != job['output_interval']):
        raise ValueError('Native physical scope, every-epoch work, or completion changed')
    if (job.get('level') not in ['original', 'coarse', 'fine', 'finest']
            or any(not math.isfinite(job[k]) or job[k] <= 0.
                   for k in ['maximum_dt', 'target', 'output_interval'])
            or summary['steps'] <= 0):
        raise ValueError('Invalid native controls or level')
    with Path(job['history']).open() as f:
        rows = [json.loads(line) for line in f]
    if (len(rows) != summary['samples'] or rows[0]['time'] != 0. or rows[-1]['time'] != .015
            or rows[-1].get('final_force_epoch') is not True or rows[-1]['cycle'] != summary['steps']
            or any(set(r['channels']) != set(names) for r in rows)
            or any(not math.isfinite(r['dt']) or r['dt'] <= 0. or r['dt'] > job['maximum_dt']*(1.+1e-12) for r in rows)
            or any(a['cycle'] >= b['cycle'] for a, b in zip(rows, rows[1:]))):
        raise ValueError('Incomplete native all175 history coverage or END observation')
    if job['level'] in ['coarse', 'fine', 'finest'] and (
            summary['maximum_executed_dt'] != job['maximum_dt']
            or summary['active_cap_steps'] < summary['steps']-1):
        raise ValueError('Native timestep cap was not actively refined')
    values = {k: ([r['time'] for r in rows], [r['channels'][k] for r in rows]) for k in names}
    for value in values.values():
        series(*value)
    work = summary['work_audit']
    if (not math.isfinite(work['peak_external']) or work['peak_external'] <= 0.
            or any(not math.isfinite(work[k]) or work[k] < 0. for k in ['field_work', 'local_kinetic', 'cumulative_kinetic'])):
        raise ValueError('Invalid independent physical-work audit')
    return values, job, summary


def compare(a, b, relative):
    if set(a) != set(b) or len(a) != 175:
        raise ValueError('All175 original physical histories required')
    values = {k: budget(a[k], b[k], relative) for k in sorted(a)}
    return dict(passed_histories=sum(v <= 1. for v in values.values()), physical_histories=175, budgets=values)


def audit(job_path, sources, against_native=None):
    references = [(p, source(p)) for p in sources]
    if not references:
        raise ValueError('At least one audited source required')
    observed, job, summary = native(job_path, references[0][1])
    results = {str(p): compare(observed, ref, .01) for p, ref in references}
    convergence = None
    if against_native:
        other, fine_job, _ = native(against_native, observed)
        if ([job['level'], fine_job['level']] not in [['coarse', 'fine'], ['fine', 'finest']]
                or job['maximum_dt'] != 2.*fine_job['maximum_dt'] or job['target'] != fine_job['target']
                or job['executable_sha256'] != fine_job['executable_sha256']
                or job['source_sha256'] != fine_job['source_sha256']):
            raise ValueError('Native cap alone must halve at a fixed AMS target')
        convergence = compare(observed, other, .001)
    thresholds = dict(field_work=1e-4, local_kinetic=1e-10, cumulative_kinetic=1e-9)
    return dict(case=CASE, full_case_qualified=False, physical_work_certified=False,
                native_job=str(job_path), comparisons=results, native_convergence=convergence,
                work_audit=summary['work_audit'], work_passed={k: summary['work_audit'][k] <= v for k, v in thresholds.items()},
                scope='All175 full-END physical histories: exact union-knot RMS,1% cross/0.1% native temporal +1e-8 absolute. Independent every-force-epoch constrained kinetic and constitutive-field work, including END. Source convergence and permanent case registration remain separate.')


def suite(paths, dense=False):
    """Require the original run, both true refinements, all crosses and work."""
    if len(paths) != 3:
        raise ValueError('Original, coarse and fine native jobs required')
    original = source(REFERENCE)
    reference_names = (['source_dense_v2_fine_reference.json.gz', 'source_dense_v3_fine_reference.json.gz']
                       if dense else ['source_v4_fine_reference.json.gz', 'source_v5_fine_reference.json.gz'])
    refs = [source(DIRECTORY/name) for name in reference_names]
    runs = [native(p, original) for p in paths]
    jobs = [r[1] for r in runs]
    pair = ([j['level'] for j in jobs[1:]], [j['maximum_dt'] for j in jobs[1:]])
    allowed_pairs = [(['coarse', 'fine'], [1e-8, 5e-9])]
    if dense:
        allowed_pairs = [(['coarse', 'fine'], [1.25e-9, 6.25e-10]),
                         (['fine', 'finest'], [6.25e-10, 3.125e-10])]
    if (jobs[0]['level'] != 'original' or pair not in allowed_pairs
            or jobs[0]['maximum_dt'] != 1e-4 or jobs[0]['target'] != 3e-7
            or any(j['target'] != 1.875e-8 for j in jobs[1:])
            or (dense and [j['output_interval'] for j in jobs] != [1e-4, 1e-6, 1e-6])
            or any(j['executable_sha256'] != jobs[0]['executable_sha256']
                   or j['source_sha256'] != jobs[0]['source_sha256'] for j in jobs[1:])):
        raise ValueError('Same frozen native model with original and matching refined controls required')
    comparisons = {
        'original_controls': compare(runs[0][0], original, .01),
        'source_convergence': compare(refs[0], refs[1], .01),
        'native_convergence': compare(runs[1][0], runs[2][0], .001),
    }
    for i in range(2):
        for j in range(2):
            comparisons[f'native_{i}_source_{j}'] = compare(runs[i+1][0], refs[j], .01)
    thresholds = dict(field_work=1e-4, local_kinetic=1e-10, cumulative_kinetic=1e-9)
    work = {job['level']: dict(values=summary['work_audit'],
            passed={k: summary['work_audit'][k] <= v for k, v in thresholds.items()})
            for _, job, summary in runs}
    passed = (all(c['passed_histories'] == 175 for c in comparisons.values())
              and all(all(w['passed'].values()) for w in work.values()))
    return dict(case=CASE, full_case_qualified=False, physical_work_certified=False,
                passed_all_checks=passed, comparisons=comparisons, work=work,
                native_jobs=[str(p) for p in paths],
                native_levels=[j['level'] for j in jobs],
                artifact_sha256={str(p): sha(p) for p in paths},
                diagnostic_sha256=sha(Path(__file__)),
                scope='All1225 history budgets and9 independent work budgets. '
                      'Original49 inventory unchanged. Fresh permanent QA gate and registration remain separate.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('job', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--source', type=Path, action='append')
    p.add_argument('--against-native', type=Path)
    p.add_argument('--suite', action='store_true', help='Read original and two consecutive admitted native refinements')
    p.add_argument('--dense', action='store_true', help='Use admitted dense sources and the deeper native pair')
    a = p.parse_args()
    if a.suite:
        d = suite([Path(path) for path in json.loads(a.job.read_text())['jobs']], dense=a.dense)
    else:
        if a.dense:
            p.error('--dense requires --suite')
        d = audit(a.job, a.source or [], a.against_native)
    a.output.write_text(json.dumps(d, indent=2, allow_nan=False)+'\n')
    print({k: v['passed_histories'] for k, v in d['comparisons'].items()}, 'of175; no case qualification')
