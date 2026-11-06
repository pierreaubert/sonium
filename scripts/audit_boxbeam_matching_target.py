"""Audit complete matching-target BOXBEAM runs without case qualification."""
import argparse
import json
from pathlib import Path

from audit_boxbeam_full_work import audit as work_audit
from diagnose_boxbeam_histories import baseline, native
from diagnose_boxbeam_source import GOLD, load as source
from diagnose_qbat_transient import budget, sha

PROOF = GOLD/'source_convergence_0p00000146484375_0p000000732421875.json'
PROOF_SHA = 'd5c06b24fe824791f59e4fa991a97604454e947981c21b47df0d19140f877d84'
CAPS = [1.46484375e-6,7.32421875e-7]


def controls(jobs):
    if (len(jobs) != 2 or [j.get('level') for j in jobs] != ['coarse','fine']
            or [j.get('maximum_dt') for j in jobs] != CAPS
            or any(j.get('target') != CAPS[0] or j.get('factor') != .67
                   or j.get('native_tolerance') != 1e-11 or j.get('end') != 8.01
                   or j.get('work_enabled') is not True
                   or j.get('source_response_drives_motion') is not False
                   or j.get('full_case_qualified') is not False
                   or j.get('physical_work_certified') is not False for j in jobs)
            or jobs[0].get('files') != jobs[1].get('files')
            or jobs[0].get('executable_sha256') != jobs[1].get('executable_sha256')):
        raise ValueError('Matching frozen original BOXBEAM model and independently halved native caps required')


def completed(job):
    if job.get('complete') is not True or job.get('normal_exit') != 0:
        raise ValueError('Normally completed original native trajectory required')
    snapshot = Path(job['snapshot'])
    for group in ['files','input_sha256']:
        for name,digest in job[group].items():
            path = Path(name)
            if path.is_absolute() or '..' in path.parts or sha(snapshot/path) != digest:
                raise ValueError('Frozen executed source or physical input changed')
    if sha(Path(job['executable'])) != job['executable_sha256']:
        raise ValueError('Executed native executable changed')
    text = Path(job['log']).read_text()
    if 'SUCCESS: all37 independent BOXBEAM history observations' not in text:
        raise ValueError('Successful full native history completion required')
    summary,_ = json.JSONDecoder().raw_decode(text)
    if (abs(summary.get('time',0.)-8.01)>1e-9 or summary.get('target') != job['target']
            or summary.get('maximum_dt') != job['maximum_dt']
            or summary.get('physical_histories') != 37 or summary.get('samples') != 801):
        raise ValueError('Complete original physical history and controls required')
    history = Path(job['history'])
    digest = sha(history)
    if job.get('history_sha256',digest) != digest or job.get('summary',summary) != summary:
        raise ValueError('Recorded completed native artifacts changed')
    # The launch record names work_enabled and full repository-relative inputs.
    # Normalize that schema only after checking the frozen executed artifacts.
    return dict(job,summary=summary,history_sha256=digest,work_observation=True,
                executed_input_sha256={Path(n).name:h for n,h in job['input_sha256'].items()})


def audit(path):
    jobs = json.loads(path.read_text())['runs']
    controls(jobs)
    original = baseline()
    observed,work = [],{}
    for job in jobs:
        normalized = completed(job)
        history = Path(job['history'])
        observed.append(native(history,normalized,original))
        work[job['level']] = work_audit(history,normalized)
    if sha(PROOF) != PROOF_SHA:
        raise ValueError('Admitted complete source convergence proof changed')
    proof = json.loads(PROOF.read_text())
    if (proof['passed_histories'] != 37 or proof['physical_histories'] != 37
            or proof['target_timesteps'] != CAPS):
        raise ValueError('All37 original source histories must converge')
    paths = [GOLD/f'scale_{value}_reference.json.gz'
             for value in ['0p00000146484375','0p000000732421875']]
    for p in paths:
        if sha(p) != proof['artifact_sha256'][str(p)]:
            raise ValueError('Admitted source history changed')
    references = [source(p,j) for p,j in zip(paths,proof['source_jobs'],strict=True)]
    comparisons = {}

    def compare(label,a,b,relative):
        if set(a) != set(b) or len(a) != 37:
            raise ValueError('All37 original physical histories required')
        values = {name:budget(a[name],b[name],relative) for name in sorted(a)}
        comparisons[label] = dict(passed_histories=sum(v<=1. for v in values.values()),
                                  physical_histories=37,relative_tolerance=relative,
                                  absolute_rms_tolerance=1e-8,budgets=values)

    compare('source_convergence',*references,.01)
    compare('native_convergence',*observed,.001)
    for i in range(2):
        for j in range(2):
            compare(f'native_{i}_source_{j}',observed[i],references[j],.01)
    return dict(case='AMS/boxbeam',full_case_qualified=False,physical_work_certified=False,
                passed_all_checks=all(c['passed_histories']==37 for c in comparisons.values()),
                comparisons=comparisons,work=work,source_proof_sha256=PROOF_SHA,
                jobs_sha256=sha(path),scope='All222 strict original history budgets and independently '
                'audited every-epoch work through END8.01. Permanent QA execution and registration remain required.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    result = audit(args.jobs)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print({k:v['passed_histories'] for k,v in result['comparisons'].items()})
