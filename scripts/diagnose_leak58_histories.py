"""Audit complete native LAW58 histories against pinned full-duration source levels."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from diagnose_leak_histories import native
from diagnose_leak_source import STARTERS,REFERENCE_STATE,QADIAGS,REFINEMENT_PAIRS,load as source
from diagnose_qbat_transient import budget

CASE='LOIS/LEAK_MAT/run2_LAW58_quads'
ENGINE_DECK='9208e304397ff47d6265c6ef320036f3851a6b58f48e7d45abe84799f6753bb0'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(run, names):
    if run['case']!=CASE or run['end']!=40 or run['physical_histories']!=36 or run.get('complete') is not True or run.get('normal_exit')!=0:
        raise ValueError('Complete original native END40 run required')
    if (run.get('nodes'),run.get('quads'),run.get('triangles'))!=(602,588,24):
        raise ValueError('Original full native mesh coverage required')
    root=Path(run['root'])
    if sha(root/'native')!=run['executable_sha256']:raise ValueError('Frozen native binary changed')
    for name,digest in run['files'].items():
        if sha(root/'snapshot'/name)!=digest:raise ValueError('Frozen native source snapshot changed')
    physical={Path(n).name:h for n,h in run['input_sha256'].items()}
    if physical!={'RBPLI_0000.rad':STARTERS[CASE], 'RBPLI_0001.rad':ENGINE_DECK, 'REFSTA_file':REFERENCE_STATE, 'qadiags.inc':QADIAGS}:
        raise ValueError('Original LAW58 physical inputs changed')
    for name,digest in run['input_sha256'].items():
        if sha(root/'snapshot'/name)!=digest or sha(Path(name))!=digest:raise ValueError('Native physical input identity changed')
    text=(root/'output.log').read_text();summary=json.JSONDecoder().raw_decode(text)[0]
    if summary.get('end')!=40 or summary.get('nodes')!=602 or summary.get('shells')!=612 or summary.get('maximum_dt')!=run['maximum_dt'] or 'SUCCESS:' not in text:
        raise ValueError('Full native model or normal completion changed')
    path=root/'history.jsonl'
    if sha(path)!=run['history_sha256']:raise ValueError('Completed native history changed')
    return native(path,names), summary, path

def audit(jobs, source_jobs):
    runs=jobs['runs']
    if len(runs)!=2 or [r['level'] for r in runs]!=['coarse','fine']:
        raise ValueError('Two original native temporal levels required')
    if runs[0]['maximum_dt']!=2*runs[1]['maximum_dt']:
        raise ValueError('Native maximum timestep must be halved')
    if any(not math.isfinite(r['maximum_dt']) or r['maximum_dt']<=0 for r in runs):
        raise ValueError('Native timestep limits must be finite and positive')
    refs=[r for r in source_jobs['runs'] if r['case']==CASE]
    if len(refs)!=2 or [r['level'] for r in refs]!=['coarse','fine'] or [r['scale'] for r in refs] not in REFINEMENT_PAIRS:
        raise ValueError('Pinned original source refinement pair required')
    references=[source(Path(r['reference_artifact']),r) for r in refs]
    for run in refs:
        if sha(Path(run['reference_artifact']))!=run['reference_artifact_sha256']:
            raise ValueError('Frozen original source reference changed')
    names=references[0].keys()
    observed=[]
    paths=[]
    for run in runs:
        histories, _, path = read_run(run, names)
        paths.append(path)
        observed.append(histories)
    comparisons={}
    def compare(label,a,b,tolerance):
        values={name:budget(a[name],b[name],tolerance) for name in sorted(names)}
        comparisons[label]=dict(passed_histories=sum(v<=1 for v in values.values()),physical_histories=36,relative_tolerance=tolerance,absolute_rms_tolerance=1e-8,budgets=values)
    compare('source_convergence',*references,.01)
    compare('native_convergence',*observed,.001)
    for i in range(2):
        for j in range(2):compare(f'native_{i}_source_{j}',observed[i],references[j],.01)
    return dict(case=CASE,full_case_qualified=False,physical_work_certified=False,
                all_history_comparisons_pass=all(c['passed_histories']==36 for c in comparisons.values()),
                comparisons=comparisons,native_jobs=runs,source_jobs=refs,
                artifact_sha256={str(p):sha(p) for p in paths},
                scope='All36 original physical histories through END40,source1%,native0.1%,cross1%,absolute1e-8,exact union-knot piecewise-linear RMS. Every native/source combination retained. Independent physical-work qualification remains required.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['native_jobs','source_jobs','output']:p.add_argument(n,type=Path)
    a=p.parse_args();d=audit(json.loads(a.native_jobs.read_text()),json.loads(a.source_jobs.read_text()));a.output.write_text(json.dumps(d,indent=2)+'\n')
    print({k:v['passed_histories'] for k,v in d['comparisons'].items()})
