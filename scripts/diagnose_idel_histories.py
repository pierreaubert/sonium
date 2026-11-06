"""Strict all70 original IDEL history diagnostics with complete-run provenance."""
import argparse
from array import array
import gzip
import hashlib
import json
import math
from pathlib import Path
from diagnose_qbat_transient import budget, series

PIN='33e685176cccf0c539a3ce07aa2096985a284e2a'
CASE='INTERF/INT_7/idel7=2'
STARTER='09b44c301de00a7af48368e8331393a1e21cfebd3b5edec575d1082208784c48'
ENGINE='be29e17d343154c233883b9b1befab34db9a9ac340acfb9811e54bc1e8976257'
EXE='9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def source(path):
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:d=json.load(f)
    m=d['meta']
    if d.get('case')!=CASE or m.get('engine_commit')!=PIN or m.get('normal_termination') is not True \
            or m.get('decimation') is not None or m.get('exe_sha256',{}).get('engine')!=EXE \
            or m.get('deck_sha256',{}).get('starter')!=STARTER \
            or m.get('engine_decks')!=['IDEL8_0001.rad']:
        raise ValueError('Complete pinned original-physical IDEL source required')
    out={k:(d['time'],v['values'] if isinstance(v,dict) else v) for k,v in d['channels'].items() if k not in ('TIME STEP','TIMESTEP')}
    if len(out)!=70 or d['time'][0]!=0. or not .0499<=d['time'][-1]<=.05:
        raise ValueError('Incomplete all70 original source duration/coverage')
    for value in out.values():series(*value)
    return out


def rows(path,names,maximum_dt=math.inf):
    times=array('d');values={k:array('d') for k in names};previous=None
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:
        for i,line in enumerate(f):
            r=json.loads(line)
            if r.get('cycle')!=i or set(r.get('original_histories',{}))!=set(names):
                raise ValueError('Every native force epoch and original channel required')
            if not math.isfinite(r.get('timestep',math.nan)) or r['timestep']<=0.:
                raise ValueError('Invalid native timestep')
            if r['timestep']>maximum_dt*(1.+1e-12):
                raise ValueError('Native timestep exceeds the declared maximum')
            if previous is not None and abs(r['time']-previous[0]-previous[1])>3e-14*max(abs(r['time']),previous[1],1e-6):
                raise ValueError('Native force epochs omit or alter a committed drift')
            previous=r['time'],r['timestep']
            times.append(r['time'])
            for k in names:values[k].append(r['original_histories'][k])
    if not times or times[0]!=0. or abs(times[-1]-.05)>1e-14:
        raise ValueError('Complete native END0.05 trajectory required')
    out={k:(times,v) for k,v in values.items()}
    for v in out.values():series(*v)
    return out,len(times)


def native(path,job,names):
    if job.get('case')!=CASE or job.get('end')!=.05 or job.get('physical_histories')!=70 \
            or job.get('complete') is not True or job.get('normal_exit')!=0 or job.get('factor')!=.9 \
            or job.get('full_case_qualified') is not False or job.get('source_response_drives_motion') is not False:
        raise ValueError('Complete original-scope independent native run required')
    if not math.isfinite(job.get('maximum_dt',math.nan)) or job['maximum_dt']<=0.:
        raise ValueError('Invalid native maximum timestep')
    if job.get('executed_input_sha256',{}).get('IDEL8_0000.rad')!=STARTER \
            or job.get('executed_input_sha256',{}).get('IDEL8_0001.rad')!=ENGINE:
        raise ValueError('Executed original native physical inputs changed')
    if sha(path)!=job.get('history_sha256') or sha(Path(job['executable']))!=job.get('executable_sha256'):
        raise ValueError('Native artifact/executable identity changed')
    out,count=rows(path,names,job["maximum_dt"])
    if count!=job.get('summary',{}).get('samples') or job['summary'].get('physical_histories')!=70 \
            or abs(job['summary'].get('time',math.inf)-.05)>1e-14 or job['summary'].get('steps')!=count-1:
        raise ValueError('Native completion summary changed')
    return out


def compare(observed,reference,tolerance):
    if set(observed)!=set(reference) or len(reference)!=70:
        raise ValueError('All70 original physical histories required')
    values={k:budget(observed[k],reference[k],tolerance) for k in sorted(reference)}
    return dict(passed_histories=sum(v<=1. for v in values.values()),physical_histories=70,budgets=values)


def audit(path,job,source_paths):
    sources=[source(p) for p in source_paths]
    if not sources:raise ValueError('Source histories required')
    observed=native(path,job,sources[0])
    results={str(p):compare(observed,s,.01) for p,s in zip(source_paths,sources,strict=True)}
    return dict(case=CASE,verified=False,full_case_qualified=False,physical_work_certified=False,
                comparisons=results,native_job=job,source_sha256={str(p):sha(p) for p in source_paths},
                scope='All70 physical histories, exact union-knot piecewise-linear RMS, unchanged1% relative and1e-8 absolute. Cross comparison only; native/source temporal convergence and independent physical-work qualification remain required.')


def temporal(paths,jobs,names):
    if len(paths)!=2 or len(jobs)!=2 or jobs[0].get('maximum_dt')!=2.*jobs[1].get('maximum_dt',0):
        raise ValueError('Two complete native maximum-step halvings required')
    a,b=[native(p,j,names) for p,j in zip(paths,jobs,strict=True)]
    return dict(case=CASE,full_case_qualified=False,physical_work_certified=False,
                **compare(a,b,.001),native_jobs=jobs,
                scope='All70 histories, exact union-knot RMS, unchanged0.1% relative and1e-8 absolute; native maximum timestep alone halved. No case qualification.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('native','job','output'):p.add_argument(name,type=Path)
    p.add_argument('--source',type=Path,action='append',required=True)
    a=p.parse_args();d=audit(a.native,json.loads(a.job.read_text()),a.source)
    a.output.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print({k:v['passed_histories'] for k,v in d['comparisons'].items()},'of70;no case qualification')
