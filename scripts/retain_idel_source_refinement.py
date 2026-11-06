"""Admit complete original-physical IDEL source refinements and compare all70 histories."""
import argparse
import copy
import gzip
import json
import math
from pathlib import Path
from diagnose_idel_histories import CASE,PIN,STARTER,ENGINE,EXE,sha,source,compare


def cards(text):
    result={};active=None
    for line in text.splitlines():
        line=line.strip()
        if not line or line.startswith(('#','$')):continue
        if line.startswith('/'):
            if line in result:raise ValueError('Repeated source engine card')
            active=line;result[active]=[]
        elif active is not None:result[active].append(' '.join(line.split()))
    return result


def engine(original,edited,factor,output_interval=1e-5):
    if not math.isfinite(output_interval) or not 0.<output_interval<=1e-5:
        raise ValueError('Source output cadence must preserve or improve resolution')
    a,b=cards(original),cards(edited)
    changes={'/DT':[factor,0.],'/DT/BRICK/CST/0':[factor,1e-12],'/DT/SHELL/CST':[factor,1e-12],'/DT/SH_3N/CST':[factor,1e-12],'/DT/INTER/DEL':[factor,1e-10],'/DT/INTER/CST':[factor,1e-12],'/TFILE/4':[output_interval]}
    if set(a)!=set(b):raise ValueError('Original source engine card scope changed')
    for k in a:
        if k in changes:
            if len(b[k])!=1 or list(map(float,b[k][0].split()))!=changes[k]:raise ValueError('Changed source numerical refinement '+k)
        elif a[k]!=b[k]:raise ValueError('Changed original physical/control card '+k)


def retain(root,previous,artifact,output):
    job=json.loads((root/'job.json').read_text());prior=json.loads(previous.read_text())
    if job.get('case')!=CASE or job.get('end')!=.05 or job.get('cst_target')!=1e-12 or job.get('deletion_threshold')!=1e-10 \
            or job.get('source_revision')!=PIN or job.get('original_engine_sha256')!=ENGINE or job.get('engine_decks')!=['IDEL8_0001.rad']:
        raise ValueError('Changed original source scope/refinement controls')
    work=next((root/'scratch').iterdir())
    if sha(work/'IDEL8_0000.rad')!=STARTER:raise ValueError('Original source physical starter changed')
    model=Path('crates/sonium-qa/decks/idel_original/IDEL8_0001.rad')
    if sha(model)!=ENGINE:raise ValueError('Pinned physical engine changed')
    engine(model.read_text(),(work/'IDEL8_0001.rad').read_text(),job['refinement'])
    for name,digest in job['input_sha256'].items():
        if sha(work/name)!=digest:raise ValueError('Executed source input differs from prepared input')
    config=json.loads((work/'test_files.json').read_text())
    if config.get('engines')!=['IDEL8_0001.rad']:raise ValueError('Changed source executed-engine scope')
    path=root/'output/miniqa/INTERF/INT_7/idel7=2.json';data=json.loads(path.read_text());observed=source(path)
    if data['meta']['deck_sha256']['engine']!=sha(work/'IDEL8_0001.rad'):raise ValueError('Source engine artifact mismatch')
    coarse=copy.deepcopy(prior['jobs'][1]);coarse['level']='coarse'
    if coarse['refinement']!=2*job['refinement'] or prior['source_convergence_passed_histories']!=70:raise ValueError('Source factors must halve an admitted complete level')
    p=Path(coarse['reference_artifact'])
    if sha(p)!=coarse['reference_artifact_sha256']:raise ValueError('Prior source artifact changed')
    reference=source(p);comparison=compare(reference,observed,.01)
    dt=data['channels']['TIME STEP']['values'];added=data['channels']['ADDED MASS']['values']
    if any(not math.isfinite(v) or v<=0. for v in dt) or max(abs(v) for v in added)>1e-12 or max(dt)>0.51*coarse['maximum_executed_dt'] or min(dt)<=0.:
        raise ValueError('Source refinement inactive or added mass contamination')
    payload=gzip.compress(path.read_bytes(),mtime=0)
    if artifact.exists() and artifact.read_bytes()!=payload:raise ValueError("Existing source artifact differs; preserve prior evidence")
    artifact.write_bytes(payload)
    job.update(complete=True,normal_exit=0,reference_artifact=str(artifact),reference_artifact_sha256=sha(artifact),samples=len(data['time']),minimum_executed_dt=min(dt),maximum_executed_dt=max(dt),maximum_added_mass=max(added),audited_input_sha256={n:sha(work/n) for n in job['input_sha256']},source_meta=data['meta'])
    (root/'job.json').write_text(json.dumps(job,indent=2)+'\n')
    result=dict(case=CASE,full_case_qualified=False,physical_work_certified=False,physical_histories=70,source_convergence_passed_histories=comparison['passed_histories'],budgets=comparison['budgets'],jobs=[coarse,job],temporal_refinement_active=True,scope='Source refinement only. All70 original histories, unchanged1%+1e-8 exact union-knot RMS. Factors halved, fixed numerical CST1e-12, original DEL1e-10, original physical starter, sole engine and END0.05 retained; no native/work qualification.')
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','previous','artifact','output'):p.add_argument(n,type=Path)
    a=p.parse_args();d=retain(a.root,a.previous,a.artifact,a.output);print(d['source_convergence_passed_histories'],'of70 source histories converged;no native qualification')
