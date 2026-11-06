"""Admit dense original IDEL sources without dropping any earlier saved value."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from diagnose_idel_histories import CASE,PIN,STARTER,ENGINE,EXE,sha,source,compare
from retain_idel_source_refinement import engine
from decode_oc_time_precision import SHIM,CONVERTER_SHA


def precision_reference(root,legacy_json,history):
    proof=json.loads((root/'decode.json').read_text())
    legacy=json.loads(legacy_json.read_text());data=json.loads((root/'reference.json').read_text())
    if proof['converter_sha256']!=CONVERTER_SHA or proof['legacy_json_sha256']!=sha(legacy_json) \
            or proof['raw_history_sha256']!=sha(history) or proof['raw_history_sha256']!=sha(root/'work'/history.name) \
            or proof['legacy_csv_sha256']!=sha(history.with_name(history.name+'.csv')) \
            or proof['precise_csv_sha256']!=sha(root/'work'/(history.name+'.csv')) \
            or proof['format_shim_source_sha256']!=sha(root/'format_precision.c') \
            or proof['format_shim_library_sha256']!=sha(root/'format_precision.so') \
            or (root/'format_precision.c').read_text()!=SHIM:
        raise ValueError('Timestamp precision decoder provenance changed')
    metadata=dict(data['meta']);metadata.pop('timestamp_precision_decode',None)
    if data['meta'].get('timestamp_precision_decode')!=proof or data['channels']!=legacy['channels'] \
            or metadata!=legacy['meta'] or proof.get('channel_values_unchanged') is not True \
            or proof.get('strictly_increasing_binary_times') is not True \
            or proof.get('legacy_numeric_values_reproduced')!=(len(data['channels'])+1)*len(data['time']) \
            or len(data['time'])!=len(legacy['time']) \
            or any(float(format(a,'.6e'))!=b for a,b in zip(data['time'],legacy['time'],strict=True)):
        raise ValueError('Timestamp precision repair changed original observations')
    return data,source(root/'reference.json')


def unchanged_samples(before,after):
    if set(before['channels'])!=set(after['channels']):
        raise ValueError('Original source channel coverage changed')
    locations={t:i for i,t in enumerate(after['time'])}
    if len(locations)!=len(after['time']):raise ValueError('Dense source epochs are ambiguous')
    checked=0
    for old,t in enumerate(before['time']):
        if t not in locations:raise ValueError('Earlier source epoch missing from dense trace')
        new=locations[t]
        for name in before['channels']:
            if before['channels'][name]['values'][old]!=after['channels'][name]['values'][new]:
                raise ValueError('Output cadence changed an earlier source value')
            checked+=1
    return checked


def retain(root,previous,destination):
    prepared=json.loads((root/'jobs.json').read_text());prior=json.loads(previous.read_text())
    if prepared.get('case')!=CASE or prior.get('case')!=CASE or prior.get('source_convergence_passed_histories')!=70:
        raise ValueError('Admitted original source pair required')
    if [j['refinement'] for j in prepared['jobs']]!=[j['refinement'] for j in prior['jobs']]:
        raise ValueError('Output-density audit must preserve both timestep factors')
    original=Path('crates/sonium-qa/decks/idel_original/IDEL8_0001.rad')
    if sha(original)!=ENGINE:raise ValueError('Original physical engine changed')
    jobs=[];references=[]
    for level,base in zip(['coarse','fine'],prior['jobs'],strict=True):
        run=root/level;job=json.loads((run/'job.json').read_text());work=next((run/'scratch').iterdir())
        if job['case']!=CASE or job['end']!=.05 or job['source_revision']!=PIN \
                or job['engine_decks']!=['IDEL8_0001.rad'] or job['refinement']!=base['refinement'] \
                or job['output_interval']!=1e-12 or job['cst_target']!=1e-12 or job['deletion_threshold']!=1e-10:
            raise ValueError('Original dense source scope changed')
        if sha(work/'IDEL8_0000.rad')!=STARTER:raise ValueError('Original physical starter changed')
        engine(original.read_text(),(work/'IDEL8_0001.rad').read_text(),job['refinement'],output_interval=job['output_interval'])
        for name,digest in job['input_sha256'].items():
            if sha(work/name)!=digest:raise ValueError('Executed source input changed')
        if json.loads((work/'test_files.json').read_text())['engines']!=['IDEL8_0001.rad']:
            raise ValueError('Original executed engine scope changed')
        legacy_path=run/'output/miniqa/INTERF/INT_7/idel7=2.json'
        decode=Path(job['time_decode_root'])
        data,ref=precision_reference(decode,legacy_path,work/'IDEL8T01')
        path=decode/'reference.json'
        if data['meta']['deck_sha256']['engine']!=sha(work/'IDEL8_0001.rad') or 'SUCCESS: qa-oc-harvest' not in (run/'harvest.log').read_text():
            raise ValueError('Dense source completion or executed engine unverified')
        for role,name in [('engine','engine_linux64_gf'),('starter','starter_linux64_gf'),('th_to_csv','th_to_csv_linux64_gf')]:
            if sha(Path(job['executable_root'])/name)!=job['executable_sha256'][name] or data['meta']['exe_sha256'][role]!=job['executable_sha256'][name]:
                raise ValueError('Pinned source executable changed')
        if data['meta']['exe_sha256']['engine']!=EXE:raise ValueError('Original engine required')
        base_path=Path(base['reference_artifact'])
        if sha(base_path)!=base['reference_artifact_sha256']:raise ValueError('Admitted earlier reference changed')
        baseline_root=Path(base['root']);baseline_work=next((baseline_root/'scratch').iterdir())
        baseline_json=baseline_root/'output/miniqa/INTERF/INT_7/idel7=2.json'
        if hashlib.sha256(gzip.decompress(base_path.read_bytes())).hexdigest()!=sha(baseline_json):
            raise ValueError('Earlier retained source differs from its raw JSON')
        before,_=precision_reference(Path(job['baseline_time_decode_root']),baseline_json,baseline_work/'IDEL8T01')
        unchanged=unchanged_samples(before,data)
        dt=data['channels']['TIME STEP']['values'];added=data['channels']['ADDED MASS']['values']
        if any(not math.isfinite(v) or v<=0. for v in dt) or min(dt)<=job['output_interval'] \
                or max(map(abs,added))>1e-12 or len(data['time'])<=len(before['time']):
            raise ValueError('Dense every-epoch output or physical mass unverified')
        artifact=destination/f'source_dense_v1_{level}_reference.json.gz'
        payload=gzip.compress(path.read_bytes(),mtime=0)
        if artifact.exists() and artifact.read_bytes()!=payload:raise ValueError('Refusing to replace different source evidence')
        artifact.write_bytes(payload)
        job.update(complete=True,normal_exit=0,reference_artifact=str(artifact),reference_artifact_sha256=sha(artifact),
            samples=len(data['time']),minimum_executed_dt=min(dt),maximum_executed_dt=max(dt),
            maximum_added_mass=max(added),earlier_saved_values_unchanged=unchanged,source_meta=data['meta'])
        (run/'job.json').write_text(json.dumps(job,indent=2)+'\n');jobs.append(job);references.append(ref)
    comparison=compare(*references,.01)
    result=dict(case=CASE,full_case_qualified=False,physical_work_certified=False,physical_histories=70,
        source_convergence_passed_histories=comparison['passed_histories'],budgets=comparison['budgets'],jobs=jobs,
        every_force_epoch_resolved=True,previous_sparse_validation=str(previous),
        scope='Original physical source pair with unchanged factors/CST/DEL/END and all earlier saved values retained exactly. Only output cadence refined to1e-12; all70 histories compared at unchanged1%+1e-8 union-knot RMS. No native/work qualification.')
    (destination/'source_dense_validation_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['root','previous','destination']:p.add_argument(n,type=Path)
    a=p.parse_args();d=retain(a.root,a.previous,a.destination);print(d['source_convergence_passed_histories'],'of70 dense source histories converged')
