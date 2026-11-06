"""Audit denser original auto-selection histories without qualifying the case."""
import argparse
import gzip
import json
import math
from pathlib import Path
import re

from audit_auto_selection_runtime import canonical, PIN, STARTER, ENGINE
from decode_oc_time_precision import decode, verified_reference, sha
from diagnose_auto_selection_histories import (
    DIRECTORY, REFINEMENT, REFINEMENT_SHA, DENSE_REFINEMENT, DENSE_REFINEMENT_SHA,
    FINER_REFINEMENT, FINER_REFINEMENT_SHA, compare)
from retain_idel_dense_source import unchanged_samples

CASE = 'AMS/auto_element_selection'
EXES = {'engine_linux64_gf': '9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df',
        'starter_linux64_gf': '122c09311ecf6155fb998cd980d4c478c01734fdd1d4287e6f7a817b62e39db8',
        'th_to_csv_linux64_gf': '704d647331ae4befd329d18b991d644f2af930abd117c5d204c23925f75fc8db'}


def engine(original, current, cap):
    if cap not in [1e-8, 5e-9, 2.5e-9, 1.25e-9]:
        raise ValueError('Admitted original10ns/5ns/2.5ns/1.25ns cap required')
    expected, count = re.subn(r'(?m)^/DT/CST_AMS\s*\n[^\n]+',
                             '/DT/CST_AMS\n0.7 1.8749999999999999e-08', original)
    if count != 1:
        raise ValueError('Original single AMS control required')
    expected, count = re.subn(r'(?m)^/TFILE\s*\n[^\n]+', '/TFILE\n1e-6', expected)
    if count != 1:
        raise ValueError('Original single output cadence required')
    text = {1e-8:'1e-8',5e-9:'5e-9',2.5e-9:'2.5e-9',1.25e-9:'1.25e-9'}[cap]
    expected += f'\n/DTIX\n{text} {text}\n'
    if current != expected:
        raise ValueError('Engine changed physical cards,END,AMS target or admitted output/cap controls')


def precision(run, legacy, work, converter, name):
    destination = run/name
    history = work/'tstpeel_AUTOPARTT01'
    if not destination.exists():
        decode(history, history.with_name(history.name+'.csv'), legacy, converter, destination)
    return verified_reference(destination, legacy, history, converter)


def audit_history(doc, job, inputs):
    meta = doc['meta']
    roles = {'engine': 'engine_linux64_gf', 'starter': 'starter_linux64_gf',
             'th_to_csv': 'th_to_csv_linux64_gf'}
    if (doc['case'] != CASE or meta.get('normal_termination') is not True
            or meta.get('engine_commit') != PIN or meta.get('threads') != 1 or meta.get('np') != 1
            or meta.get('decimation') is not None
            or meta.get('engine_decks') != ['tstpeel_AUTOPART_0001.rad']
            or meta.get('deck_sha256') != dict(starter=inputs['tstpeel_AUTOPART_0000.rad'],
                                              engine=inputs['tstpeel_AUTOPART_0001.rad'])
            or meta.get('exe_sha256') != {role: EXES[name] for role, name in roles.items()}):
        raise ValueError('Unproven original source identity,completion or physical scope')
    values = canonical(doc)
    times = doc['time']
    if (len(values) != 176 or len(times) != 15000 or times[0] != 0.
            or not .014999 <= times[-1] <= .015
            or any(not math.isfinite(t) for t in times)
            or any(a >= b for a, b in zip(times, times[1:]))
            or any(len(v) != len(times) for v in values.values())
            or any(abs(t-i*1e-6) > 2.*job['maximum_dt']+2e-9 for i, t in enumerate(times))
            or any(v != job['maximum_dt'] for v in values['TIME STEP'])
            or max(map(abs, values['ADDED MASS'])) > 1e-12):
        raise ValueError('Incomplete dense output,active timestep cap or unchanged physical mass')
    return {k: (times, v) for k, v in values.items() if k != 'TIME STEP'}


def retain(root, destination):
    if sha(REFINEMENT) != REFINEMENT_SHA:
        raise ValueError('Previously admitted original source pair changed')
    previous = json.loads(REFINEMENT.read_text())
    original = DIRECTORY/'original_engine.rad'
    if sha(original) != ENGINE:
        raise ValueError('Original physical engine changed')
    converter = root/'exec/th_to_csv_linux64_gf'
    references, jobs = [], []
    for level, cap, prior in zip(['coarse', 'fine'], [1e-8, 5e-9], previous['jobs'], strict=True):
        run = root/level
        job = json.loads((run/'job.json').read_text())
        if ((run/'exit-status').read_text().strip() != '0'
                or 'SUCCESS: qa-oc-harvest' not in (run/'output.log').read_text()
                or job['case'] != CASE or job['end'] != .015 or job['level'] != level
                or job['maximum_dt'] != cap or job['cst_ams_target'] != 1.875e-8
                or job['output_interval'] != 1e-6 or job['source_revision'] != PIN
                or job['physical_histories'] != 175 or prior['maximum_dt'] != cap):
            raise ValueError('Incomplete original dense source run or changed controls')
        candidates = list((run/'scratch').iterdir())
        if len(candidates) != 1:
            raise ValueError('Executed source scratch must be unambiguous')
        work = candidates[0]
        inputs = {name: sha(work/name) for name in job['input_sha256']}
        if inputs != job['input_sha256'] or inputs['tstpeel_AUTOPART_0000.rad'] != STARTER:
            raise ValueError('Executed source physical inputs changed')
        engine(original.read_text(), (work/'tstpeel_AUTOPART_0001.rad').read_text(), cap)
        if json.loads((work/'test_files.json').read_text())['engines'] != ['tstpeel_AUTOPART_0001.rad']:
            raise ValueError('Changed original executed engine scope')
        for name, digest in EXES.items():
            if sha(root/'exec'/name) != digest or job['exe_sha256'][name] != digest:
                raise ValueError('Pinned source executable changed')
        legacy = run/'output/miniqa/AMS/auto_element_selection.json'
        doc = precision(run, legacy, work, converter, 'time_precision')
        reference = audit_history(doc, job, inputs)
        prior_artifact = Path(prior['reference_artifact'])
        if sha(prior_artifact) != prior['reference_artifact_sha256']:
            raise ValueError('Earlier source evidence changed')
        baseline = Path(prior['root'])
        baseline_json = baseline/'output/miniqa/AMS/auto_element_selection.json'
        if json.loads(gzip.decompress(prior_artifact.read_bytes())) != json.loads(baseline_json.read_text()):
            raise ValueError('Earlier raw source changed from admitted artifact')
        before = precision(run, baseline_json,
                           next((baseline/'scratch').iterdir()), converter, 'baseline_time_precision')
        preserved = unchanged_samples(before, doc)
        artifact = destination/f'source_dense_v1_{level}_reference.json.gz'
        payload = gzip.compress(json.dumps(doc, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
        if artifact.exists() and artifact.read_bytes() != payload:
            raise ValueError('Refusing to replace different retained dense source evidence')
        artifact.write_bytes(payload)
        job.update(complete=True, normal_exit=0, reference_artifact=str(artifact),
                   reference_artifact_sha256=sha(artifact), samples=len(doc['time']),
                   minimum_executed_dt=cap, maximum_executed_dt=cap,
                   earlier_saved_values_unchanged=preserved, audited_input_sha256=inputs,
                   source_meta=doc['meta'])
        (run/'job.json').write_text(json.dumps(job, indent=2)+'\n')
        jobs.append(job)
        references.append(reference)
    comparison = compare(*references, .01)
    proof = dict(case=CASE, full_case_qualified=False, physical_work_certified=False,
                 physical_histories=175, source_convergence_passed_histories=comparison['passed_histories'],
                 budgets=comparison['budgets'], jobs=jobs, previous_sparse_validation=str(REFINEMENT),
                 source_relative_tolerance=.01, native_temporal_relative_tolerance=.001,
                 scope='Full original physical175history source pair,10ns/5ns active caps at fixed18.75ns AMS target. '
                       'Output densified to1us;every earlier saved value retained exactly. '
                       'Only timestamp formatting precision restored from unchanged binary histories. '
                       'Native refinement,crosses and independent work remain required.')
    (destination/'source_dense_refinement_validation_v1.json').write_text(json.dumps(proof, indent=2)+'\n')
    return proof


def retain_finer(root, destination, stage=2):
    """Compare the next actual halved-cap solve with an admitted dense source."""
    if stage not in [2, 3]:
        raise ValueError('Admitted next source stage2 or3 required')
    previous_path, previous_sha, coarse_cap, fine_cap = {
        2: (DENSE_REFINEMENT, DENSE_REFINEMENT_SHA, 5e-9, 2.5e-9),
        3: (FINER_REFINEMENT, FINER_REFINEMENT_SHA, 2.5e-9, 1.25e-9),
    }[stage]
    run = root/'fine'
    if not (run/'exit-status').exists() or (run/'exit-status').read_text().strip() != '0':
        raise ValueError('Completed additional source with normal exit required')
    if sha(previous_path) != previous_sha:
        raise ValueError('Admitted dense source pair changed')
    previous = json.loads(previous_path.read_text())
    prior = previous['jobs'][1]
    prior_path = Path(prior['reference_artifact'])
    if (previous['source_convergence_passed_histories'] != 175 or prior['maximum_dt'] != coarse_cap
            or sha(prior_path) != prior['reference_artifact_sha256']):
        raise ValueError('Admitted preceding dense reference required')
    with gzip.open(prior_path, 'rt') as stream:
        before = json.load(stream)
    coarse = audit_history(before, prior, prior['audited_input_sha256'])
    job = json.loads((run/'job.json').read_text())
    if ((run/'exit-status').read_text().strip() != '0'
            or 'SUCCESS: qa-oc-harvest' not in (run/'output.log').read_text()
            or job['case'] != CASE or job['end'] != .015 or job['level'] != 'fine'
            or job['source_revision'] != PIN or job['physical_histories'] != 175
            or job['maximum_dt'] != fine_cap or job['cst_ams_target'] != 1.875e-8
            or job['output_interval'] != 1e-6):
        raise ValueError('Complete full-END finer source with unchanged controls required')
    candidates = list((run/'scratch').iterdir())
    if len(candidates) != 1:
        raise ValueError('Executed finer source scratch must be unambiguous')
    work = candidates[0]
    inputs = {name:sha(work/name) for name in job['input_sha256']}
    original = DIRECTORY/'original_engine.rad'
    if (sha(original) != ENGINE or inputs != job['input_sha256']
            or inputs['tstpeel_AUTOPART_0000.rad'] != STARTER
            or json.loads((work/'test_files.json').read_text())['engines'] != ['tstpeel_AUTOPART_0001.rad']):
        raise ValueError('Finer source physical inputs or engine scope changed')
    engine(original.read_text(),(work/'tstpeel_AUTOPART_0001.rad').read_text(),fine_cap)
    for name,digest in EXES.items():
        if sha(root/'exec'/name) != digest or job['exe_sha256'][name] != digest:
            raise ValueError('Pinned finer source executable changed')
    legacy = run/'output/miniqa/AMS/auto_element_selection.json'
    doc = precision(run,legacy,work,root/'exec/th_to_csv_linux64_gf','time_precision')
    fine = audit_history(doc,job,inputs)
    artifact = destination/f'source_dense_v{stage}_fine_reference.json.gz'
    payload = gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    if artifact.exists() and artifact.read_bytes() != payload:
        raise ValueError('Refusing to replace different finer source evidence')
    artifact.write_bytes(payload)
    job.update(complete=True,normal_exit=0,reference_artifact=str(artifact),reference_artifact_sha256=sha(artifact),
               samples=len(doc['time']),minimum_executed_dt=fine_cap,maximum_executed_dt=fine_cap,
               audited_input_sha256=inputs,source_meta=doc['meta'],comparison_role='fine')
    (run/'job.json').write_text(json.dumps(job,indent=2)+'\n')
    result = compare(coarse,fine,.01)
    proof = dict(case=CASE,full_case_qualified=False,physical_work_certified=False,physical_histories=175,
                 source_convergence_passed_histories=result['passed_histories'],budgets=result['budgets'],
                 jobs=[dict(prior,comparison_role='coarse'),job],previous_dense_validation=str(previous_path),
                 source_relative_tolerance=.01,native_temporal_relative_tolerance=.001,
                 scope=f'Full original physical175history source{coarse_cap*1e9:g}ns/{fine_cap*1e9:g}ns pair at fixed18.75ns AMS target, '
                       'factor0.7,1us output and END0.015. Only the source timestep cap is halved. '
                       f'Previous dense{coarse_cap*1e9:g}ns artifact reused unchanged;all source identities and active caps audited. '
                       'Native convergence,crosses and work remain required;no qualification.')
    (destination/f'source_dense_refinement_validation_v{stage}.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('destination', type=Path, nargs='?', default=DIRECTORY)
    parser.add_argument('--next-pair', action='store_true', help='Retain the additional5ns/2.5ns pair')
    parser.add_argument('--stage', type=int, choices=[2, 3], default=2)
    args = parser.parse_args()
    if args.stage != 2 and not args.next_pair:
        parser.error('--stage requires --next-pair')
    result = retain_finer(args.root, args.destination, args.stage) if args.next_pair else retain(args.root, args.destination)
    print(result['source_convergence_passed_histories'], 'of175 dense source histories;no case qualification')
